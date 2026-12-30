// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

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

namespace mariachii::platform::tester {

TesterPlayClock& ApplicationPlayClock() {
    static TesterPlayClock clock;
    return clock;
}

namespace {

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

std::string Sha256HexBytes(const uint8_t* data, size_t len) {
    Sha256Hasher h;
    std::string hex;
    if (!h.Init() || !h.Update(data, len) || !h.FinishHex(hex)) return {};
    return hex;
}

// --- String & JSON helpers ---

std::string TrimAscii(const std::string& s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
    return s.substr(b, e - b);
}

std::string StripQuotes(const std::string& s) {
    if (s.size() >= 2u) {
        const char q = s.front();
        if ((q == '"' || q == '\'') && s.back() == q) {
            return s.substr(1u, s.size() - 2u);
        }
    }
    return s;
}

std::string JsonEscape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char esc[7]{};
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                    out += esc;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string FormatProgramIdHex(uint64_t program_id) {
    char buf[24]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(program_id));
    return std::string(buf);
}

const char* FaultKindName(uint32_t kind) {
    switch (static_cast<mcrash::FaultKind>(kind)) {
        case mcrash::FaultKind::Unknown: return "Unknown";
        case mcrash::FaultKind::SigSegv: return "SigSegv";
        case mcrash::FaultKind::SigBus: return "SigBus";
        case mcrash::FaultKind::SigIll: return "SigIll";
        case mcrash::FaultKind::SigFpe: return "SigFpe";
        case mcrash::FaultKind::UnmappedGva: return "UnmappedGva";
        case mcrash::FaultKind::BadPc: return "BadPc";
        case mcrash::FaultKind::InvalidInsn: return "InvalidInsn";
        case mcrash::FaultKind::FatalSvcBreak: return "FatalSvcBreak";
        case mcrash::FaultKind::FatalAbort: return "FatalAbort";
        case mcrash::FaultKind::GpuHang: return "GpuHang";
    }
    return "Unknown";
}

// Lightweight JSON value extractor (for trusted/flat server JSON and running.lock).
bool FindJsonKeyPos(std::string_view json, const char* key, size_t& val_pos,
                    size_t* key_pos = nullptr, size_t from = 0) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t i = 0u;
    bool in_str = false;
    bool esc = false;
    int depth = 0;
    while (i < json.size()) {
        const char c = json[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            ++i;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
            ++i;
            continue;
        }
        if (c == '}' || c == ']') {
            --depth;
            ++i;
            continue;
        }
        if (c == '"') {
            if (depth == 1 && i >= from && i + needle.size() <= json.size() &&
                json.compare(i, needle.size(), needle) == 0) {
                size_t j = i + needle.size();
                while (j < json.size() && std::isspace(static_cast<unsigned char>(json[j]))) ++j;
                if (j < json.size() && json[j] == ':') {
                    ++j;
                    while (j < json.size() && std::isspace(static_cast<unsigned char>(json[j]))) ++j;
                    val_pos = j;
                    if (key_pos) *key_pos = i;
                    return j < json.size();
                }
            }
            in_str = true;
            ++i;
            continue;
        }
        ++i;
    }
    return false;
}

bool ParseJsonStringAt(const std::string& json, size_t pos, std::string& out) {
    if (pos >= json.size() || json[pos] != '"') return false;
    out.clear();
    size_t i = pos + 1u;
    while (i < json.size()) {
        const char c = json[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= json.size()) return false;
            const char e = json[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4u > json.size()) return false;
                    unsigned code = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const char h = json[i + static_cast<size_t>(k)];
                        unsigned nib = 0u;
                        if (h >= '0' && h <= '9') nib = static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') nib = static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') nib = static_cast<unsigned>(h - 'A' + 10);
                        else return false;
                        code = (code << 4u) | nib;
                    }
                    i += 4u;
                    if (code < 0x80u) {
                        out.push_back(static_cast<char>(code));
                    } else if (code < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (code >> 6u)));
                        out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (code >> 12u)));
                        out.push_back(static_cast<char>(0x80u | ((code >> 6u) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool JsonGetString(const std::string& json, const char* key, std::string& out) {
    size_t pos = 0u;
    if (!FindJsonKeyPos(json, key, pos)) return false;
    return ParseJsonStringAt(json, pos, out);
}

bool JsonGetBool(const std::string& json, const char* key, bool& out) {
    size_t pos = 0u;
    if (!FindJsonKeyPos(json, key, pos)) return false;
    const bool value = json.compare(pos, 4u, "true") == 0;
    if (!value && json.compare(pos, 5u, "false") != 0) return false;
    const auto end = json.find_first_not_of(" \t\r\n", pos + (value ? 4u : 5u));
    if (end == std::string::npos || (json[end] != ',' && json[end] != '}')) return false;
    out = value;
    return true;
}

bool JsonGetUint64(const std::string& json, const char* key, uint64_t& out) {
    size_t pos = 0u;
    if (!FindJsonKeyPos(json, key, pos)) return false;
    if (pos >= json.size() || !std::isdigit(static_cast<unsigned char>(json[pos]))) return false;
    char* endp = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(json.c_str() + pos, &endp, 10);
    if (errno != 0 || endp == json.c_str() + pos) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool JsonGetUintArray(const std::string& json, const char* key, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0u;
    if (!FindJsonKeyPos(json, key, pos)) return false;
    if (pos >= json.size() || json[pos] != '[') return false;
    size_t i = pos + 1u;
    while (i < json.size()) {
        while (i < json.size() && (std::isspace(static_cast<unsigned char>(json[i])) || json[i] == ',')) ++i;
        if (i >= json.size()) return false;
        if (json[i] == ']') return true;
        if (!std::isdigit(static_cast<unsigned char>(json[i]))) return false;
        char* endp = nullptr;
        errno = 0;
        const unsigned long v = std::strtoul(json.c_str() + i, &endp, 10);
        if (errno != 0 || endp == json.c_str() + i) return false;
        out.push_back(static_cast<uint32_t>(v));
        i = static_cast<size_t>(endp - json.c_str());
    }
    return false;
}

// --- POSIX File Helpers (O_NOFOLLOW safe) ---

bool ReadRegularFileNoFollow(const char* path, std::vector<uint8_t>& out, size_t max_bytes,
                             struct stat* opened = nullptr, bool* missing = nullptr) {
    out.clear();
    if (missing) *missing = false;
    if (!path || !path[0]) return false;
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) {
        if (missing) *missing = errno == ENOENT;
        return false;
    }
    struct stat st{};
    bool ok = (::fstat(fd, &st) == 0) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
              static_cast<uint64_t>(st.st_size) <= max_bytes;
    if (ok && st.st_size > 0) {
        out.resize(static_cast<size_t>(st.st_size));
        size_t off = 0u;
        while (off < out.size()) {
            const ssize_t n = ::read(fd, out.data() + off, out.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                ok = false;
                break;
            }
            off += static_cast<size_t>(n);
        }
    }
    if (::close(fd) != 0) ok = false;
    if (!ok) out.clear();
    else if (opened) *opened = st;
    return ok;
}

bool WriteFileAtomicNoFollow(const char* path, const void* data, size_t len) {
    if (!path || !path[0]) return false;
    std::string dir;
    const char* slash = std::strrchr(path, '/');
    if (slash && slash > path) {
        dir.assign(path, static_cast<size_t>(slash - path));
        if (dir == "/data/mariachii") {
            (void)::mkdir("/data", 0777);
        }
        (void)::mkdir(dir.c_str(), 0777);
    }
    const std::string tmp = std::string(path) + ".tmp";
    (void)::unlink(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    size_t off = 0u;
    bool ok = true;
    while (off < len) {
        const ssize_t n = ::write(fd, ptr + off, len - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        off += static_cast<size_t>(n);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok || ::rename(tmp.c_str(), path) != 0) {
        (void)::unlink(tmp.c_str());
        return false;
    }
    return true;
}

std::string ParentDirectory(const std::string& path) {
    const auto slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, slash ? slash : 1);
}

bool SyncParent(const std::string& path) {
    const auto parent = ParentDirectory(path);
    const int fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    return ::close(fd) == 0 && ok;
}

// --- URL & HTTP/TLS Transport ---

struct ParsedUrl {
    std::string scheme;
    std::string host;
    std::string port;
    bool valid = false;
};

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

bool TicketId(const std::string& id);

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
                       void* progress_user = nullptr) {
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

private:
    bool ConfigureTls(const char* ca, HttpResult& res) {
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

    bool PrepareResolve(const ParsedUrl& pu, const std::string& fallback_ip, const std::atomic<bool>* stop) {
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

// Bound sorting and marker matching on the way Home. Startup has no
// deadline and always indexes the entire queue.
bool DeferCrashScan(uint64_t deadline, size_t records) {
    constexpr size_t kHomeMaxRecords = 128;
    return deadline && (records > kHomeMaxRecords || platform::NowNs() >= deadline);
}

std::vector<PendingCrashFile> ListPendingCrashFiles(const char* pending_dir, uint64_t deadline = 0,
                                                    bool* unavailable = nullptr) {
    std::vector<PendingCrashFile> files;
    if (unavailable) *unavailable = false;
    if (!pending_dir || !pending_dir[0]) return files;
    DIR* dir = ::opendir(pending_dir);
    if (!dir) {
        if (errno != ENOENT && unavailable) *unavailable = true;
        return files;
    }
    while (!DeferCrashScan(deadline, files.size())) {
        errno = 0;
        const auto* ent = ::readdir(dir);
        if (!ent) {
            if (errno && unavailable) *unavailable = true;
            break;
        }
        const std::string_view name(ent->d_name);
        constexpr std::string_view legacy = "crash_", bound = kContextCrashPrefix, suffix = ".mcrash";
        const bool requires_context = name.starts_with(bound);
        const size_t prefix = requires_context ? bound.size() : legacy.size();
        if ((!requires_context && !name.starts_with(legacy)) || !name.ends_with(suffix) ||
            name.size() <= prefix + suffix.size()) continue;
        std::string full = std::string(pending_dir);
        if (!full.empty() && full.back() != '/') full.push_back('/');
        full += ent->d_name;
        const int fd = ::open(full.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
        if (fd < 0) {
            if (unavailable) *unavailable = true;
            continue;
        }
        struct stat st{};
        const bool inspected = ::fstat(fd, &st) == 0;
        ::close(fd);
        if (!inspected && unavailable) *unavailable = true;
        if (!inspected || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            static_cast<uint64_t>(st.st_size) > kMaxMcrashBytes) continue;
        PendingCrashFile item;
        item.name = ent->d_name;
        item.full_path = std::move(full);
        item.filename_ts = std::strtoull(ent->d_name + prefix, nullptr, 10);
        item.requires_context = requires_context;
        item.size = static_cast<uint64_t>(st.st_size);
        files.push_back(std::move(item));
    }
    ::closedir(dir);
    if (DeferCrashScan(deadline, files.size())) return files;
    std::sort(files.begin(), files.end(), [](const PendingCrashFile& a, const PendingCrashFile& b) {
        if (a.filename_ts != b.filename_ts) return a.filename_ts < b.filename_ts;
        return a.name < b.name;
    });
    return files;
}

std::string CurrentBuildTag() {
#ifdef MARIACHII_HOST_BUILD
    return "Host-tester";
#else
    return "PS5-tester";
#endif
}

bool CurrentSimFatSlim() {
    const auto& hc = mariachii::hot::GlobalHotConfig().Active();
    return hc.sim_dm_ballast_mib > 0u || hc.sim_gpu_scale_pct > 100u;
}

void AppendPlayClock(std::string& body) {
    // Ephemeral per process. A repeated request, including the final
    // presence ping, carries the same high-water mark until play advances.
    static const auto launch = [] {
        std::array<char, 33> id{};
        unsigned char bytes[16];
#ifdef MARIACHII_HOST_BUILD
        if (RAND_bytes(bytes, sizeof(bytes)) != 1) return id;
#else
        arc4random_buf(bytes, sizeof(bytes));
#endif
        constexpr char hex[] = "0123456789abcdef";
        for (size_t i = 0; i < sizeof(bytes); ++i) {
            id[2 * i] = hex[bytes[i] >> 4];
            id[2 * i + 1] = hex[bytes[i] & 15];
        }
        return id;
    }();
    if (!launch[0]) return;
    body += ",\"play_clock\":{\"id\":\"";
    body += launch.data();
    body += "\",\"active_ms\":" + std::to_string(ApplicationPlayClock().ActiveMs()) + "}";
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

bool IsJsonObjectString(const std::string& s) {
    const std::string t = TrimAscii(s);
    return t.size() >= 2u && t.front() == '{' && t.back() == '}';
}

bool EraseDiagnosticField(std::string& json, size_t name, size_t close) {
    if (!name || close >= json.size()) return false;
    const auto before = json.find_last_not_of(" \r\n\t", name - 1);
    const auto after = json.find_first_not_of(" \r\n\t", close + 1);
    if (before == std::string::npos || after == std::string::npos ||
        (json[before] != '{' && json[before] != ',') || (json[after] != '}' && json[after] != ',')) return false;
    if (json[after] == ',') json.erase(name, after + 1 - name);
    else {
        const auto start = json[before] == ',' ? before : name;
        json.erase(start, close + 1 - start);
    }
    return true;
}

// A queued capture includes the replay's frame order separately from the
// native image IDs. Drop only this top-level array on the outgoing copy.
bool RemoveReplaySourceIds(std::string& json) {
    constexpr char key[] = "replay_source_ids";
    size_t value = 0, name = 0;
    if (!FindJsonKeyPos(json, key, value, &name)) return true;
    if (json[value] != '[') return false;
    // The capture writer emits only quoted decimal IDs. Reject an unexpected
    // record instead of guessing the boundaries of a field to be withheld.
    const auto close = json.find_first_not_of("0123456789\", \r\n\t", value + 1);
    return close != std::string::npos && json[close] == ']' &&
           EraseDiagnosticField(json, name, close) && !FindJsonKeyPos(json, key, value);
}

// The local audio writer emits scalar counters and one optional base64
// object. Neither field names nor data need escapes. Reject ambiguous
// boundaries when determining whether a recording is attached.
size_t AudioObjectEnd(const std::string& json, size_t start) {
    if (start >= json.size() || json[start] != '{') return std::string::npos;
    unsigned depth = 1;
    bool quoted = false;
    for (size_t i = start + 1; i < json.size(); ++i) {
        const auto c = json[i];
        if (c == '\\') return std::string::npos;
        if (c == '"') quoted = !quoted;
        if (quoted) continue;
        if (c == '{' && ++depth > 2) return std::string::npos;
        if (c == '}' && !--depth) return i;
    }
    return std::string::npos;
}

bool ContainsAudioClip(const std::string& json) {
    size_t start = 0, clip = 0;
    if (!FindJsonKeyPos(json, "audio", start)) return false;
    const auto end = AudioObjectEnd(json, start);
    if (end == std::string::npos) return false;
    const std::string_view audio(json.data() + start, end - start + 1);
    return FindJsonKeyPos(audio, "clip", clip) && AudioObjectEnd(json, start + clip) < end;
}

uint32_t RequestedFrames(const BugReportRequest& req) {
    if (req.paused_only) return 0;
    if (req.category == BugCategory::Flicker) {
        return (req.requested_frames >= kMinFlickerFrames && req.requested_frames <= kMaxFlickerFrames)
                   ? req.requested_frames
                   : kDefaultFlickerFrames;
    }
    return 1u;
}

const char* RequestedPayload(const BugReportRequest& req) {
    if (req.paused_only || req.category == BugCategory::AudioInputSoftlock) return "none";
    return req.category == BugCategory::Flicker ? "mseq" : "mframe";
}

uint32_t NativeFrameCount(const BugReportRequest& req) {
    uint32_t count = !req.screenshot_png.empty() && !req.paused_fallback ? 1u : 0u;
    for (const auto& extra : req.extra_screenshots_png) count += !extra.empty();
    return count;
}

std::string CaptureIssue(const BugReportRequest& req) {
    if (!req.capture_error.empty()) return req.capture_error;
    if (req.paused_only && req.screenshot_png.empty()) return "Paused image unavailable";
    const auto count = NativeFrameCount(req);
    if (count != RequestedFrames(req)) return count ? "Incomplete image sequence" : "Native screenshot missing";
    if (req.payload_type != RequestedPayload(req)) return "Missing or unexpected replay capture";
    if (req.native_frame_ids.size() != count) return "Missing frame IDs";
    for (size_t i = 1; i < count; ++i) {
        if (req.native_frame_ids[i] != req.native_frame_ids[i - 1] + 1) return "Nonconsecutive frame IDs";
    }
    if (!IsJsonObjectString(req.diagnostics_json)) return "Missing diagnostics";
    return {};
}

// Older inspectors display notes but do not interpret the attachment metadata.
// Format only the outgoing copy, leaving the tester's note in the outbox intact.
std::string LegacyNotes(const BugReportRequest& req, bool replay, bool paused_attached) {
    std::string text;
    switch (req.category) {
        case BugCategory::Graphics: text = "Graphics"; break;
        case BugCategory::Performance: text = "Performance"; break;
        case BugCategory::Flicker: text = "Flicker"; break;
        case BugCategory::AudioInputSoftlock:
            text = req.symptom == "input" ? "Input" : req.symptom == "softlock" ? "Softlock" :
                   req.symptom == "audio" ? "Audio" : "Audio / Input / Softlock";
            break;
    }
    text += req.capture_error.empty() ? "." : " (partial).";
    if (req.paused_only) {
        text += req.screenshot_png.empty() ? " Paused screenshot unavailable." :
                                              " Paused screenshot and diagnostics.";
        text += " No replay requested.";
    } else {
        const auto count = NativeFrameCount(req);
        if (req.paused_fallback) {
            text += " Paused image only.";
        } else {
            const auto wanted = RequestedFrames(req);
            text += " " + std::to_string(count) + "/" + std::to_string(wanted);
            text += wanted == 1 ? " native frame." : " native frames.";
            if (paused_attached) text += " Paused screenshot attached.";
            else if (!req.paused_png.empty()) text += " Separate paused image omitted.";
            else if (req.capture_error == "Paused image unavailable") text += " Paused image unavailable.";
        }
        if (replay) text += count ? " Replay pairing unverified." : " Replay has no native match.";
        else text += req.category == BugCategory::AudioInputSoftlock ? " No replay requested." : " No matching replay.";
        if (count && !req.paused_fallback && count == req.native_frame_ids.size() &&
            count <= 1 + kMaxBurstScreenshots && !req.screenshot_png.empty()) {
            text += count == 1 ? " Native ID " : " Native IDs (primary first) ";
            for (size_t i = 0; i < count; ++i) {
                if (i) text += ", ";
                text += std::to_string(req.native_frame_ids[i]);
            }
            text += ".";
        } else if (count) {
            text += " Frame IDs unavailable.";
        }
    }
    if (!req.notes.empty()) text += "\n" + req.notes;
    return text;
}

// The legacy database keeps 8192 Unicode characters. Reject an invalid or
// oversized preview before creating a ticket so the original note stays intact.
bool FitsLegacyNote(std::string_view text) {
    for (size_t i = 0, count = 0; i < text.size();) {
        if (++count > 8192) return false;
        const auto first = static_cast<unsigned char>(text[i++]);
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const size_t tail = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (tail > text.size() - i) return false;
        const auto second = static_cast<unsigned char>(text[i]);
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second >= 0xa0) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second >= 0x90)) return false;
        for (size_t j = 0; j < tail; ++j)
            if ((text[i++] & 0xc0) != 0x80) return false;
    }
    return true;
}

struct SenderItem {
    const char* role;
    uint64_t bytes;
    std::string sha256;
};

// Acknowledgement correlates the sender's bytes with a ticket. Disk persistence
// and analysis still require independent checks at the receiver.
bool TicketId(const std::string& id) {
    if (id.size() != 36) return false;
    for (size_t i = 0; i < id.size(); ++i) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash ? id[i] != '-' : !std::isxdigit(static_cast<unsigned char>(id[i]))) return false;
    }
    return true;
}

bool HexDigest(const std::string& value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void LogAcknowledged(const std::string& id, const std::string& incident, const std::vector<SenderItem>& items) {
    if (!TicketId(id) || !HexDigest(incident)) return;
    for (const auto& item : items) {
        if (item.sha256.size() == 64)
            platform::Log("tester_proof: ref=%s incident=%s role=%s bytes=%llu sha256=%s",
                          id.c_str(), incident.c_str(), item.role,
                          static_cast<unsigned long long>(item.bytes), item.sha256.c_str());
    }
}

std::string ReportDiagnostics(const BugReportRequest& req, const std::string& incident,
                              const std::vector<SenderItem>& items, bool legacy_pause) {
    // Keep the evidence manifest in diagnostics so older hubs preserve it unchanged.
    std::string json = IsJsonObjectString(req.diagnostics_json) ? TrimAscii(req.diagnostics_json) : "{}";
    json.pop_back();
    if (json.find_first_not_of(" \r\n\t", 1) != std::string::npos) json += ',';
    // Only the old receiver drops top-level correlation data. Keep the newer
    // protocol's retry fingerprint unchanged for pending captures.
    if (!incident.empty()) {
        json += "\"sender\":{\"incident_id\":\"" + JsonEscape(incident) + "\",\"items\":{";
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            if (i) json += ',';
            json += "\"" + std::string(item.role) + "\":[" + std::to_string(item.bytes) +
                    ",\"" + item.sha256 + "\"]";
        }
        json += "}},";
    }
    json += "\"capture\":{\"native_frame_ids\":[";
    for (size_t i = 0; i < req.native_frame_ids.size(); ++i) {
        if (i != 0) json += ',';
        json += "\"" + std::to_string(req.native_frame_ids[i]) + "\"";
    }
    json += "],\"requested_frames\":" + std::to_string(RequestedFrames(req));
    json += ",\"requested_payload\":\"" + std::string(RequestedPayload(req)) + "\"";
    json += ",\"native_frames\":" + std::to_string(NativeFrameCount(req));
    json += ",\"paused_fallback\":";
    json += req.paused_fallback ? "true" : "false";
    if (req.paused_only) json += ",\"paused_only\":true";
    if (legacy_pause) json += ",\"paused_attachment\":\"burst_7\"";
    json += ",\"diagnostics_only\":false"; // Stable wire fingerprint for existing full reports.
    json += ",\"capture_error\":\"" + JsonEscape(req.capture_error) + "\"";
    json += ",\"symptom\":\"" + JsonEscape(req.symptom) + "\"}}";
    return json;
}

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

std::string HashString(const std::string& s) {
    return Sha256HexBytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

std::string UploadOwner(const TesterConfig& cfg) {
    return HashString(cfg.server_url + "\n" + cfg.tester_key);
}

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

bool OwnedPayload(const std::string& slot, const std::string& path) {
    const std::string prefix = ParentDirectory(slot) + "/bug_cap_";
    if (path.compare(0, prefix.size(), prefix) != 0) return false;
    const auto dot = path.find_first_not_of("0123456789", prefix.size());
    return dot != std::string::npos && dot > prefix.size() &&
           (path.substr(dot) == ".mseq" || path.substr(dot) == ".mframe");
}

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

// Pin both control files and the observed replay at startup. This also binds
// explicit discard of an unsealed capture to the bytes seen during recovery.
std::string InterruptedIdentity(const std::string& slot) {
    std::string fingerprint;
    for (const auto& name : {slot, CaptureJournal::Marker(slot)}) {
        struct stat st{};
        ReplayStamp stamp;
        if (platform::StatNoFollow(name.c_str(), &st)) {
            if (errno != ENOENT) return {};
        } else {
            if (!platform::SingleRegularFile(st) ||
                uint64_t(st.st_size) > (name == slot ? kMaxPendingBytes + 128 : 2048)) return {};
            stamp = ReplayStamp::From(st);
        }
        fingerprint.append(reinterpret_cast<const char*>(&stamp), sizeof(stamp));
    }
    CaptureJournal current;
    if (current.Read(slot)) {
        struct stat st{};
        if (!platform::StatNoFollow(current.path.c_str(), &st) && current.SameFile(st)) {
            const auto payload = ReplayStamp::From(st);
            fingerprint.append(reinterpret_cast<const char*>(&payload), sizeof(payload));
        }
    }
    return HashString(fingerprint);
}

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
               bool* torn_receipt = nullptr) {
    auto& r = report.request;
    if (writing && (!r.payload_path.empty() && (!r.delete_payload_after_upload || !OwnedPayload(slot, r.payload_path))))
        return false;
    const int fd = ::open(slot.c_str(), (writing ? O_CREAT | O_EXCL | O_WRONLY : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) return false;
    size_t total = 0;
    Sha256Hasher hash;
    auto transfer = [&](void* ptr, size_t n, bool hashed = true) {
        if (n > kMaxPendingBytes - total) return false;
        total += n;
        auto* bytes = static_cast<uint8_t*>(ptr);
        for (size_t off = 0; off < n;) {
            const ssize_t rc = writing ? ::write(fd, bytes + off, n - off) : ::read(fd, bytes + off, n - off);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) return false;
            off += static_cast<size_t>(rc);
        }
        return !hashed || hash.Update(bytes, n);
    };
    auto field = [&](auto& value, size_t max_count, bool attachment = false) {
        uint64_t size = value.size();
        if (!transfer(&size, sizeof(size)) || size > max_count) return false;
        if (!writing && attachment && torn_receipt) {
            // Inspect a startup/discard record without allocating the attachment set.
            uint8_t buf[16384];
            while (size) {
                const auto n = std::min<uint64_t>(size, sizeof(buf));
                if (!transfer(buf, n)) return false;
                size -= n;
            }
            return true;
        }
        if (!writing) value.resize(static_cast<size_t>(size));
        return transfer(value.data(), size * sizeof(*value.data()));
    };
    auto run = [&]() {
        struct stat st{};
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || !hash.Init()) return false;
        auto& version = report.version;
        const bool custom_frames = r.category == BugCategory::Flicker &&
                                   r.requested_frames >= kMinFlickerFrames &&
                                   r.requested_frames <= kMaxFlickerFrames &&
                                   r.requested_frames != kDefaultFlickerFrames;
        if (writing) {
            if (custom_frames) version = 6;
            else if (report.memory_bytes) version = 5;
            else if (r.paused_only) version = 4;
        }
        uint32_t flags = static_cast<uint32_t>(r.category) | (r.sim_fat_slim ? 4u : 0u) |
                         (r.paused_fallback ? 8u : 0u) |
                         (r.paused_only ? 32u : 0u);
        if (!transfer(&version, sizeof(version)) || version < 1 || version > 6 ||
            (version >= 3 && !transfer(&report.file, sizeof(report.file))) ||
            (version == 5 && (!transfer(&report.memory_bytes, sizeof(report.memory_bytes)) ||
                              !report.memory_bytes || report.memory_bytes > kMaxReplayBytes ||
                              report.file.bytes > kMaxReplayBytes - report.memory_bytes)) ||
            (version == 6 && (!transfer(&report.memory_bytes, sizeof(report.memory_bytes)) ||
                              report.memory_bytes > kMaxReplayBytes ||
                              report.file.bytes > kMaxReplayBytes - report.memory_bytes ||
                              !transfer(&r.requested_frames, sizeof(r.requested_frames)) ||
                              r.requested_frames > kMaxFlickerFrames)) ||
            !transfer(&flags, sizeof(flags)) || flags > (version >= 4 ? 63u : 31u) ||
            !transfer(&r.program_id, sizeof(r.program_id))) return false;
        r.category = static_cast<BugCategory>(flags & 3u);
        r.sim_fat_slim = flags & 4u;
        r.paused_fallback = flags & 8u;
        report.legacy_without_media = flags & 16u;
        r.paused_only = flags & 32u;
        for (auto* s : {&report.incident, &report.revision, &report.owner, &report.payload_sha, &r.title,
                        &r.notes, &r.ps5_model, &r.payload_path, &r.payload_type, &r.capture_error, &r.symptom}) {
            if (!field(*s, kMaxConfigBytes)) return false;
        }
        if (!r.payload_path.empty() && !OwnedPayload(slot, r.payload_path)) return false;
        if (!field(r.native_frame_ids, kMaxFlickerFrames) || !field(r.diagnostics_json, 2u << 20, true) ||
            !field(r.paused_png, kMaxImageBytes, true) || !field(r.screenshot_png, kMaxImageBytes, true)) return false;
        uint32_t count = static_cast<uint32_t>(r.extra_screenshots_png.size());
        if (!transfer(&count, sizeof(count)) || count > kMaxBurstScreenshots) return false;
        if (!writing) r.extra_screenshots_png.resize(count);
        for (auto& extra : r.extra_screenshots_png) if (!field(extra, kMaxImageBytes, true)) return false;
        auto& digest = report.slot_digest;
        if (!hash.FinishHex(digest)) return false;
        auto expected = digest;
        if (!transfer(expected.data(), expected.size(), false)) return false;
        if (writing) return ::fsync(fd) == 0;
        if (version == 5 || (version == 6 && report.memory_bytes)) {
            // Before the first POST a version 5 ticket owns a disk prefix
            // and an in-memory suffix. A retry must have the full durable
            // seal. A killed process cannot replay just the prefix.
            CaptureJournal staged;
            if (!staged.Read(slot) || staged.path != r.payload_path ||
                staged.inode != report.file.inode || staged.device != report.file.device ||
                staged.partial_seal) return false;
            if (staged.finished != ReplayStamp{}) {
                if (staged.finished.inode != staged.inode || staged.finished.device != staged.device ||
                    staged.finished.bytes != report.file.bytes + report.memory_bytes) return false;
                report.file = staged.finished;
            } else if (!acknowledged) return false;
        }
        if (acknowledged) total += sizeof(LocalReceipt) + 64;
        if (torn_receipt && !acknowledged && expected == digest &&
            uint64_t(st.st_size) > total && uint64_t(st.st_size) <= total + sizeof(LocalReceipt) + 64) {
            *torn_receipt = true;
            return true; // Cleanup only. Never turn an incomplete receipt into a retry.
        }
        return expected == digest && total == static_cast<uint64_t>(st.st_size);
    };
    bool ok = run();
    if (::close(fd) != 0) ok = false;
    if (writing && ok) ok = SyncParent(slot);
    if (writing && !ok) (void)::unlink(slot.c_str());
    return ok;
}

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

} // namespace

struct ReplaySpool {
    CaptureJournal journal;
    ReplayBuffer tail;
    ReplayStamp finished;
    Sha256Hasher hasher;
    std::string digest;
    uint64_t bytes = 0;
    bool queued = false;
    ~ReplaySpool() { if (!queued) (void)journal.Retire(true); }
};

std::shared_ptr<ReplaySpool> BeginReplaySpool(int fd, const std::string& path) {
    auto spool = std::make_shared<ReplaySpool>();
    if (!spool->hasher.Init() || !spool->journal.Reserve(fd, path)) return {};
    return spool;
}

size_t ReplayMemoryBudget() {
#ifdef MARIACHII_HOST_BUILD
    // Use disk for ordinary host captures. Tests inject a bounded memory budget.
    return 0;
#else
    struct ps5_memory_stats stats{};
    constexpr size_t reserve = size_t{512} << 20;
    if (!ps5_memory_query(&stats) || stats.free_bytes <= reserve) return 0;
    return std::min<size_t>(kMaxBufferedReplay, stats.free_bytes - reserve);
#endif
}

size_t BufferedReplayBytes(const ReplaySpool& spool) { return spool.tail.Size(); }

bool StoreReplayBlock(ReplaySpool& spool, int fd, const uint8_t* data, size_t n, size_t limit) {
    if (spool.queued || !spool.digest.empty() || n > kMaxReplayBytes - spool.bytes) return false;
    return spool.tail.Store(fd, data, n, limit);
}

bool AppendReplaySpool(ReplaySpool& spool, const uint8_t* bytes, size_t count) {
    if (!bytes || count > kMaxReplayBytes - spool.bytes || !spool.digest.empty() ||
        !spool.hasher.Update(bytes, count)) return false;
    spool.bytes += count;
    return true;
}

bool FinishReplaySpool(ReplaySpool& spool, int fd) {
    struct stat st{};
    if (!spool.bytes || ::fsync(fd) || ::fstat(fd, &st) || !spool.journal.SameFile(st) ||
        st.st_size < 0 || spool.bytes != uint64_t(st.st_size) + spool.tail.Size() ||
        !spool.hasher.FinishHex(spool.digest)) return false;
    spool.finished = ReplayStamp::From(st);
    // Do not seal a disk prefix as if it were a complete recoverable file.
    if (spool.tail.Size()) {
        spool.journal.finished = spool.finished; // Pin local discard to this exact prefix.
        return true;
    }
    return spool.journal.Seal(spool.finished);
}

const char* BugCategoryToString(BugCategory cat) {
    switch (cat) {
        case BugCategory::Graphics: return "graphics";
        case BugCategory::Flicker: return "flicker";
        case BugCategory::Performance: return "performance";
        case BugCategory::AudioInputSoftlock: return "audio_input_softlock";
    }
    return "graphics";
}

const char* CompileTimeRequiredHost() {
#ifdef MARIACHII_TESTER_REQUIRED_HOST
    return MARIACHII_TESTER_REQUIRED_HOST;
#else
    return "";
#endif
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

namespace {
constexpr char kInterruptPrefix[] = "{\"interrupted\":";
struct SessionContext {
    char path[512]{};
    char json[4096]{};
    size_t size = 0;
};
SessionContext session_context;
std::atomic_flag context_busy = ATOMIC_FLAG_INIT;

std::string SessionJson(const UncleanExitInfo& info, bool local = false) {
    return std::string(kInterruptPrefix) + (info.confirmed_interrupted ? "1" : "0") +
           ",\"program_id\":" + std::to_string(info.program_id) +
           ",\"program_id_hex\":\"" + FormatProgramIdHex(info.program_id) +
           "\",\"title\":\"" + JsonEscape(info.title) + "\",\"git_rev\":\"" + JsonEscape(info.git_rev) +
           "\",\"ps5_model\":\"" + JsonEscape(info.ps5_model) +
           "\",\"started_ns\":" + std::to_string(info.started_ns) +
           (local && !info.local_owner.empty() ? ",\"local_owner\":\"" + info.local_owner + "\"" : "") + "}";
}

bool WriteRunningContext(const char* path, const UncleanExitInfo& info) {
    const auto json = SessionJson(info, true);
    if (std::strlen(path) >= sizeof(session_context.path) || json.size() >= sizeof(session_context.json) ||
        !WriteFileAtomicNoFollow(path, json.data(), json.size())) return false;
    std::memcpy(session_context.path, path, std::strlen(path) + 1);
    std::memcpy(session_context.json, json.data(), json.size());
    session_context.size = json.size();
    return true;
}

bool ReadSessionInfo(const char* path, UncleanExitInfo& info, bool* unavailable = nullptr) {
    std::vector<uint8_t> bytes;
    // Distinguish a failed read of potentially intact evidence from a missing
    // sidecar or a successful read of a torn record.
    bool missing = false;
    const bool read = ReadRegularFileNoFollow(path, bytes, sizeof(session_context.json), nullptr, &missing);
    if (unavailable) *unavailable = !read && !missing;
    if (!read || bytes.empty()) return false;
    std::string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    uint64_t interrupted = 0;
    if (text.find(kInterruptPrefix) != 0 || !IsJsonObjectString(text) ||
        !JsonGetUint64(text, "interrupted", interrupted) || interrupted > 1 ||
        !JsonGetUint64(text, "started_ns", info.started_ns) || !info.started_ns ||
        !JsonGetUint64(text, "program_id", info.program_id) ||
        !JsonGetString(text, "git_rev", info.git_rev) ||
        !JsonGetString(text, "ps5_model", info.ps5_model) || !JsonGetString(text, "title", info.title))
        return false;
    info.detected = true;
    info.confirmed_interrupted = (interrupted == 1);
    size_t pos = 0;
    if (FindJsonKeyPos(text, "local_owner", pos) &&
        (!ParseJsonStringAt(text, pos, info.local_owner) || !HexDigest(info.local_owner))) return false;
    // Only forward fields owned by the session recorder. A marker can outlive a build.
    info.raw_json = SessionJson(info);
    return true;
}

bool OwnRunningContext(const char* path, UncleanExitInfo& info) {
    if (!session_context.size || std::strcmp(path, session_context.path) ||
        !ReadSessionInfo(path, info) || info.confirmed_interrupted) return false;
    const auto local = SessionJson(info, true);
    return local.size() == session_context.size && !std::memcmp(local.data(), session_context.json, local.size());
}

bool MarkInterrupted(const char* path) {
    const int fd = ::open(path, O_WRONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    const bool ok = ::lseek(fd, sizeof(kInterruptPrefix) - 1, SEEK_SET) >= 0 &&
                    ::write(fd, "1", 1) == 1;
    if (ok) (void)::fsync(fd);
    (void)::close(fd);
    return ok;
}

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

bool ArchiveRunningContext(const char* path) {
    UncleanExitInfo previous;
    bool unavailable = false;
    if (!ReadSessionInfo(path, previous, &unavailable)) return !unavailable;
    // A confirmed fault still belongs to the signal writer until teardown.
    // After release or process restart it is an ordinary pending incident.
    if (previous.confirmed_interrupted && session_context.size &&
        !std::strcmp(path, session_context.path)) return false;
    const std::string key = HashString(SessionJson(previous, true));
    const std::string saved = std::string(path) + kInterruptedSuffix + key;
    if (!HexDigest(key) || ::rename(path, saved.c_str()) != 0) return false;
    return SyncParent(saved);
}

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
} // namespace

void SaveCrashContextFromSignal(const char* bundle_path) {
    if (context_busy.test_and_set(std::memory_order_acquire)) return;
    if (session_context.size && !bundle_path) {
        (void)MarkInterrupted(session_context.path);
    } else if (session_context.size) {
        char path[384]{};
        size_t len = 0;
        while (len + 5 < sizeof(path) && bundle_path[len]) {
            path[len] = bundle_path[len];
            ++len;
        }
        if (!bundle_path[len]) {
            std::memcpy(path + len, ".ctx", 5);
            const int fd = ::open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            if (fd >= 0) {
                const bool ok = ::write(fd, session_context.json, session_context.size) ==
                                static_cast<ssize_t>(session_context.size);
                if (ok) (void)::fsync(fd);
                (void)::close(fd);
                if (!ok) (void)::unlink(path);
            }
        }
    }
    context_busy.clear(std::memory_order_release);
}

bool ConfirmInterruptedSession(const char* lock_path) {
    UncleanExitInfo info;
    return ReadSessionInfo(lock_path, info) && MarkInterrupted(lock_path);
}

bool AttachCrashContext(const char* bundle_path, const char* lock_path) {
    UncleanExitInfo info;
    if (!bundle_path || !ReadSessionInfo(lock_path, info)) return false;
    const auto context = std::string(bundle_path) + ".ctx";
    if (::access(context.c_str(), F_OK) == 0) return false;
    const auto local = SessionJson(info, true);
    return WriteFileAtomicNoFollow(context.c_str(), local.data(), local.size());
}

uint32_t CountPendingCrashes(const char* pending_dir, const char* lock_path) {
    const char* use_dir = (pending_dir && pending_dir[0]) ? pending_dir : kDefaultPendingCrashesDir;
    const auto files = ListPendingCrashFiles(use_dir);
    const char* use_lock = (lock_path && lock_path[0]) ? lock_path : kDefaultRunningLockPath;
    return PendingSessions(use_lock, files).total;
}

HandshakeStatus VerifyServerHandshake(const TesterConfig& cfg, HandshakeResult& out,
                                      const char* ps5_model, const char* os_info) {
    out = HandshakeResult{};
    out.pending_crashes_found = CountPendingCrashes();
    if (!cfg.valid) {
        out.status = HandshakeStatus::MissingConfig;
        out.server_message = "Tester config missing or incomplete";
        return out.status;
    }
    if (!ServerUrlMatchesRequiredHost(cfg.server_url, CompileTimeRequiredHost())) {
        out.status = HandshakeStatus::MissingConfig;
        out.server_message = "Server host does not match pinned build host";
        return out.status;
    }

    const std::string hwid = ComputeHardwareIdHash(&cfg);
    if (!HexDigest(hwid)) {
        out.status = HandshakeStatus::Offline;
        out.server_message = "Unable to compute console hardware identifier";
        return out.status;
    }

    const std::string model = (ps5_model && ps5_model[0]) ? std::string(ps5_model) : DetectPs5Model();
    const std::string os = (os_info && os_info[0]) ? std::string(os_info) : DetectOsInfo();
    const bool sim_fat = CurrentSimFatSlim();

    std::string body = "{";
    body += "\"tester_key\":\"" + JsonEscape(cfg.tester_key) + "\",";
    body += "\"hardware_id\":\"" + hwid + "\",";
    body += "\"git_rev\":\"" + JsonEscape(MARIACHII_GIT_REV) + "\",";
    body += "\"build_tag\":\"" + JsonEscape(CurrentBuildTag()) + "\",";
    body += "\"ps5_model\":\"" + JsonEscape(model) + "\",";
    body += "\"os_info\":\"" + JsonEscape(os) + "\",";
    body += "\"sim_fat_slim\":";
    body += (sim_fat ? "true" : "false");
    body += ",\"session_state\":\"menu\"";
    AppendPlayClock(body);
    body += "}";

    CurlSession http;
    const HttpResult res = http.Request(cfg, "POST", "/v1/handshake", "application/json",
                                        reinterpret_cast<const uint8_t*>(body.data()), body.size(),
                                        {}, {}, 15L);
    out.http_status = res.status;
    if (!res.transport_ok) {
        out.status = HandshakeStatus::Offline;
        out.server_message = res.error.empty() ? "Server unreachable" : res.error;
        return out.status;
    }

    (void)JsonGetString(res.body, "required_rev", out.required_rev);
    (void)JsonGetString(res.body, "message", out.server_message);
    (void)JsonGetString(res.body, "tester_name", out.tester_name);

    if (res.status == 200) {
        // Recovery and presence both depend on the hub acknowledging this build.
        bool ok_flag = false;
        if (IsJsonObjectString(res.body) && JsonGetBool(res.body, "ok", ok_flag) && ok_flag) {
            out.status = HandshakeStatus::Ok;
            return out.status;
        }
    } else if (res.status == 426) {
        out.status = HandshakeStatus::OutdatedBuild;
        return out.status;
    } else if (res.status == 403) {
        std::string err_code;
        if (IsJsonObjectString(res.body) && JsonGetString(res.body, "error", err_code) &&
            err_code == "hardware_mismatch") {
            out.status = HandshakeStatus::HardwareMismatch;
            return out.status;
        }
        out.status = HandshakeStatus::RevokedKey;
        return out.status;
    } else if (res.status == 401) {
        out.status = HandshakeStatus::RevokedKey;
        return out.status;
    }

    out.status = HandshakeStatus::Offline;
    if (out.server_message.empty()) {
        out.server_message = "Unexpected server response";
    }
    return out.status;
}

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

bool AcquireRunningLock(const char* lock_path, uint64_t program_id, const char* title) {
    const char* use_path = (lock_path && lock_path[0]) ? lock_path : kDefaultRunningLockPath;
    UncleanExitInfo info;
    info.program_id = program_id;
    info.title = title ? title : "";
    info.started_ns = platform::NowNs();
    info.git_rev = MARIACHII_GIT_REV;
    info.ps5_model = DetectPs5Model();
#ifndef MARIACHII_HOST_BUILD
    TesterConfig cfg;
    if (!LoadTesterConfig(kDefaultConfigPath, &cfg) || !HexDigest(info.local_owner = UploadOwner(cfg))) return false;
#endif
    if (context_busy.test_and_set(std::memory_order_acquire)) return false;
    const bool archived = ArchiveRunningContext(use_path);
    if (archived) session_context.size = 0;
    const bool ok = archived && WriteRunningContext(use_path, info);
    context_busy.clear(std::memory_order_release);
    return ok;
}

bool RefreshRunningIdentity(uint64_t program_id, const char* title, const char* marker) {
    if (!program_id || !marker || !*marker || context_busy.test_and_set(std::memory_order_acquire)) return false;
    UncleanExitInfo info;
    bool ok = OwnRunningContext(marker, info);
    if (ok && (info.program_id != program_id || (title && info.title != title))) {
        info.program_id = program_id;
        if (title) info.title = title;
        ok = WriteRunningContext(marker, info);
    }
    context_busy.clear(std::memory_order_release);
    return ok;
}

bool ReleaseRunningLock(const char* lock_path) {
    const char* use_path = (lock_path && lock_path[0]) ? lock_path : kDefaultRunningLockPath;
    if (context_busy.test_and_set(std::memory_order_acquire)) return false;
    UncleanExitInfo info;
    const bool ok = (::access(use_path, F_OK) != 0 && errno == ENOENT) ||
                    (OwnRunningContext(use_path, info) && ::unlink(use_path) == 0);
    if (std::strcmp(use_path, session_context.path) == 0) session_context.size = 0;
    context_busy.clear(std::memory_order_release);
    return ok;
}

bool ConsumeUncleanExitMarker(const char* lock_path, UncleanExitInfo* out) {
    if (out) *out = UncleanExitInfo{};
    const char* use_path = (lock_path && lock_path[0]) ? lock_path : kDefaultRunningLockPath;
    UncleanExitInfo info;
    if (!ReadSessionInfo(use_path, info) || !info.detected || ::unlink(use_path) != 0) return false;
    if (out) *out = std::move(info);
    return true;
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
