// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "platform/tester_client_internal.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

namespace mariachii::platform::tester {

namespace detail {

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
                    size_t* key_pos, size_t from) {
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
                             struct stat* opened, bool* missing) {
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


// Bound sorting and marker matching on the way Home. Startup has no
// deadline and always indexes the entire queue.
bool DeferCrashScan(uint64_t deadline, size_t records) {
    constexpr size_t kHomeMaxRecords = 128;
    return deadline && (records > kHomeMaxRecords || platform::NowNs() >= deadline);
}

std::vector<PendingCrashFile> ListPendingCrashFiles(const char* pending_dir, uint64_t deadline,
                                                    bool* unavailable) {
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


std::string HashString(const std::string& s) {
    return Sha256HexBytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

std::string UploadOwner(const TesterConfig& cfg) {
    return HashString(cfg.server_url + "\n" + cfg.tester_key);
}


bool OwnedPayload(const std::string& slot, const std::string& path) {
    const std::string prefix = ParentDirectory(slot) + "/bug_cap_";
    if (path.compare(0, prefix.size(), prefix) != 0) return false;
    const auto dot = path.find_first_not_of("0123456789", prefix.size());
    return dot != std::string::npos && dot > prefix.size() &&
           (path.substr(dot) == ".mseq" || path.substr(dot) == ".mframe");
}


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


bool PendingIo(const std::string& slot, PendingReport& report, bool writing, bool acknowledged,
               bool* torn_receipt) {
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


constexpr char kInterruptPrefix[] = "{\"interrupted\":";
struct SessionContext {
    char path[512]{};
    char json[4096]{};
    size_t size = 0;
};
SessionContext session_context;
std::atomic_flag context_busy = ATOMIC_FLAG_INIT;

std::string SessionJson(const UncleanExitInfo& info, bool local) {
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

bool ReadSessionInfo(const char* path, UncleanExitInfo& info, bool* unavailable) {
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


} // namespace detail

using namespace detail;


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


} // namespace mariachii::platform::tester

#endif // defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
