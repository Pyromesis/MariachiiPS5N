// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tester_client_test_internal.h"

namespace mariachii::tester_client_test {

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


} // namespace mariachii::tester_client_test

using namespace mariachii::tester_client_test;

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
