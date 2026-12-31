// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "tester_client_test_internal.h"

namespace mariachii::tester_client_test {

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


} // namespace mariachii::tester_client_test
