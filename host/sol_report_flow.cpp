// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Driven by sol_reports_test.py in a disposable directory. Only the transport
// endpoint and capture source differ from the on-device reporting path.
#include "src/report_capture.h"
#include "src/tester_startup.h"
#include "ui/quick_menu.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>

namespace mariachii::sol_test {
using namespace mariachii;
using namespace mariachii::gpu;
using namespace mariachii::platform::tester;
using namespace mariachii::ui::sol;
constexpr uint64_t kFixtureId = 0x0100123400000000ull;
constexpr TesterStartup kStartup{"crashes", "running.test"};

void Require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "report integration: %s\n", message);
        std::exit(1);
    }
}

// An unavailable pause-time audio sample must not invalidate an otherwise
// complete recording. Exercise the local review boundary without any uploads.
void CheckOptionalCounters() {
    char dir[] = "counter-test-XXXXXX";
    Require(::mkdtemp(dir) != nullptr, "counter test directory");
    DebugControlState dbg{};
    const ReportIncident::Audio audio{1280, 2, 0, 0, 0, true, false};
    const auto incident = ReportIncident::Snapshot(&dbg, 100, &audio);
    Require(incident.incomplete && incident.diagnostics.find("\"buffer_sample_available\":false") !=
            std::string::npos, "missing queue sample recorded");
    for (bool mismatch : {false, true}) {
        BugCaptureCoordinator capture;
        ui::UiBitmap paused{8, 8, std::vector<uint8_t>(8 * 8 * 4, 255)};
        Require(capture.Start(Action::ReportFlicker, &dbg, std::move(paused), "Counters", kFixtureId,
                              dir, 200 + mismatch, incident, {}, {}, BugCaptureCoordinator::Mode::Replay),
                "begin explicit recording");
        const auto id = capture.MframeRequestId();
        auto burst = std::make_shared<DebugControlState::NativeBurst>();
        burst->width = 960;
        burst->height = 540;
        burst->count = Menu::kFlickerFrames;
        const size_t stride = burst->width * burst->height * 4;
        burst->owned = std::make_unique<uint8_t[]>(burst->count * stride);
        burst->pixels = burst->owned.get();
        for (unsigned i = 0; i < burst->count; ++i) {
            Require(id && dbg.SelectMframe(31 + i, {}) == id, "select explicit present");
            burst->ids[i] = 31 + i;
            burst->owned[i * stride] = uint8_t(31 + i);
        }
        if (mismatch) ++burst->ids[5];
        dbg.PublishNativeBurst(capture.NativeRequestId(), burst);
        dbg.DeliverMframe(id, true, {{'M', 'S', 'E', 'Q', '0', '1'}});
        BugReportRequest draft;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!capture.Poll(300, &dbg, [&](BugReportRequest&& req) { draft = std::move(req); })) {
            Require(std::chrono::steady_clock::now() < deadline, "counter test timeout");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto loop = capture.TakeLoop();
        if (mismatch) {
            incident.ApplyCounterWarning(draft);
            Require(draft.capture_error == "Frame IDs do not match" && (loop.empty() || loop.front().rgba.empty()),
                    "missing counters never hide a pairing error");
            continue;
        }
        Require(draft.capture_error.empty() && draft.spool && !draft.paused_png.empty() &&
                draft.extra_screenshots_png.size() == 5 && draft.payload_type == "mseq" &&
                draft.native_frame_ids == std::vector<uint64_t>{31, 32, 33, 34, 35, 36},
                "review complete evidence before applying counters warning");
        for (size_t i = 0; i < loop.size(); ++i)
            Require(!loop[i].rgba.empty() && loop[i].rgba[0] == 31 + i, "six ordered preview images");
        incident.ApplyCounterWarning(draft);
        Require(draft.capture_error == "Some incident counters were unavailable",
                "preserve the partial receipt warning after review");
    }
    Require(!::rmdir(dir), "counter drafts and journals released");
    std::puts("PASS optional counters preserve paired preview and genuine media failures");
}

void PreviousSessions() {
    Require(AcquireRunningLock(kStartup.marker, kFixtureId, "Sol clean control"), "start clean");
    Require(ReleaseRunningLock(kStartup.marker), "close clean");
    Require(AcquireRunningLock(kStartup.marker, kFixtureId, "Sol R07 fixture"), "start bundle");
    Require(AttachCrashContext("crashes/bound_1167001.mcrash", kStartup.marker), "attach prior context");
    Require(ReleaseRunningLock(kStartup.marker), "close bundle fixture");
    Require(AcquireRunningLock(kStartup.marker, kFixtureId + 1, "Sol R08 fixture"), "start prior session");
    Require(ConfirmInterruptedSession(kStartup.marker), "interruption fixture");
    Require(CountPendingCrashes(kStartup.directory, kStartup.marker) == 2, "two prior sessions");
}

Action Tap(Menu& menu, uint32_t buttons) {
    menu.Tick(menu.time + 20, {});
    return menu.Tick(menu.time + 20, Input{buttons});
}

void Pick(Menu& menu, int method) {
    auto tap = [&](uint32_t buttons) { return Tap(menu, buttons); };
    menu.Open(5000, 2000, false);
    tap(0x10);
    tap(0x10);
    tap(0x4000);
    Require(menu.page == Page::ReportBug, "menu shortcut");
    for (int i = 1; i < std::min(4, method); ++i) tap(0x40);
    Require(tap(0x4000) == Action::None && menu.page == Page::ReportReview, "local review");
    for (int i = 4; i < method; ++i) tap(0x20);
    Require(menu.symptom == std::max(0, method - 4), "selected symptom");
    if (method <= 4) {
        if (method == 2 || method == 4) Require(!menu.Enabled(4), "sequence required before Send");
        for (unsigned i = 0; i < 3 && menu.focus != 3; ++i) tap(0x40);
        Require(menu.focus == 3 && tap(0x4000) == Action::CaptureReplay, "explicit local capture");
        if (method == 4) {
            // Only the native session has a running guest and an audio pump.
            Require(menu.AudioReview() && menu.ReplayFrames() == 60, "audio recording interval");
            menu.Completed(Action::CaptureReplay, false, "No guest audio in the transport fixture");
            Require(!menu.Enabled(4) && !menu.attached_frames && tap(0x2000) == Action::None &&
                    menu.page == Page::ReportBug, "cannot send an unrecorded audio draft");
        } else {
            menu.preparing_replay = true;
            Require(tap(0x4000) == Action::None && !menu.Enabled(4), "no send during capture");
        }
        return;
    }
    tap(0x10);
    Require(menu.focus == 4 && tap(0x4000) == menu.report_action, "explicit Send");
}

void CheckDelivery(TesterClient& client, int method, bool stalled, bool dropped = false, bool paused = false) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(25);
    while (client.Busy() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const auto progress = client.GetUploadProgress();
    Require(!client.Busy(), "delivery timeout");
    if (dropped) {
        Require(client.HasPending() && progress.state == UploadState::Retryable,
                "keep local copy until a durable receipt arrives");
        return;
    }
    std::printf("R0%d id=%s state=%d frames=%u fallback=%d type=%s bytes=%llu error=%s\n",
                method, progress.report_id.c_str(), int(progress.state), progress.native_frames,
                progress.paused_fallback, progress.payload_type.c_str(),
                static_cast<unsigned long long>(progress.bytes_sent), progress.error.c_str());
    Require(!client.HasPending() && !progress.report_id.empty(), "receipt or queue");
    Require(progress.paused_only == paused, "delivery mode");
    if (paused) {
        Require(progress.paused_fallback && progress.native_frames == 0 && progress.payload_type == "none" &&
                progress.state == UploadState::Done, "paused-only report must be complete");
    }
    const int files = paused || stalled ? 1 : method == 2 ? 8 : method <= 3 ? 3 : 2;
    Require(progress.attachment_count == files, "receipt must include the paused image and any replay");
    if (stalled)
        Require(progress.state == UploadState::Partial && progress.paused_fallback &&
                    progress.native_frames == 0, "paused evidence must be labelled");
    else
        Require(progress.state == UploadState::Done, "complete delivery");
}

void PopulateHistory(DebugControlState& dbg) {
    dbg.live_pads[0].connected = true;
    dbg.live_pads[0].npad_style = 3;
    for (unsigned i = 1; i <= 200; ++i) {
        DebugStatusSnapshot status{};
        status.present_num = i;
        status.dm_free_mib = i == 198 ? 87 : 2140;
        FrameStatsSample sample{};
        sample.present_num = i;
        sample.dt_ms = i == 198 ? 120.5f : 16.67f;
        sample.gpu_ms = 8.1f;
        dbg.PublishStatusAndFrameStats(status, sample);
    }
}

// Deliver the same raw recorder output for both the fast protocol test and
// the native PS5-style event loop. Only the former advances a virtual clock.
std::vector<uint8_t> SupplyFrames(int method, const char* frames, BugCaptureCoordinator& capture,
                                  DebugControlState& dbg, bool late_frame, uint64_t t0,
                                  const std::function<void(uint64_t)>& advance = {}) {
    const unsigned n = method == 2 ? 6 : 1;
    constexpr size_t w = 1920, h = 1080, size = w * h * 4;
    const auto name = std::string(frames) + (n == 6 ? "/six.mseq" : "/one.mframe");
    std::ifstream native(name + ".native", std::ios::binary);
    std::vector<uint8_t> pixels(size * n);
    uint64_t ordering = 0;
    uint64_t ids[6]{};
    native.read(reinterpret_cast<char*>(&ordering), sizeof(ordering));
    native.read(reinterpret_cast<char*>(ids), n * sizeof(uint64_t));
    native.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
    Require(native.good() && native.peek() == EOF && ordering <= 1, "missing paired NRO capture");
    for (unsigned f = 0; f < n; ++f) {
        const auto p = f * size + (540 * w + 960) * 4;
        Require(ids[f] == f + 1 && pixels[p] == ((f & 1) ? 224 : 32) && pixels[p+1] == 17 + 31 * f,
                "independent color and sequence control");
    }
    auto burst = std::make_shared<DebugControlState::NativeBurst>();
    burst->width = w;
    burst->height = h;
    burst->bgra = ordering;
    burst->count = n;
    burst->pixels = pixels.data();
    const auto request = capture.MframeRequestId();
    Require((request != 0) == (method <= 3), "replay requirement");
    if (request) {
        std::vector<PassBatch> drawn(1);
        drawn[0].draw_count = 1;
        if (advance) advance(ids[0]);
        Require(dbg.SelectMframe(ids[0], drawn) == request, "select exact replay frame");
        std::ifstream file(name, std::ios::binary | std::ios::ate);
        Require(file.good(), "missing recorded frames");
        // Cached inputs can outrun the disk. Exercise backpressure without
        // sleeping, with both small chunks and non-aligned ring wraps.
        const bool large = file.tellg() > (512 << 20);
        file.seekg(0);
        std::vector<uint8_t> data(large ? (1u << 20) - 13u : 4001u);
        while (file.read(reinterpret_cast<char*>(data.data()), data.size()) || file.gcount()) {
            Require(DebugControlState::SendCaptureChunk(&dbg, request, data.data(),
                    static_cast<size_t>(file.gcount())), "replay stream");
        }
        Require(file.eof() && !file.bad(), "replay stream read");
    }
    // Distinguish a stalled guest from a late present just before the deadline.
    const bool stalled = method == 6 && !late_frame;
    if (method == 6 && t0) {
        capture.Poll(t0 + 450'000'000ull, &dbg, [](BugReportRequest&&) {
            Require(false, "stalled guest accepted before evidence or deadline");
        });
    }
    if (!stalled) {
        if (request) {
            for (unsigned i = 0; i < n; ++i) {
                if (i && advance) advance(ids[i]);
                if (i) Require(dbg.SelectMframe(ids[i], std::vector<PassBatch>(1)) == request, "pair selection");
                dbg.AppendPairedImage(ids[i], pixels.data() + i*size, w, h, ordering != 0);
                if (advance) dbg.PublishStatus(DebugStatusSnapshot{ids[i]});
            }
            dbg.DeliverMframe(request, true, {});
        } else {
            burst->ids[0] = ids[0];
            dbg.PublishNativeBurst(capture.NativeRequestId(), burst);
        }
        if (!advance) dbg.PublishStatus(DebugStatusSnapshot{200 + n});
    }
    // The unpaired readback path borrows these bytes through Poll.
    return pixels;
}

void Report(int method, const char* frames, TesterClient& client, const TesterConfig& cfg,
            bool late_frame, bool dropped = false) {
    Menu menu;
    Pick(menu, method);
    // R04 here covers the earlier image-and-counters wire format, separately
    // from the failed recording above. The native run requires real stereo PCM.
    if (method == 4) std::puts("R04 legacy transport only, no audio clip. Use --native-menu for guest audio.");
    const Action choice = method == 4 ? Action::ReportAudioSoftlock : menu.report_action;
    const bool replay = method <= 3;
    DebugControlState dbg{};
    PopulateHistory(dbg);
    const ReportIncident::Audio sound{1234567, 12, 11, 128, 7, true};
    const uint64_t t0 = 10000000000ull + method * 1000000000ull;
    const ReportIncident::Controls mapping{0, 1, 2, true};
    auto incident = ReportIncident::Snapshot(&dbg, t0, &sound, &mapping);
    const std::string tag = "Sol R0" + std::to_string(method) + " fixture";
    BugCaptureCoordinator capture;
    const unsigned n = method == 2 ? 6 : 1;
    if (replay) {
        Require(menu.ReplayFrames() == n && !menu.SelectedInputs().Active(), "reference capture inputs");
        incident.AddInputs(menu.SelectedInputs(), n);
    }
    const char* symptom = method >= 4 ? Menu::symptoms[menu.symptom] : "";
    constexpr unsigned w = 1920, h = 1080;
    constexpr size_t size = w * h * 4;
    // Distinguish every paused image from the native frames, even on timeout.
    ui::UiBitmap paused{w, h, {}};
    paused.rgba.resize(size);
    for (size_t p = 0; p < size; p += 4) {
        paused.rgba[p] = 19;
        paused.rgba[p + 1] = static_cast<uint8_t>(200 + method);
        paused.rgba[p + 2] = 137;
        paused.rgba[p + 3] = 255;
    }
    Require(capture.Start(choice, &dbg, std::move(paused), tag, kFixtureId, "outbox", t0,
                          incident, symptom, tag, replay ? BugCaptureCoordinator::Mode::Replay :
                                                                BugCaptureCoordinator::Mode::Live), "capture start");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(25);
    const bool stalled = method == 6 && !late_frame;
    const auto readback = SupplyFrames(method, frames, capture, dbg, late_frame, t0);
    bool submitted = false;
    while (!submitted && std::chrono::steady_clock::now() < deadline) {
        const auto now = t0 + (stalled ? 600'000'000ull : method == 6 ? 490'000'000ull : 130'000'000ull);
        capture.Poll(now, &dbg, [&](BugReportRequest&& r) {
            Require(!submitted && !r.screenshot_png.empty(), "exactly one capture");
            Require(r.extra_screenshots_png.size() == n - 1, "native evidence count");
            if (replay) {
                Require(!client.Busy() && !client.HasPending() && r.capture_error.empty() &&
                        !r.paused_png.empty() && !r.payload_path.empty() && r.spool &&
                        r.payload_type == (n == 6 ? "mseq" : "mframe") && r.native_frame_ids.size() == n,
                        "complete local replay before Send");
                for (unsigned i = 0; i < n; ++i) Require(r.native_frame_ids[i] == 1 + i, "ordered presents");
                if (n == 6) {
                    const auto loop = capture.TakeLoop();
                    for (unsigned i = 0; i < n; ++i)
                        Require(loop[i].w == 960 && loop[i].h == 540 && loop[i].rgba.size() == 960 * 540 * 4 &&
                                loop[i].rgba[(270 * 960 + 480) * 4 + 1] == 17 + 31 * i, "ordered loop preview");
                }
                incident.ApplyCounterWarning(r);
                menu.preparing_replay = false;
                menu.replay_ready = true;
                menu.Completed(Action::CaptureReplay, true);
                Require(menu.Looping() == (n == 6) && menu.focus == 4 && menu.Enabled(4) &&
                        Tap(menu, 0x4000) == choice, "explicit Send after capture");
            } else if (method == 4) {
                Require(r.diagnostics_json.find("\"recorded\":false") != std::string::npos &&
                        r.diagnostics_json.find("\"clip\"") == std::string::npos, "legacy counters only");
            }
            Require(client.SubmitBugReport(cfg, std::move(r)), "submit capture");
            submitted = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Require(submitted, "capture timeout");
    CheckDelivery(client, method, stalled, dropped);
}

void RetryFlicker(TesterClient& client, const TesterConfig& cfg) {
    Require(client.HasPending() && !client.Busy(), "local queue after relaunch");
    Menu menu;
    uint64_t clock = 9000;
    menu.Open(clock, 0);
    menu.report = client.GetUploadProgress();
    menu.SetDelivery(false, true);
    auto tap = [&](unsigned mask) {
        menu.Tick(clock += 16, {});
        return menu.Tick(clock += 16, Input{mask});
    };
    tap(0x10);
    tap(0x10);
    Require(tap(0x4000) == Action::None && menu.page == Page::ReportBug && menu.focus == 5,
            "reopen a queued report from the main menu");
    Require(tap(0x4000) == Action::None && menu.page == Page::Delivery && menu.focus == 0,
            "open receipt without resending");
    Require(tap(0x40) == Action::None && tap(0x4000) == Action::RetryUpload, "real retry selection");
    Require(client.RetryPending(cfg), "resume after restart");
    CheckDelivery(client, 2, false);
}
#ifdef MARIACHII_SOL_SESSION_TEST
int RunMenu(int method, const char* frames, bool retry);
int RunGuestReport(const char* executable, int method, bool replay);
#endif
} // namespace mariachii::sol_test

int RunSolLoopback(int argc, char** argv) {
    using namespace mariachii::sol_test;
    if (argc == 2 && std::string_view(argv[1]) == "--counter-test") {
        CheckOptionalCounters();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--seed") {
        CheckOptionalCounters();
        PreviousSessions();
        return 0;
    }
    const std::string_view mode = argc > 1 ? argv[1] : "";
    const bool reject = mode == "--reject-certificate";
    const bool retry = mode == "--retry-tls";
    const bool dropped = mode == "--interrupt-tls";
    const bool late_frame = argc == 5 && std::string_view(argv[4]) == "--late-frame";
    bool live_flicker = false, live_menu = false, live_paused = false;
#ifdef MARIACHII_SOL_SESSION_TEST
    live_flicker = mode == "--loopback-tls" && argc == 5 && std::string_view(argv[4]) == "--guest-flicker";
    live_menu = mode == "--loopback-tls" && argc == 5 && std::string_view(argv[4]) == "--guest-menu";
    live_paused = mode == "--loopback-tls" && argc == 5 && std::string_view(argv[4]) == "--guest-paused";
#endif
    Require((reject && argc == 3) ||
            ((argc == 4 || late_frame || live_flicker || live_menu || live_paused) &&
                 (mode == "--loopback" || mode == "--loopback-tls" || retry || dropped)),
            "usage: --loopback[-tls] port frames [--late-frame] or --reject-certificate port");
    const std::string port = argv[2];
    unsigned value = 0;
    const auto result = std::from_chars(port.data(), port.data() + port.size(), value);
    Require(result.ec == std::errc{} && result.ptr == port.data() + port.size() &&
            value > 1023 && value <= 65535, "invalid loopback port");
    TesterConfig cfg{};
    if (mode == "--loopback") {
        cfg.server_url = "http://127.0.0.1:" + port;
        Require(bool(std::getline(std::cin, cfg.tester_key)), "missing disposable test account");
        cfg.valid = true;
    } else {
        Require(LoadTesterConfig("loopback.ini", &cfg, nullptr, "127.0.0.1") &&
                cfg.server_url == "https://127.0.0.1:" + port && cfg.fallback_ip.empty(),
                "disposable TLS configuration");
    }
    auto checked = kStartup.Check(cfg);
    if (reject) {
        Require(checked.status == HandshakeStatus::Offline && checked.http_status == 0 &&
                CountPendingCrashes(kStartup.directory, kStartup.marker) == 2,
                "invalid certificate must preserve unsent data");
        return 0;
    }
    Require(checked.status == HandshakeStatus::Ok && checked.pending_crashes_found == (retry ? 0u : 2u),
            "handshake");
    const auto recovery_start = std::chrono::steady_clock::now();
    auto stats = kStartup.Recover(cfg, checked);
    const auto elapsed = std::chrono::steady_clock::now() - recovery_start;
    std::printf("startup_cost recovery_ms=%.3f records=%u\n",
                std::chrono::duration<double, std::milli>(elapsed).count(), unsigned(stats.uploaded));
    Require(stats.uploaded == (retry ? 0u : 2u) && !stats.failed && stats.unclean_exit_reported == !retry,
            "startup recovery");
    auto second = kStartup.Check(cfg);
    Require(second.status == HandshakeStatus::Ok && second.pending_crashes_found == 0, "startup dedup");
#ifdef MARIACHII_SOL_SESSION_TEST
    Require(mode != "--loopback" && !late_frame, "native session uses TLS and a real clock");
    auto& client = GlobalTesterClient();
    for (int i = retry ? 2 : 1; i <= (dropped ? 2 : 6); ++i) {
        const bool replay = i == 2 || (!live_paused && i <= 3);
        if (i == 4 || live_paused || live_menu || (live_flicker && i == 2))
            Require(RunGuestReport(argv[0], i, replay) == 0, "live guest menu report");
        else Require(RunMenu(i, argv[3], retry && i == 2) == 0, "native menu report");
        CheckDelivery(client, i, false, dropped && i == 2, !replay);
    }
#else
    TesterClient client("outbox/pending_report");
    if (retry) RetryFlicker(client, cfg);
    for (int i = retry ? 3 : 1; i <= (dropped ? 2 : 6); ++i)
        Report(i, argv[3], client, cfg, late_frame, dropped && i == 2);
#endif
    client.Shutdown();
    return 0;
}
