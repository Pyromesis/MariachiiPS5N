// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/report_capture.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#include "kernel/deadline_sched.h"
#include "platform/file_status.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <new>
#include <time.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetprio(pthread_t, int);
extern "C" int scePthreadSetaffinity(pthread_t, uint64_t);
#endif
#ifndef MARIACHII_GIT_REV
#define MARIACHII_GIT_REV "unknown"
#endif

namespace mariachii {
using namespace platform::tester;
using Debug = gpu::DebugControlState;
using Action = ui::sol::Action;

namespace {
constexpr size_t kQueueLimit = 16u << 20;
constexpr uint64_t kLiveWriteStallNs = 250'000'000;
constexpr uint64_t kPausedWriteStallNs = 12'000'000'000;
constexpr uint64_t kReplaySessionNs = 3ull * 3600'000'000'000ull;
constexpr char kCounterWarning[] = "Some incident counters were unavailable";

// Absolute deadline required by the SDK condition-variable API.
bool Deadline(timespec& until, uint64_t ns) {
    if (::clock_gettime(CLOCK_REALTIME, &until)) return false;
    until.tv_nsec += static_cast<long>(ns);
    if (until.tv_nsec >= 1'000'000'000) {
        ++until.tv_sec;
        until.tv_nsec -= 1'000'000'000;
    }
    return true;
}

uint32_t Micros(double ms) {
    return ms >= 0 && ms <= 60000 ? static_cast<uint32_t>(ms * 1000.0 + 0.5) : 0;
}

bool Simulated() {
    return HOT_PARAM(sim_dm_ballast_mib) > 0u || HOT_PARAM(sim_gpu_scale_pct) > 100u;
}

// The source contains fixed ASCII field names, counters and enum values only.
void Number(std::string& s, const char* name, uint64_t value) {
    s += ",\"";
    s += name;
    s += "\":";
    s += std::to_string(value);
}

struct Samples {
    gpu::DebugStatusSnapshot status{};
    gpu::FrameStatsCollector stats{};
    Debug::IncidentFrame recent[Debug::kIncidentFrames]{};
    uint32_t styles[Debug::kMaxRemotePads]{};
    unsigned count = 0, connected = 0;
};
} // namespace

ReportIncident ReportIncident::Snapshot(Debug* dbg, uint64_t now, const Audio* audio, const Controls* controls) {
    // Do not sort statistics or format strings while the producer is locked.
    auto snap = std::make_unique<Samples>();
    const bool sampled = dbg && pthread_mutex_trylock(&dbg->mtx) == 0;
    if (sampled) {
        snap->status = dbg->last_status;
        snap->stats = dbg->frame_stats;
        snap->count = dbg->incident_count;
        for (unsigned i = 0; i < snap->count; ++i) {
            const unsigned idx = (dbg->incident_at + Debug::kIncidentFrames - snap->count + i) % Debug::kIncidentFrames;
            snap->recent[i] = dbg->incident_frames[idx];
        }
        for (const auto& pad : dbg->live_pads) {
            if (pad.connected) snap->styles[snap->connected++] = pad.npad_style;
        }
        pthread_mutex_unlock(&dbg->mtx);
    }
    const auto& st = snap->status;
    ReportIncident result{now, st.present_num, {}, !sampled || (audio && !audio->levels_available)};
    auto& out = result.diagnostics;
    out.reserve(12288);
    out = "{\"git_rev\":\"" MARIACHII_GIT_REV "\",\"incident_clock\":\"monotonic\"";
    Number(out, "menu_requested_ns", now);
    uint64_t free = 0, largest = 0, total = 0;
    if (platform::GetCachedDmStats(&free, &largest, &total)) {
        Number(out, "dm_total_mib", total >> 20);
        Number(out, "dm_free_mib", free >> 20);
        Number(out, "dm_largest_mib", largest >> 20);
    }
    out += sampled ? ",\"frame_sample_available\":true" : ",\"frame_sample_available\":false";
    if (sampled) {
        out += ",\"status\":{\"present\":" + std::to_string(st.present_num);
        Number(out, "passes", st.passes);
        Number(out, "draws", st.draws);
        Number(out, "shaders", st.shaders);
        Number(out, "vram_mib", st.vram_mib);
        Number(out, "dm_free_mib", st.dm_free_mib);
        Number(out, "dt_us", Micros(st.dt_ms));
        Number(out, "gpu_us", Micros(st.gpu_ms));
        Number(out, "parse_us", Micros(st.parse_ms));
        Number(out, "rec_us", Micros(st.rec_ms));
        Number(out, "wait_us", Micros(st.wait_ms));
        out += "},\"frame_stats\":";
        auto stats = snap->stats.FormatJson();
        // Do not forward a non-finite driver timing as invalid JSON.
        if (stats.find("nan") != std::string::npos || stats.find("inf") != std::string::npos)
            stats = "{\"invalid_timing\":true}";
        out += stats;
    }
    out += ",\"history_fields\":[\"observed_at_present\",\"display_interval_us\",\"gpu_us\","
           "\"dm_free_mib\",\"faults\",\"pso_compiles\"],\"history\":[";
    for (unsigned i = 0; i < snap->count; ++i) {
        const auto& f = snap->recent[i];
        char row[148];
        std::snprintf(row, sizeof(row), "%s[\"%llu\",%u,%u,%u,%u,%u]",
                      i ? "," : "", static_cast<unsigned long long>(f.present), f.dt_us, f.gpu_us,
                      f.dm_free_mib, f.faults, f.compiles);
        out += row;
    }
    out += "],\"controller_styles\":[";
    for (unsigned i = 0; i < snap->connected; ++i) {
        if (i) out += ',';
        out += std::to_string(snap->styles[i]);
    }
    out += ']';
    if (controls) {
        out += ",\"input\":{\"custom_mapping\":";
        out += controls->custom ? "true" : "false";
        Number(out, "a_source_index", controls->a);
        Number(out, "b_source_index", controls->b);
        Number(out, "touch_mode", controls->touch);
        out += '}';
    }
    if (audio) {
        out += ",\"audio\":{\"recorded\":false,\"running\":";
        out += audio->running ? "true" : "false";
        Number(out, "output_frames", audio->output_frames);
        Number(out, "underrun_grains", audio->underrun_grains);
        Number(out, "dropped_frames", audio->dropped_frames);
        if (audio->levels_available) {
            Number(out, "buffered_frames", audio->buffered);
            Number(out, "aux_buffered_frames", audio->aux_buffered);
        } else {
            out += ",\"buffer_sample_available\":false";
        }
        out += '}';
    }
    out += '}';
    return result;
}

void ReportIncident::ApplyCounterWarning(BugReportRequest& report) const {
    if (incomplete && report.capture_error.empty()) report.capture_error = kCounterWarning;
}

void ReportIncident::AddInputs(const ui::sol::StepInput& input, unsigned frames) {
    if (!frames || diagnostics.size() < 3 || diagnostics.back() != '}') return;
    diagnostics.pop_back();
    diagnostics += ",\"step_input\":{\"frames\":" + std::to_string(frames);
    Number(diagnostics, "buttons", input.Mask());
    Number(diagnostics, "dpad", input.dir[0]);
    Number(diagnostics, "left", input.dir[1]);
    Number(diagnostics, "right", input.dir[2]);
    diagnostics += "}}";
}

bool ReportIncident::AttachAudio(const std::vector<int16_t>& pcm, uint64_t first, uint64_t last) {
    if (!first || last < first || last - first != ui::sol::Menu::kAudioFrames - 1u) return false;
    constexpr char marker[] = "\"audio\":{\"recorded\":false";
    const auto at = diagnostics.find(marker);
    if (at == std::string::npos || pcm.empty() || pcm.size() > 2 * 240000 || pcm.size() % 2)
        return false;
    std::string clip = "\"audio\":{\"recorded\":true,\"clip\":{\"encoding\":\"pcm_s16le\","
                       "\"sample_rate\":48000,\"channels\":2,\"frames\":" +
                       std::to_string(pcm.size() / 2) + ",\"data\":\"";
    constexpr char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto byte = [&](size_t i) -> unsigned {
        return uint8_t(uint16_t(pcm[i / 2]) >> ((i % 2) * 8));
    };
    const size_t n = pcm.size() * 2;
    clip.reserve(clip.size() + 4 * ((n + 2) / 3) + 2);
    for (size_t i = 0; i < n; i += 3) {
        const unsigned x = (byte(i) << 16) | (i + 1 < n ? byte(i + 1) << 8 : 0u) |
                           (i + 2 < n ? byte(i + 2) : 0u);
        clip += digits[x >> 18];
        clip += digits[(x >> 12) & 63];
        clip += i + 1 < n ? digits[(x >> 6) & 63] : '=';
        clip += i + 2 < n ? digits[x & 63] : '=';
    }
    clip += "\"}";
    Number(clip, "game_frames", last - first + 1);
    clip += ",\"first_present\":\"" + std::to_string(first) + "\",\"last_present\":\"" + std::to_string(last) + "\"";
    diagnostics.replace(at, sizeof(marker) - 1, clip);
    return true;
}

// One worker owns the staging file, then encodes the detached image copies.
// Only the explicit capture producer can wait for a slot in this bounded
// queue. No debug or UI lock is held while the background writer makes room.
struct BugCaptureCoordinator::Job {
    pthread_t thread{};
    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
    pthread_cond_t space = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> done{false}, canceled{false};
    std::atomic<const char*> write_error{nullptr};
    std::atomic<const char*> frame_error{nullptr};
    std::atomic<size_t> written{0}, buffered{0};
    std::atomic<unsigned> encoded{0};
    std::atomic<bool> refresh{false};
    pthread_mutex_t display = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t displayed = PTHREAD_COND_INITIALIZER;
    bool grant = false;
    bool finishing = false, replay_complete = false, started = false;
    // Byte capacity includes the span being written. Tiny callbacks cannot
    // allocate an unbounded number of vectors while the file is busy.
    size_t consumed = 0, accepted = 0;
    size_t streamed = 0, before_last = 0, peak_queued = 0;
    uint64_t queue_wait_ns = 0, longest_wait_ns = 0;
    uint64_t write_ns = 0, checksum_ns = 0;
    uint32_t request_id = 0;
    std::unique_ptr<uint8_t[]> ring;
    bool explicit_replay = false;
    std::string path;
    int fd = -1;
    BugReportRequest report;
    ui::UiBitmap paused;
    Loop loop{};
    bool preview = false, warn_missing_counters = false;
    std::array<uint64_t, Debug::kMaxPairedFrames> replay_ids{}, native_ids{};
    unsigned replay_count = 0, native_count = 0, expected = 1;
    uint32_t width = 0, height = 0;
    bool bgra = false;
    std::unique_ptr<uint8_t[]> pixels;
    std::shared_ptr<Debug::NativeBurst> prefix;
    bool recover_prefix = false;
    struct RawFrame {
        uint64_t present = 0;
        uint32_t width = 0, height = 0;
        bool bgra = false;
        std::unique_ptr<uint8_t[]> data;
    };
    static constexpr size_t kMaxRawFramesQueued = 2u;
    std::deque<RawFrame> raw_frames;
    unsigned streamed_native_count = 0;
    ui::UiBitmap encode_scratch{};

    void RequestCancel() {
        canceled.store(true, std::memory_order_release);
        Finish();
    }

    void Stop() {
        if (started) {
            RequestCancel();
            pthread_join(thread, nullptr);
            started = false;
        }
    }

    void DiscardUnclaimed() {
        struct stat current{}, created{};
        if (fd >= 0 && !report.spool && !path.empty() && !::fstat(fd, &created) &&
            !platform::StatNoFollow(path.c_str(), &current) && S_ISREG(current.st_mode) &&
            !current.st_size && current.st_dev == created.st_dev && current.st_ino == created.st_ino)
            (void)::unlink(path.c_str());
    }

    ~Job() {
        Stop();
        DiscardUnclaimed();
        if (fd >= 0) ::close(fd);
        pthread_cond_destroy(&displayed);
        pthread_mutex_destroy(&display);
        pthread_cond_destroy(&space);
        pthread_cond_destroy(&cv);
        pthread_mutex_destroy(&mutex);
    }

    void Error(const char* why) {
        if (report.capture_error.empty()) report.capture_error = why;
    }

    void WriteError(const char* reason) {
        const char* empty = nullptr;
        write_error.compare_exchange_strong(empty, reason);
    }

    // This is the offscreen renderer, between transfers with no GPU, debug
    // or writer lock held. Lend the display for one standalone draw. The
    // separate mutex pins the grant until a claimed draw returns, even if
    // the deadline passes. A missing ticker cannot block the capture.
    void OfferRedraw() {
        if (!refresh.exchange(false, std::memory_order_acq_rel)) return;
        timespec until{};
        if (!Deadline(until, 25'000'000)) return;
        pthread_mutex_lock(&display);
        grant = true;
        while (grant && !canceled.load(std::memory_order_acquire)) {
            const int rc = pthread_cond_timedwait(&displayed, &display, &until);
            if (rc && rc != EINTR) break;
        }
        grant = false;
        pthread_mutex_unlock(&display);
    }

    // Wait only on the capture producer. A stepped recording has the game
    // paused, so the deadline measures an idle writer, not a slow full frame.
    // Bound each sleep independently of wall-clock adjustments and signals.
    void WaitForSpace(size_t n) {
        const auto begin = platform::NowNs();
        const uint64_t budget = explicit_replay ? kPausedWriteStallNs : kLiveWriteStallNs;
        auto progress = begin;
        auto drained = consumed;
        while (!finishing && !canceled.load() && !write_error.load() &&
               n > kQueueLimit - (accepted - consumed)) {
            const auto now = platform::NowNs();
            if (drained != consumed) {
                drained = consumed;
                progress = now;
            }
            if (now - progress >= budget) break;
            timespec deadline{};
            if (!Deadline(deadline, std::min<uint64_t>(budget - (now - progress), 250'000'000))) {
                WriteError("Replay storage timer unavailable");
                break;
            }
            const int rc = pthread_cond_timedwait(&space, &mutex, &deadline);
            if (rc == ETIMEDOUT && refresh.load(std::memory_order_acquire)) {
                pthread_mutex_unlock(&mutex);
                OfferRedraw();
                pthread_mutex_lock(&mutex);
            }
            if (rc && rc != EINTR && rc != ETIMEDOUT) {
                platform::Log("capture: writer wait failed rc=%d", rc);
                WriteError("Could not wait for replay storage");
                break;
            }
        }
        const auto elapsed = platform::NowNs() - begin;
        queue_wait_ns += elapsed;
        longest_wait_ns = std::max(longest_wait_ns, elapsed);
    }

    bool Enqueue(const uint8_t* p, size_t n, unsigned frame = 0) {
        if (!n) return true;
        pthread_mutex_lock(&mutex);
        if (finishing || canceled.load() || write_error.load()) {
            pthread_mutex_unlock(&mutex);
            return false;
        }
        if (!p || !ring) WriteError("Replay buffer unavailable");
        else if (n > kMaxReplayBytes - accepted) WriteError("Replay exceeds the 10 GiB capture limit");
        else if (n > kQueueLimit) WriteError("Replay block exceeds the 16 MiB buffer");
        else if (frame && n > kQueueLimit - (accepted - consumed)) WaitForSpace(n);
        const auto queued = accepted - consumed;
        if (!finishing && !canceled.load() && n > kQueueLimit - queued)
            WriteError(explicit_replay ? "Storage stopped responding for 12 s" : "Replay write timed out");
        const bool ok = !finishing && !canceled.load() && !write_error.load();
        if (ok) {
            const auto offset = accepted % kQueueLimit;
            const auto head = std::min(kQueueLimit - offset, n);
            std::memcpy(ring.get() + offset, p, head);
            if (n > head) std::memcpy(ring.get(), p + head, n - head);
            accepted += n;
            peak_queued = std::max(peak_queued, queued + n);
            if (frame) {
                streamed += n;
                if (frame < expected) before_last += n;
            }
            if (!queued) pthread_cond_signal(&cv);
        }
        pthread_mutex_unlock(&mutex);
        return ok;
    }

    bool EnqueueRawFrame(uint64_t present, const uint8_t* rgba, uint32_t w, uint32_t h, bool is_bgra) {
        if (!rgba || !w || !h || w > 1920u || h > 1080u) return false;
        const size_t bytes = size_t(w) * h * 4u;
        std::unique_ptr<uint8_t[]> copy(new (std::nothrow) uint8_t[bytes]);
        if (!copy) {
            const char* empty = nullptr;
            frame_error.compare_exchange_strong(empty, "Not enough memory for native frames");
            return false;
        }
        std::memcpy(copy.get(), rgba, bytes);
        pthread_mutex_lock(&mutex);
        const auto begin = platform::NowNs();
        const uint64_t budget = explicit_replay ? kPausedWriteStallNs : kLiveWriteStallNs;
        while (!finishing && !canceled.load(std::memory_order_acquire) &&
               raw_frames.size() >= kMaxRawFramesQueued) {
            const auto now = platform::NowNs();
            if (now - begin >= budget) break;
            timespec deadline{};
            if (!Deadline(deadline, std::min<uint64_t>(budget - (now - begin), 250'000'000))) break;
            const int rc = pthread_cond_timedwait(&space, &mutex, &deadline);
            if (rc == ETIMEDOUT && refresh.load(std::memory_order_acquire)) {
                pthread_mutex_unlock(&mutex);
                OfferRedraw();
                pthread_mutex_lock(&mutex);
            }
            if (rc && rc != EINTR && rc != ETIMEDOUT) break;
        }
        const bool ok = !finishing && !canceled.load(std::memory_order_acquire) &&
                        raw_frames.size() < kMaxRawFramesQueued;
        if (ok) {
            const bool wake = (consumed == accepted && raw_frames.empty());
            raw_frames.push_back(RawFrame{present, w, h, is_bgra, std::move(copy)});
            if (wake) pthread_cond_signal(&cv);
        }
        pthread_mutex_unlock(&mutex);
        return ok;
    }

    void PreviewDimensions(uint32_t src_w, uint32_t src_h, uint32_t& out_w, uint32_t& out_h) const {
        uint32_t tw = 960u, th = 540u;
        if (expected > 30u) {
            tw = 480u;
            th = 270u;
        } else if (expected > 12u) {
            tw = 640u;
            th = 360u;
        }
        out_w = std::min(src_w, tw);
        out_h = std::min(src_h, th);
    }

    void EncodeSingleFrame(uint64_t present, const uint8_t* src, uint32_t w, uint32_t h, bool is_bgra) {
        if (streamed_native_count >= native_ids.size()) {
            Error("Too many capture frames");
            return;
        }
        const size_t frame_bytes = size_t(w) * h * 4u;
        encode_scratch.w = w;
        encode_scratch.h = h;
        encode_scratch.rgba.resize(frame_bytes);
        for (size_t p = 0; p < frame_bytes; p += 4u) {
            encode_scratch.rgba[p] = src[p + (is_bgra ? 2 : 0)];
            encode_scratch.rgba[p + 1] = src[p + 1];
            encode_scratch.rgba[p + 2] = src[p + (is_bgra ? 0 : 2)];
            encode_scratch.rgba[p + 3] = 255;
        }
        if (preview) {
            uint32_t pw = w, ph = h;
            PreviewDimensions(w, h, pw, ph);
            loop.push_back((pw == w && ph == h) ? encode_scratch : ui::sol::Store::Resize(encode_scratch, pw, ph));
        }
        const unsigned idx = streamed_native_count;
        native_ids[idx] = present;
        if (idx && native_ids[idx] != native_ids[idx - 1] + 1) Error("Frame IDs do not match");
        std::vector<uint8_t> png;
        if (!ui::sol::Store::Encode(encode_scratch, png, false) || png.empty()) {
            Error("A screenshot could not be encoded");
        } else {
            report.native_frame_ids.push_back(present);
            if (report.screenshot_png.empty()) report.screenshot_png = std::move(png);
            else report.extra_screenshots_png.push_back(std::move(png));
        }
        ++streamed_native_count;
        encoded.store(streamed_native_count, std::memory_order_relaxed);
    }

    void Finish() {
        pthread_mutex_lock(&mutex);
        finishing = true;
        pthread_cond_signal(&cv);
        pthread_cond_broadcast(&space);
        pthread_mutex_unlock(&mutex);
    }

    void Drain() {
        if (fd >= 0) {
            report.spool = BeginReplaySpool(fd, path);
            if (!report.spool) WriteError("Could not reserve the replay file");
        }
        const auto initial_budget = explicit_replay && report.spool ? ReplayMemoryBudget() : 0;
        size_t budget = initial_budget;
        uint64_t next_check = 0;
        if (explicit_replay)
            platform::Log("capture: replay memory budget %zu MiB", initial_budget >> 20);
        for (;;) {
            pthread_mutex_lock(&mutex);
            while (consumed == accepted && raw_frames.empty() && !finishing) pthread_cond_wait(&cv, &mutex);
            if (canceled.load(std::memory_order_acquire) || (consumed == accepted && raw_frames.empty())) {
                pthread_mutex_unlock(&mutex);
                break;
            }
            if (!raw_frames.empty()) {
                RawFrame rf = std::move(raw_frames.front());
                raw_frames.pop_front();
                pthread_cond_signal(&space);
                pthread_mutex_unlock(&mutex);
                EncodeSingleFrame(rf.present, rf.data.get(), rf.width, rf.height, rf.bgra);
                continue;
            }
            const size_t offset = consumed % kQueueLimit;
            const size_t size = std::min({size_t(1u << 20), kQueueLimit - offset, accepted - consumed});
            const auto* data = ring.get() + offset;
            pthread_mutex_unlock(&mutex);
            if (!write_error.load()) {
                const auto begin = platform::NowNs();
                if (initial_budget && begin >= next_check) {
                    const auto held = BufferedReplayBytes(*report.spool);
                    // Do not chase the packer as it frees more pages. Recheck
                    // actual headroom and leave the game its working reserve.
                    budget = std::min(initial_budget, held + ReplayMemoryBudget());
                    next_check = begin + 20'000'000;
                }
                const bool ok = report.spool && StoreReplayBlock(*report.spool, fd, data, size, budget);
                const auto stored = platform::NowNs();
                const auto elapsed = stored - begin;
                write_ns += elapsed;
                if (!ok) {
                    WriteError(errno == ENOSPC ? "Console storage is full" : "Could not store replay data");
                } else if (!AppendReplaySpool(*report.spool, data, size)) {
                    WriteError("Could not checksum replay data");
                } else {
                    checksum_ns += platform::NowNs() - stored;
                    buffered.store(BufferedReplayBytes(*report.spool), std::memory_order_relaxed);
                    written.fetch_add(size, std::memory_order_relaxed);
                }
            }
            // Release this span only after both the write and hash finish.
            pthread_mutex_lock(&mutex);
            consumed += size;
            pthread_cond_signal(&space);
            pthread_mutex_unlock(&mutex);
        }
        if (fd >= 0) {
            if (written.load() && !write_error.load() && !canceled.load() && !FinishReplaySpool(*report.spool, fd))
                WriteError("Could not finalize the replay file");
            DiscardUnclaimed();
            if (::close(fd) != 0) WriteError("Could not close the replay file");
            fd = -1;
        }
    }

    // The caller pins the mapped image against retirement until this copy ends.
    void CopyLocked(const std::shared_ptr<Debug::NativeBurst>& burst) {
        if (!burst) return;
        if (!burst->pixels || !burst->width || !burst->height || burst->width > 1920 ||
            burst->height > 1080 || !burst->count || burst->count > expected) return;
        const size_t n = size_t(burst->width * burst->height * 4u * burst->count);
        if (burst->owned) {
            pixels = std::move(burst->owned);
            burst->pixels = nullptr;
        } else {
            pixels.reset(new (std::nothrow) uint8_t[n]);
            if (!pixels) {
                Error("Not enough memory for native frames");
                return;
            }
            std::memcpy(pixels.get(), burst->pixels, n);
        }
        width = uint32_t(burst->width);
        height = uint32_t(burst->height);
        native_count = unsigned(burst->count);
        std::copy_n(burst->ids, native_count, native_ids.begin());
        bgra = burst->bgra != 0;
    }

    void Encode() {
        if (report.paused_only) {
            if (!paused.rgba.empty() && ui::sol::Store::Encode(paused, report.screenshot_png, false) &&
                !report.screenshot_png.empty()) {
                report.paused_fallback = true;
            } else {
                report.screenshot_png.clear();
                Error("Paused image unavailable");
            }
            return;
        }
        if (report.category != BugCategory::AudioInputSoftlock) {
            // Account for producer bursts separately from the encoded upload.
            // Drain has finished. No further enqueue can change these totals.
            const auto* failure = write_error.load();
            const bool complete = replay_complete && !failure && written.load() && replay_count == expected;
            auto& info = report.diagnostics_json;
            if (info.size() > 2 && info.back() == '}') {
                info.pop_back();
                Number(info, "replay_stream_bytes", streamed);
                Number(info, "replay_before_last_bytes", before_last);
                Number(info, "replay_peak_queued_bytes", peak_queued);
                Number(info, "replay_buffered_bytes", buffered.load());
                Number(info, "replay_queue_wait_us", queue_wait_ns / 1000);
                Number(info, "replay_longest_wait_us", longest_wait_ns / 1000);
                Number(info, "replay_write_us", write_ns / 1000);
                Number(info, "replay_checksum_us", checksum_ns / 1000);
                // Older replay workers keep only the log tail. Preserve the
                // archive's own frame order separately from the screenshot IDs.
                if (complete) {
                    info += ",\"replay_source_ids\":[";
                    for (unsigned i = 0; i < replay_count; ++i) {
                        if (i) info += ',';
                        info += '"' + std::to_string(replay_ids[i]) + '"';
                    }
                    info += ']';
                }
                info.push_back('}');
            }
            if (complete) {
                report.payload_type = expected > 1 ? "mseq" : "mframe";
                report.payload_path = path;
            } else {
                if (failure) report.capture_error = failure;
                else Error("Renderer stopped recording the replay");
            }
            platform::Log("capture: replay %u/%u complete=%d bytes=%llu peak=%zu longest_wait_us=%llu error=%s",
                          replay_count, expected, complete, (unsigned long long)written.load(), peak_queued,
                          (unsigned long long)(longest_wait_ns / 1000), report.capture_error.c_str());
            platform::Log("capture: writer wait=%.1f ms write=%.1f ms checksum=%.1f ms buffered=%zu",
                          queue_wait_ns / 1e6, write_ns / 1e6, checksum_ns / 1e6, buffered.load());
        }
        if (const auto* ferr = frame_error.load(std::memory_order_acquire)) Error(ferr);
        if (streamed_native_count > 0) {
            if (streamed_native_count > native_ids.size() || replay_count > replay_ids.size()) {
                Error("Too many capture frames");
                return;
            }
            for (unsigned i = 0; i < streamed_native_count; ++i) {
                if ((i < replay_count && native_ids[i] != replay_ids[i]) ||
                    (i && native_ids[i] != native_ids[i - 1] + 1)) {
                    Error("Frame IDs do not match");
                    break;
                }
            }
            encode_scratch.rgba.clear();
            encode_scratch.rgba.shrink_to_fit();
        } else {
            ui::UiBitmap image{width, height, {}};
            const size_t frame_bytes = size_t(width) * height * 4u;
            image.rgba.resize(frame_bytes);
            if (native_count > native_ids.size() || replay_count > replay_ids.size()) {
                Error("Too many capture frames");
                return;
            }
            uint32_t pw = width, ph = height;
            PreviewDimensions(width, height, pw, ph);
            for (unsigned i = 0; i < native_count && i < native_ids.size(); ++i) {
                if (canceled.load(std::memory_order_acquire)) return;
                const uint8_t* src = pixels.get() + i * frame_bytes;
                for (size_t p = 0; p < frame_bytes; p += 4u) {
                    image.rgba[p] = src[p + (bgra ? 2 : 0)];
                    image.rgba[p + 1] = src[p + 1];
                    image.rgba[p + 2] = src[p + (bgra ? 0 : 2)];
                    image.rgba[p + 3] = 255;
                }
                if (preview) loop.push_back((pw == width && ph == height) ? image : ui::sol::Store::Resize(image, pw, ph));
                if ((i < replay_count && native_ids[i] != replay_ids[i]) ||
                    (i && native_ids[i] != native_ids[i - 1] + 1)) Error("Frame IDs do not match");
                std::vector<uint8_t> png;
                if (!ui::sol::Store::Encode(image, png, false) || png.empty()) {
                    Error("A screenshot could not be encoded");
                    continue;
                }
                report.native_frame_ids.push_back(native_ids[i]);
                if (report.screenshot_png.empty()) report.screenshot_png = std::move(png);
                else report.extra_screenshots_png.push_back(std::move(png));
                encoded.store(i + 1, std::memory_order_relaxed);
            }
            pixels.reset();
        }
        if (report.native_frame_ids.size() != expected) Error("Native capture incomplete");
        if (!paused.rgba.empty()) {
            std::vector<uint8_t> png;
            if (ui::sol::Store::Encode(paused, png, false) && !png.empty()) {
                if (report.screenshot_png.empty()) {
                    report.screenshot_png = std::move(png);
                    report.paused_fallback = true;
                } else report.paused_png = std::move(png);
            }
        }
        if (!report.paused_fallback && report.paused_png.empty()) Error("Paused image unavailable");
    }

    static void* Run(void* ptr) {
        auto& j = *static_cast<Job*>(ptr);
#ifndef MARIACHII_HOST_BUILD
        // An explicit step synchronously depends on this writer. Background
        // packing must not starve it. Keep display, renderer and audio first.
        constexpr auto lanes = sched::kSoloCpuMask | sched::kWorkerCpuMasks[1] |
                               sched::kWorkerCpuMasks[2] | sched::kWorkerCpuMasks[3];
        (void)scePthreadSetaffinity(pthread_self(), j.explicit_replay ? lanes : sched::kBackgroundCpuMask);
        (void)scePthreadSetprio(pthread_self(), j.explicit_replay ? sched::kPrioDebugServer : 720);
#endif
        j.Drain();
        if (j.recover_prefix && j.prefix && !j.canceled.load(std::memory_order_acquire)) {
            // Allow an in-flight CPU copy to finish on the writer only.
            // A stalled renderer must not hold shutdown or cancellation.
            std::unique_lock<std::mutex> pin(j.prefix->lock, std::try_to_lock);
            for (unsigned i = 0; !pin && i < 8 && !j.canceled.load(std::memory_order_acquire); ++i) {
                ::usleep(1000);
                if (pin.try_lock()) break;
            }
            if (pin) {
                j.CopyLocked(j.prefix);
            } else if (j.streamed_native_count > 0) {
                // Prefix lock stayed busy on exit; never publish an unverified prefix.
                j.streamed_native_count = 0;
                j.report.screenshot_png.clear();
                j.report.extra_screenshots_png.clear();
                j.report.native_frame_ids.clear();
                j.loop.clear();
            }
        }
        if (!j.canceled.load(std::memory_order_acquire)) j.Encode();
        if (j.report.spool && (j.report.payload_path.empty() || j.canceled.load(std::memory_order_acquire))) {
            j.report.spool.reset(); // Outbox cleanup can involve fsync. Keep it on the writer.
        }
        j.done.store(true, std::memory_order_release);
        return nullptr;
    }
};


BugCaptureCoordinator::BugCaptureCoordinator() = default;
BugCaptureCoordinator::~BugCaptureCoordinator() { Cancel(owner_); }

const std::string& BugCaptureCoordinator::PayloadPath() const {
    static const std::string empty;
    return job_ ? job_->path : empty;
}
size_t BugCaptureCoordinator::BytesWritten() const {
    return job_ ? job_->written.load(std::memory_order_relaxed) : 0;
}

size_t BugCaptureCoordinator::BufferedBytes() const {
    return job_ ? job_->buffered.load(std::memory_order_relaxed) : 0;
}

unsigned BugCaptureCoordinator::PicturesEncoded() const {
    return job_ ? job_->encoded.load(std::memory_order_relaxed) : 0;
}

bool BugCaptureCoordinator::TryRedraw(void (*draw)(void*), void* user) {
    if (!draw || !IsActive() || draining_ || !job_->explicit_replay) return false;
    auto& j = *job_;
    if (pthread_mutex_trylock(&j.display)) return false;
    const bool granted = j.grant;
    if (granted) {
        draw(user);
        j.grant = false;
        pthread_cond_signal(&j.displayed);
    } else {
        j.refresh.store(true, std::memory_order_release);
    }
    pthread_mutex_unlock(&j.display);
    return granted;
}

bool BugCaptureCoordinator::OnChunk(void* writer, uint32_t request, unsigned frame, const uint8_t* p, size_t n) {
    auto* job = static_cast<Job*>(writer);
    if (!request || request != job->request_id || !job->Enqueue(p, n, frame)) return false;
    if (job->explicit_replay) job->OfferRedraw();
    return true;
}

bool BugCaptureCoordinator::OnPairedFrame(void* writer, uint32_t request, uint64_t present,
                                          const uint8_t* rgba, uint32_t width, uint32_t height, bool bgra) {
    auto* job = static_cast<Job*>(writer);
    if (!request || request != job->request_id) return false;
    const bool ok = job->EnqueueRawFrame(present, rgba, width, height, bgra);
    if (ok && job->explicit_replay) job->OfferRedraw();
    return ok;
}

bool BugCaptureCoordinator::Start(Action action, Debug* dbg, ui::UiBitmap clean,
                                  const std::string& title, uint64_t id, const std::string& dir,
                                  uint64_t now, ReportIncident incident, std::string symptom,
                                  std::string note, Mode mode, unsigned requested_frames) {
    start_error_ = nullptr;
    auto fail = [&](const char* why) { start_error_ = why; return false; };
    if (job_) return fail("The previous capture is still closing");
    BugCategory category;
    switch (action) {
    case Action::ReportGraphics: category = BugCategory::Graphics; break;
    case Action::ReportPerf: category = BugCategory::Performance; break;
    case Action::ReportFlicker: category = BugCategory::Flicker; break;
    case Action::ReportAudioSoftlock: category = BugCategory::AudioInputSoftlock; break;
    default: return false;
    }
    auto work = std::make_shared<Job>();
    auto& r = work->report;
    r.category = category;
    r.program_id = id;
    r.title = title;
    r.sim_fat_slim = Simulated();
    r.ps5_model = DetectPs5Model();
    r.symptom = std::move(symptom);
    r.notes = std::move(note);
    r.paused_only = mode == Mode::Paused;
    if (mode == Mode::Replay && (!dbg || category == BugCategory::AudioInputSoftlock))
        return fail("Replay recording is unavailable");
    if (incident.diagnostics.empty()) incident = ReportIncident::Snapshot(dbg, now);
    // Local replay drafts must still pass strict media validation before
    // QuickSession adds any diagnostics warning to their receipt.
    work->warn_missing_counters = mode != Mode::Replay && incident.incomplete;
    r.diagnostics_json = std::move(incident.diagnostics);
    if (incident.paused_present_id && !clean.rgba.empty() &&
        r.diagnostics_json.size() > 2 && r.diagnostics_json.back() == '}') {
        r.diagnostics_json.pop_back();
        r.diagnostics_json += ",\"paused_present_id\":\"" + std::to_string(*incident.paused_present_id) + "\"}";
    }
    loop_.clear();
    if (category == BugCategory::Flicker) {
        const unsigned count = (requested_frames >= ui::sol::Menu::kMinFlickerFrames &&
                                requested_frames <= ui::sol::Menu::kMaxFlickerFrames)
                                   ? requested_frames
                                   : ui::sol::Menu::kFlickerFrames;
        work->expected = count;
        r.requested_frames = count;
    } else {
        work->expected = 1u;
        r.requested_frames = r.paused_only ? 0u : 1u;
    }
    work->preview = mode == Mode::Replay && category == BugCategory::Flicker;
    work->explicit_replay = mode == Mode::Replay;
    work->paused = std::move(clean);
    if (dbg && !r.paused_only && category != BugCategory::AudioInputSoftlock) {
        std::string file = (dir.empty() ? "/data/mariachii" : dir) +
                           std::string("/bug_cap_") + std::to_string(now) +
                           (work->expected > 1 ? ".mseq" : ".mframe");
        work->ring.reset(new (std::nothrow) uint8_t[kQueueLimit]);
        if (!work->ring) {
            if (work->explicit_replay) return fail("Not enough memory for the replay buffer");
            work->Error("Not enough memory for replay");
        } else {
            work->fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (work->fd >= 0) work->path = std::move(file);
            else if (work->explicit_replay)
                return fail(errno == ENOSPC ? "Console storage is full" : "Could not create the replay file");
            else work->Error("No storage for replay");
        }
    }
    if (pthread_create(&work->thread, nullptr, &Job::Run, work.get()) != 0)
        return fail("Could not start the replay writer");
    work->started = true;
    start_ = progressed_at_ = now;
    progress_bytes_ = 0;
    first_done_ = 0;
    draining_ = false;
    job_ = std::move(work);
    if (mode == Mode::Paused) {
        // The menu already owns an immutable pre-overlay picture. Never arm
        // a live readback or wait for another present to send that picture.
        job_->Finish();
        draining_ = true;
        return true;
    }
    if (!dbg) {
        job_->Error("No live renderer");
        job_->Finish();
        draining_ = true;
        return true;
    }

    if (pthread_mutex_trylock(&dbg->mtx) != 0) {
        if (job_->explicit_replay) start_error_ = "Renderer busy. Try Capture again.";
        job_->Error("Renderer busy at capture");
        job_->Finish();
        draining_ = true;
        return true;
    }
    dbg->CollectAbandonedPairLocked();
    if (dbg->native_request.load(std::memory_order_relaxed) || dbg->paired_native_request ||
        dbg->capture_chunk_cb || dbg->capture_fd >= 0 || dbg->req_mframe.load(std::memory_order_relaxed)) {
        pthread_mutex_unlock(&dbg->mtx);
        job_.reset();
        return fail("Another capture is in progress");
    }
    owner_ = dbg;
    native_id_ = (++dbg->screenshot_generation << Debug::kNativeCountBits) | job_->expected;
    dbg->native_done = false;
    dbg->native_result.reset();
    dbg->native_first_present.store(0, std::memory_order_relaxed);
    if (job_->fd >= 0) {
        job_->prefix = std::make_shared<Debug::NativeBurst>();
        dbg->native_result = job_->prefix;
        dbg->paired_native_request = native_id_;
        dbg->paired_exact_step = mode == Mode::Replay;
        dbg->mframe_done = dbg->mframe_ok = dbg->capture_started = false;
        dbg->mframe_chunks.clear();
        dbg->capture_width = dbg->capture_height = 0;
        dbg->capture_seq_frames = job_->expected;
        dbg->capture_seq_index = 0;
        dbg->capture_trigger_pass_delta = dbg->capture_prev_passes_valid = false;
        dbg->capture_prev_passes = dbg->capture_stage1_wait = dbg->capture_empty_wait = dbg->capture_flush_wait = 0;
        dbg->capture_require_draws = true;
        dbg->capture_chunk_cb = &OnChunk;
        dbg->paired_frame_cb = &OnPairedFrame;
        dbg->capture_writer = job_;
        if (++dbg->capture_sequence == 0) ++dbg->capture_sequence;
        mframe_id_ = dbg->capture_sequence;
        job_->request_id = mframe_id_;
        dbg->req_mframe.store(mframe_id_, std::memory_order_release);
    } else {
        dbg->native_request.store(native_id_, std::memory_order_release);
    }
    pthread_mutex_unlock(&dbg->mtx);
    return true;
}

void BugCaptureCoordinator::ReleaseHooksLocked(Debug& dbg) {
    dbg.RetirePairLocked(mframe_id_);
    if (dbg.native_request.load(std::memory_order_relaxed) == native_id_) {
        dbg.native_request.store(0, std::memory_order_release);
        dbg.native_result.reset();
    }
    owner_ = nullptr;
    native_id_ = mframe_id_ = 0;
}

void BugCaptureCoordinator::AbandonRequest() {
    // The debug owner may be blocked. Revoke just this generation. All
    // callback storage belongs to the debug state and never points at us.
    if (mframe_id_) {
        owner_->abandoned_pair.store(mframe_id_, std::memory_order_release);
        auto replay = mframe_id_;
        owner_->req_mframe.compare_exchange_strong(replay, 0, std::memory_order_acq_rel);
        mframe_id_ = 0;
    }
    auto expected = native_id_;
    owner_->native_request.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
    native_id_ = 0;
    owner_ = nullptr;
}

bool BugCaptureCoordinator::Take(uint64_t now, Debug* dbg, BugReportRequest& out, bool exiting) {
    auto& w = *job_;
    if (canceling_) {
        if (w.done.load(std::memory_order_acquire)) Cancel(nullptr);
        return false;
    }
    if (!draining_) {
        if (dbg != owner_) return false;
        std::shared_ptr<Debug::NativeBurst> burst;
        std::vector<std::vector<uint8_t>> chunks;
        const auto bytes = w.written.load(std::memory_order_relaxed);
        if (bytes != progress_bytes_) {
            progress_bytes_ = bytes;
            progressed_at_ = now;
        }
        // A large stepped recording can exceed the old per-frame wall time.
        // Extend only on observed writes and keep a hard upper bound.
        auto expired = [&](bool started) {
            if (started && w.explicit_replay)
                return now - progressed_at_ >= 60'000'000'000ull || now - start_ >= kReplaySessionNs;
            const auto budget = w.report.category == BugCategory::AudioInputSoftlock ?
                kSoftlockTimeoutNs : started ? w.expected * 60'000'000'000ull : kCaptureTimeoutNs;
            return now - start_ >= budget;
        };
        if (pthread_mutex_trylock(&dbg->mtx) != 0) {
            if (exiting || expired(mframe_id_ && bytes)) {
                w.recover_prefix = mframe_id_ != 0;
                AbandonRequest();
                w.Error(exiting ? "Game closed during capture" : "Capture timed out");
                w.Finish();
                draining_ = true;
            }
            return false;
        }
        const bool started = mframe_id_ && dbg->capture_started;
        const bool replay_done = !mframe_id_ || dbg->mframe_done;
        const bool replay_failed = mframe_id_ && dbg->mframe_done && !dbg->mframe_ok;
        if (replay_done && !first_done_) first_done_ = now;
        // A streamed recording can legitimately take longer than a stalled
        // guest takes to identify. Neither path has an unbounded wait.
        const bool timeout = exiting || expired(started) ||
            (mframe_id_ && first_done_ && now - first_done_ >= kNativeAfterMframeGraceNs);
        if ((!replay_done || !dbg->native_done) && !timeout && !replay_failed) {
            pthread_mutex_unlock(&dbg->mtx);
            return false;
        }
        if (dbg->native_request.load(std::memory_order_relaxed) == native_id_) {
            if ((timeout || replay_failed) && native_id_ && dbg->paired_native_request == native_id_)
                dbg->native_done = true;
            if (dbg->native_done) burst = dbg->native_result;
        }
        std::unique_lock<std::mutex> pin;
        if (burst) {
            pin = std::unique_lock<std::mutex>(burst->lock, std::try_to_lock);
            if (!pin && !timeout) {
                pthread_mutex_unlock(&dbg->mtx);
                return false;
            }
            if (!pin) {
                w.recover_prefix = mframe_id_ && burst == w.prefix;
                burst.reset();
            }
        }
        if (mframe_id_ && dbg->capture_sequence == mframe_id_ && dbg->capture_writer.lock() == job_) {
            w.replay_complete = dbg->mframe_done && dbg->mframe_ok;
            w.replay_count = std::min(dbg->capture_seq_index, w.expected);
            std::copy_n(dbg->paired_present_ids, w.replay_count, w.replay_ids.begin());
            chunks = std::move(dbg->mframe_chunks);
        }
        const uint64_t last_observed = dbg->last_status.present_num;
        ReleaseHooksLocked(*dbg);
        pthread_mutex_unlock(&dbg->mtx);
        w.CopyLocked(burst);
        if (pin) pin.unlock();
        if (w.report.diagnostics_json.size() > 2 && w.report.diagnostics_json.back() == '}') {
            w.report.diagnostics_json.pop_back();
            Number(w.report.diagnostics_json, "observed_after_resume", last_observed);
            Number(w.report.diagnostics_json, "capture_window_ms", (now - start_) / 1000000);
            w.report.diagnostics_json.push_back('}');
        }
        if (timeout && (!burst || !replay_done) && !replay_failed)
            w.Error(exiting ? "Game closed during capture" : !w.explicit_replay ? "Capture timed out" :
                    !started ? "No game frame arrived" : replay_done ? "Screenshot timed out" :
                    "Replay recording timed out");
        if (!chunks.empty()) {
            pthread_mutex_lock(&w.mutex);
            const bool buffered = !w.accepted;
            pthread_mutex_unlock(&w.mutex);
            for (const auto& chunk : chunks) {
                if (!buffered || !w.Enqueue(chunk.data(), chunk.size())) break;
            }
        }
        w.Finish();
        draining_ = true;
    }
    if (!exiting && !w.done.load(std::memory_order_acquire)) return false;
    pthread_join(w.thread, nullptr);
    w.started = false;
    // A successful handoff transfers ownership of the file to TesterClient.
    if (w.preview && !exiting && w.report.capture_error.empty() && w.loop.size() == w.expected)
        loop_ = std::move(w.loop);
    else
        loop_.clear();
    if (w.warn_missing_counters) w.Error(kCounterWarning);
    out = std::move(w.report);
    job_.reset();
    draining_ = false;
    return true;
}

bool BugCaptureCoordinator::FinishOnExit(uint64_t now, Debug* dbg, BugReportRequest& out) {
    if (!IsActive()) return false;
    if (Take(now, dbg, out, true)) return true;
    // If the renderer held the debug mutex, Take abandoned our generation
    // and told the writer to seal whatever it already owned. Never reacquire
    // that mutex or await a network reply on this path.
    return draining_ && Take(now, nullptr, out, true);
}

void BugCaptureCoordinator::RequestCancel() {
    if (!IsActive()) return;
    if (auto* dbg = owner_) {
        if (pthread_mutex_trylock(&dbg->mtx) != 0) {
            AbandonRequest();
        } else {
            ReleaseHooksLocked(*dbg);
            pthread_mutex_unlock(&dbg->mtx);
        }
    }
    canceling_ = true;
    job_->RequestCancel();
}

void BugCaptureCoordinator::Cancel(Debug*) {
    RequestCancel();
    if (job_) job_->Stop();
    job_.reset();
    canceling_ = false;
    draining_ = false;
}
} // namespace mariachii
#endif
