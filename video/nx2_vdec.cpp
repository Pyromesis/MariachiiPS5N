// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/nx2_vdec.h"
#include "video/host1x_cdma.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <time.h>
#include <unistd.h>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_SOL_VIDEO_TEST)
#define MARIACHII_FFMPEG_VDEC 1
extern "C" {
#ifndef MARIACHII_HOST_BUILD
__attribute__((visibility("hidden"))) int isatty(int) { return 0; } // PS5 libc.prx omits isatty (FFmpeg av_log ANSI check)
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
#pragma GCC diagnostic pop
}
#endif

namespace mariachii::video {

namespace {

inline int64_t HostUs() {
    return static_cast<int64_t>(platform::NowNs() / 1000ull);
}

bool LooksLikeH264(const std::vector<uint8_t>& d) {
    if (d.size() >= 4u && d[0] == 0 && d[1] == 0 && d[2] == 1) {
        const uint8_t t = d[3] & 0x1Fu;
        if ((d[3] & 0x80u) == 0 && t >= 1u && t <= 23u) return true;
    }
    if (d.size() >= 5u && d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 1) {
        const uint8_t t = d[4] & 0x1Fu;
        if ((d[4] & 0x80u) == 0 && t >= 1u && t <= 23u) return true;
    }
    if (d.size() >= 7u && d[0] == 1 && (d[4] & 0xFCu) == 0xFCu && (d[5] & 0xE0u) == 0xE0u && (d[5] & 0x1Fu) > 0) {
        return true;
    }
    return false;
}

#ifdef MARIACHII_FFMPEG_VDEC
// Converts MP4/avcC config record or 4-byte length-prefixed NALUs to Annex-B if needed.
void MaybeConvertH264ToAnnexB(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    out.clear();
    if (in.empty()) return;
    // Already Annex-B?
    if ((in.size() >= 4u && in[0] == 0 && in[1] == 0 && in[2] == 1) ||
        (in.size() >= 5u && in[0] == 0 && in[1] == 0 && in[2] == 0 && in[3] == 1)) {
        out.assign(in.begin(), in.end());
        return;
    }
    // avcC configuration record?
    if (in.size() >= 7u && in[0] == 1 && (in[4] & 0xFCu) == 0xFCu && (in[5] & 0xE0u) == 0xE0u) {
        size_t pos = 6u;
        const uint32_t num_sps = in[5] & 0x1Fu;
        for (uint32_t i = 0; i < num_sps && pos + 2u <= in.size(); ++i) {
            const uint32_t len = (static_cast<uint32_t>(in[pos]) << 8) | in[pos + 1u];
            pos += 2u;
            if (pos + len > in.size()) break;
            const uint8_t sc[4] = {0, 0, 0, 1};
            out.insert(out.end(), sc, sc + 4);
            out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
            pos += len;
        }
        if (pos < in.size()) {
            const uint32_t num_pps = in[pos++];
            for (uint32_t i = 0; i < num_pps && pos + 2u <= in.size(); ++i) {
                const uint32_t len = (static_cast<uint32_t>(in[pos]) << 8) | in[pos + 1u];
                pos += 2u;
                if (pos + len > in.size()) break;
                const uint8_t sc[4] = {0, 0, 0, 1};
                out.insert(out.end(), sc, sc + 4);
                out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
                pos += len;
            }
        }
        if (!out.empty()) return;
    }
    // Try 4-byte BE length-prefixed NALUs
    size_t pos = 0;
    bool valid_avcc_stream = (in.size() >= 5u);
    while (pos + 4u <= in.size()) {
        const uint32_t len = (static_cast<uint32_t>(in[pos]) << 24) |
                             (static_cast<uint32_t>(in[pos + 1u]) << 16) |
                             (static_cast<uint32_t>(in[pos + 2u]) << 8) |
                             in[pos + 3u];
        if (len == 0u || pos + 4u + len > in.size()) {
            valid_avcc_stream = false;
            break;
        }
        pos += 4u + len;
    }
    if (valid_avcc_stream && pos == in.size()) {
        out.reserve(in.size());
        pos = 0;
        while (pos + 4u <= in.size()) {
            const uint32_t len = (static_cast<uint32_t>(in[pos]) << 24) |
                                 (static_cast<uint32_t>(in[pos + 1u]) << 16) |
                                 (static_cast<uint32_t>(in[pos + 2u]) << 8) |
                                 in[pos + 3u];
            pos += 4u;
            const uint8_t sc[4] = {0, 0, 0, 1};
            out.insert(out.end(), sc, sc + 4);
            out.insert(out.end(), in.begin() + pos, in.begin() + pos + len);
            pos += len;
        }
        return;
    }
    out.assign(in.begin(), in.end());
}

const AVCodec* FindDecoderForMime(const std::string& mime) {
    if (mime.find("av01") != std::string::npos || mime.find("av1") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("libdav1d")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_AV1);
    }
    if (mime.find("vp9") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("vp9")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_VP9);
    }
    if (mime.find("vp8") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("vp8")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_VP8);
    }
    if (mime.find("avc") != std::string::npos || mime.find("264") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("h264")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_H264);
    }
    if (mime.find("hevc") != std::string::npos || mime.find("265") != std::string::npos) {
        if (const AVCodec* c = avcodec_find_decoder_by_name("hevc")) return c;
        return avcodec_find_decoder(AV_CODEC_ID_HEVC);
    }
    return nullptr;
}
#endif

bool ValidImageQueue(const std::vector<uint32_t>& registered, const std::vector<VdecAvailableImage>& available,
                     bool active, uint32_t handed, uint32_t completed) {
    if (registered.size() > VdecCheckpoint::kMaxImages || available.size() > registered.size() ||
        completed > handed || (!active && handed != completed)) return false;
    std::set<uint32_t> ids(registered.begin(), registered.end());
    if (ids.size() != registered.size()) return false;
    uint32_t pending = 0;
    for (const auto& image : available) {
        if (!ids.erase(image.id) || image.syncpt >= VdecCheckpoint::kMaxSyncpoints ||
            (!image.release && (image.syncpt || image.value))) return false;
        // Stop and Flush retire the entire FIFO. Later handoffs append at
        // its tail and must each still account for one pending completion.
        if (!image.fence_done) ++pending;
        else if (pending) return false;
    }
    return pending == handed - completed;
}

} // namespace

VideoTimeline::VideoTimeline() {
    InitPrioInheritMutex(&mutex_);
}

VideoTimeline::~VideoTimeline() {
    pthread_cond_destroy(&changed_);
    pthread_mutex_destroy(&mutex_);
}

void VideoTimeline::Pause() {
    pthread_mutex_lock(&mutex_);
    if (!Paused()) {
        stopped_at_ = HostUs();
        paused_.store(true, std::memory_order_release);
    }
    pthread_mutex_unlock(&mutex_);
}

void VideoTimeline::Resume() {
    pthread_mutex_lock(&mutex_);
    if (Paused()) {
        elapsed_ += HostUs() - stopped_at_;
        paused_.store(false, std::memory_order_release);
        pthread_cond_broadcast(&changed_);
    }
    pthread_mutex_unlock(&mutex_);
}

int64_t VideoTimeline::Now() {
    pthread_mutex_lock(&mutex_);
    const int64_t now = (Paused() ? stopped_at_ : HostUs()) - elapsed_;
    pthread_mutex_unlock(&mutex_);
    return now;
}

void VideoTimeline::NotifyShutdown() {
    pthread_mutex_lock(&mutex_);
    pthread_cond_broadcast(&changed_);
    pthread_mutex_unlock(&mutex_);
}

void VideoTimeline::Wait(const std::atomic<bool>& quit) {
    pthread_mutex_lock(&mutex_);
    while (Paused() && !quit.load(std::memory_order_acquire))
        pthread_cond_wait(&changed_, &mutex_);
    pthread_mutex_unlock(&mutex_);
}

bool VideoTimeline::Reserve(size_t bytes) {
    auto used = bytes_.load(std::memory_order_relaxed);
    do {
        if (bytes > VdecCheckpoint::kMaxHistoryBytes - used) return false;
    } while (!bytes_.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
    return true;
}

void VideoTimeline::Release(size_t bytes) {
    bytes_.fetch_sub(bytes, std::memory_order_relaxed);
}

Nx2VideoEngine::Nx2VideoEngine() {
    InitPrioInheritMutex(&mtx_);
}

Nx2VideoEngine::~Nx2VideoEngine() {
    Shutdown();
    pthread_cond_destroy(&cv_);
    pthread_mutex_destroy(&mtx_);
}

int64_t Nx2VideoEngine::NowUs() const {
    return timeline_ ? timeline_->Now() : HostUs();
}

bool Nx2VideoEngine::TryQuiescent() const {
    if (pthread_mutex_trylock(&mtx_)) return false;
    const bool idle = !worker_busy_ && !publishing_ && !rebuilding_;
    pthread_mutex_unlock(&mtx_);
    return idle;
}

void Nx2VideoEngine::ResetHistory(bool safe) {
    if (history_bytes_) timeline_->Release(history_bytes_);
    history_bytes_ = 0;
    history_.clear();
    history_valid_ = safe;
}

void Nx2VideoEngine::KeepPacket(InputPacket&& pkt, size_t pictures) {
    if (!timeline_ || !history_valid_) return;
    const auto bytes = pkt.data.size();
    if (!bytes || pkt.eos || pictures > 64 || history_.size() >= VdecCheckpoint::kMaxPackets ||
        !timeline_->Reserve(bytes)) {
        ResetHistory(false);
        return;
    }
    history_bytes_ += bytes;
    pkt.pictures = uint32_t(pictures);
    history_.push_back(std::move(pkt));
}

bool VdecCheckpoint::ValidHistory(size_t& remaining) const {
    if (!ValidImageQueue(registered, available, active, handed, completed)) return false;
    if (!active) return prefix.empty() && !acquired && !clock && !has_decoded_pts &&
                        pending.empty() && ready.empty() && !held;
    if (!configured || mime.empty() || prefix.empty() || prefix.size() > kMaxPackets ||
        prefix.size() > submitted || !has_decoded_pts || last_decoded_pts != last_pts ||
        (acquired && (!clock || std::find(registered.begin(), registered.end(), acquired_image) == registered.end())) ||
        clock_age > 86400000000ull || acquired_age > 86400000000ull ||
        clock_pts >= 0x1000000000000ull || acquired_pts >= 0x1000000000000ull ||
        acquired_interval > 1000000ull) return false;
    uint64_t frames = 0;
    for (const auto& packet : prefix) {
        if (packet.eos || packet.data.empty() || packet.data.size() > remaining || packet.pictures > 64)
            return false;
        remaining -= packet.data.size();
        frames += packet.pictures;
    }
    if (!frames || frames > decoded || ready.size() > frames ||
        ready.size() > Nx2VideoEngine::kMaxDecodedAhead || (held && pending.empty()) ||
        pending.size() > Nx2VideoEngine::kMaxQueuedInputs + size_t(held)) return false;
    for (const auto& item : ready)
        if (!item.width || !item.height || item.width > 4096 || item.height > 4096 ||
            item.interval_us > 1000000) return false;
    for (const auto& packet : pending) {
        if (packet.data.empty() || packet.eos || packet.pictures || packet.data.size() > remaining)
            return false;
        remaining -= packet.data.size();
    }
    return true;
}

void Nx2VideoEngine::Init(ResolveImageFn resolve_fn, WriteGuestFn write_fn,
                          OnProgressFn progress_fn, void* user) {
    resolve_fn_ = resolve_fn;
    write_fn_ = write_fn;
    progress_fn_ = progress_fn;
    user_ = user;
}

void Nx2VideoEngine::FreePic(DecodedPic& p) {
#ifdef MARIACHII_FFMPEG_VDEC
    if (p.av_frame != nullptr) {
        AVFrame* f = static_cast<AVFrame*>(p.av_frame);
        av_frame_free(&f);
        p.av_frame = nullptr;
    }
#else
    p.av_frame = nullptr;
#endif
}

void Nx2VideoEngine::Shutdown() {
    pthread_mutex_lock(&mtx_);
    quit_ = true;
    if (timeline_ && worker_started_) timeline_->NotifyShutdown();
    running_ = false;
    inputs_.clear();
    held_input_.reset();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (worker_started_) {
        pthread_join(worker_, nullptr);
        worker_started_ = false;
    }
    pthread_mutex_lock(&mtx_);
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    free_imgs_.clear();
    outputs_.clear();
    pending_tex_invals_.clear();
    ResetHistory(true);
    quit_ = false;
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::ResetSession(uint32_t base_syncpt_val) {
    pthread_mutex_lock(&mtx_);
    ResetHistory(history_valid_ && history_.empty());
    ++flush_gen_;
    running_ = false;
    flush_req_ = true;
    inputs_.clear();
    held_input_.reset();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    registered_imgs_.clear();
    release_fences_.clear();
    free_imgs_.clear();
    outputs_.clear();
    config_data_.clear();
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    syncpt_waiter_pending_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    last_decoded_pts_us_ = 0;
    has_acquired_img_ = false;
    acquired_img_ = 0;
    last_acquire_interval_us_ = 0;
    last_pts_us_ = 0;
    frames_out_ = 0;
    frames_dropped_ = 0;
    pthread_cond_broadcast(&cv_);
    while (worker_started_ && worker_busy_) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    inputs_.clear();
    held_input_.reset();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    free_imgs_.clear();
    outputs_.clear();
    handed_.store(base_syncpt_val, std::memory_order_release);
    syncpt_cur_.store(base_syncpt_val, std::memory_order_release);
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::Configure(const char* codec_mime, uint32_t width, uint32_t height,
                               uint32_t base_syncpt_val, const uint8_t* config_data, size_t config_size) {
    pthread_mutex_lock(&mtx_);
    ResetHistory(!worker_started_);
    if (width > 0 && width <= 4096u) width_ = width;
    if (height > 0 && height <= 4096u) height_ = height;
    if (codec_mime != nullptr && codec_mime[0] != '\0') {
        codec_mime_ = codec_mime;
    } else if (!running_ && registered_imgs_.empty()) {
        codec_mime_.clear();
    }
    if (config_data != nullptr && config_size > 0u) {
        config_data_.assign(config_data, config_data + config_size);
        config_sent_ = false;
    } else if (!running_ && registered_imgs_.empty()) {
        config_data_.clear();
        config_sent_ = false;
    }
    const bool live_reconfig = running_ || !registered_imgs_.empty();
    if (!live_reconfig) {
        inputs_.clear();
        held_input_.reset();
        for (auto& p : decoded_) FreePic(p);
        decoded_.clear();
        registered_imgs_.clear();
        release_fences_.clear();
        free_imgs_.clear();
        outputs_.clear();
        handed_.store(base_syncpt_val, std::memory_order_release);
        syncpt_cur_.store(base_syncpt_val, std::memory_order_release);
        frames_out_ = 0;
        frames_dropped_ = 0;
    }
    flush_req_ = true;
    stream_ended_ = false;
    end_queued_ = false;
    syncpt_waiter_pending_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    last_decoded_pts_us_ = 0;
    has_acquired_img_ = false;
    acquired_img_ = 0;
    last_acquire_interval_us_ = 0;
    last_pts_us_ = 0;

    if (!worker_started_) {
        quit_ = false;
        if (pthread_create(&worker_, nullptr, WorkerEntry, this) == 0) {
            worker_started_ = true;
        }
    }
    pthread_cond_signal(&cv_);
    pthread_mutex_unlock(&mtx_);
    platform::Log("nx2:vdec: Configure codec=\"%s\" %ux%u (syncpt base=%u live=%d)",
                  codec_mime_.c_str(), width_, height_, base_syncpt_val, live_reconfig ? 1 : 0);
}

void Nx2VideoEngine::Start() {
    pthread_mutex_lock(&mtx_);
    running_ = true;
    pthread_cond_signal(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (progress_fn_) progress_fn_(syncpt_cur_.load(std::memory_order_acquire), true, user_);
}

void Nx2VideoEngine::CompleteHandedLocked() {
    const uint32_t target = handed_.load(std::memory_order_acquire);
    const uint32_t cur = syncpt_cur_.load(std::memory_order_acquire);
    if (cur < target) {
        syncpt_cur_.store(target, std::memory_order_release);
    }
    for (auto& fi : free_imgs_) {
        fi.fence_done = true;
    }
}

void Nx2VideoEngine::Flush() {
    // Flush (cmd 8): drop queued input and not-yet-output decoded frames synchronously without
    // clearing outputs_ or completing handed fences (images already written/handed out keep their
    // place so completed syncpt values stay in step with the client's GetOutputInfo ring).
    pthread_mutex_lock(&mtx_);
    ++flush_gen_;
    inputs_.clear();
    ResetHistory(history_valid_ && history_.empty());
    held_input_.reset();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    flush_req_ = true;
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    syncpt_waiter_pending_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    pthread_cond_broadcast(&cv_);
    while (worker_started_ && worker_busy_) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    const uint32_t sp = syncpt_cur_.load(std::memory_order_acquire);
    const bool sig_ready = running_;
    pthread_mutex_unlock(&mtx_);
    if (progress_fn_) progress_fn_(sp, sig_ready, user_);
}

void Nx2VideoEngine::Stop() {
    pthread_mutex_lock(&mtx_);
    ResetHistory(history_valid_ && history_.empty());
    ++flush_gen_;
    running_ = false;
    inputs_.clear();
    held_input_.reset();
    for (auto& p : decoded_) FreePic(p);
    decoded_.clear();
    // Preserve unread outputs_ (especially final/EOS VdecOutputInfo) so GetOutputInfo
    // can drain the last produced frame after Stop without deadlocking the movie player.
    flush_req_ = true;
    config_sent_ = false;
    stream_ended_ = false;
    end_queued_ = false;
    syncpt_waiter_pending_ = false;
    eos_reached_us_ = 0;
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    pthread_cond_broadcast(&cv_);
    while (worker_started_ && worker_busy_) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    inputs_.clear();
    held_input_.reset();
    CompleteHandedLocked();
    const uint32_t sp = syncpt_cur_.load(std::memory_order_acquire);
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (progress_fn_) progress_fn_(sp, false, user_);
}

void Nx2VideoEngine::Finalize() {
    pthread_mutex_lock(&mtx_);
    // The next Start must not replay packets across the decoder flush.
    ResetHistory(history_valid_ && history_.empty());
    ++flush_gen_;
    running_ = false;
    flush_req_ = true;
    pthread_cond_broadcast(&cv_);
    while (worker_started_ && worker_busy_) {
        pthread_cond_wait(&cv_, &mtx_);
    }
    inputs_.clear();
    held_input_.reset();
    outputs_.clear();
    CompleteHandedLocked();
    const uint32_t sp = syncpt_cur_.load(std::memory_order_acquire);
    has_clock_ = false;
    has_last_decoded_pts_ = false;
    has_acquired_img_ = false;
    last_acquire_interval_us_ = 0;
    config_sent_ = false;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (progress_fn_) progress_fn_(sp, false, user_);
}

uint32_t Nx2VideoEngine::RegisterOrReleaseBuffer(uint32_t image_id, bool is_release, uint64_t present_count,
                                                 bool has_release_fence, uint32_t rel_syncpt, uint32_t rel_val) {
    pthread_mutex_lock(&mtx_);
    if (!is_release) {
        if (std::find(registered_imgs_.begin(), registered_imgs_.end(), image_id) == registered_imgs_.end()) {
            registered_imgs_.push_back(image_id);
        }
    } else if (has_release_fence) {
        release_fences_[image_id] = {rel_syncpt, rel_val};
    }
    if (!is_release) {
    } else if (has_acquired_img_ && has_clock_) {
        const bool is_reg =
            std::find(registered_imgs_.begin(), registered_imgs_.end(), acquired_img_) != registered_imgs_.end();
        const bool in_free =
            std::find_if(free_imgs_.begin(), free_imgs_.end(),
                         [&](const FreeImg& fi) { return fi.id == acquired_img_; }) != free_imgs_.end();
        bool in_outputs = false;
        for (const auto& o : outputs_) {
            if (o.image == acquired_img_) { in_outputs = true; break; }
        }
        if (is_reg && !in_free && !in_outputs) {
            const bool own_image = (acquired_img_ == image_id);
            const uint64_t held = (present_count >= last_acquire_presents_)
                                      ? (present_count - last_acquire_presents_) : 0u;
            const int64_t now_us = NowUs();
            const int64_t elapsed = now_us - last_acquire_host_us_;
            const bool should_follow =
                own_image
                    ? (held > kPacedPresents && last_acquire_interval_us_ > 0u &&
                       elapsed > 0 && elapsed * 2 >= static_cast<int64_t>(last_acquire_interval_us_) * 3)
                    : (held >= kPacedPresents);
            if (should_follow) {
                clock_host0_us_ = now_us;
                clock_pts0_us_ = last_acquire_pts_us_;
            }
        }
    }
    const uint32_t val = handed_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const bool complete_now = is_release && !running_;
    free_imgs_.push_back({image_id, complete_now});
    uint32_t completed_sp = 0u;
    if (complete_now) {
        CompleteHandedLocked();
        completed_sp = syncpt_cur_.load(std::memory_order_acquire);
    } else if (stream_ended_ && inputs_.empty() && decoded_.empty() && !free_imgs_.empty() &&
               syncpt_waiter_pending_) {
        eos_reached_us_ = NowUs();
    }
    pthread_cond_signal(&cv_);
    pthread_mutex_unlock(&mtx_);
    if (complete_now && progress_fn_) {
        progress_fn_(completed_sp, false, user_);
    }
    return val;
}

void Nx2VideoEngine::NotifySyncptWaiter() {
    pthread_mutex_lock(&mtx_);
    syncpt_waiter_pending_ = true;
    if (stream_ended_ && inputs_.empty() && decoded_.empty() && !free_imgs_.empty()) {
        if (eos_reached_us_ == 0) eos_reached_us_ = NowUs();
        pthread_cond_signal(&cv_);
    }
    pthread_mutex_unlock(&mtx_);
}

bool Nx2VideoEngine::CaptureQuiescent(VdecCheckpoint* out, size_t* history_budget) const {
    pthread_mutex_lock(&mtx_);
    size_t remaining = history_budget ? *history_budget : VdecCheckpoint::kMaxHistoryBytes;
    bool active = running_ && timeline_ && timeline_->Paused() && history_valid_ &&
                  !history_.empty() && history_bytes_ <= remaining &&
                  has_last_decoded_pts_ && !flush_req_ && !flushing_ &&
                  inputs_.size() <= kMaxQueuedInputs && decoded_.size() <= kMaxDecodedAhead;
    if (active) {
        remaining -= history_bytes_;
        auto fits = [&](const auto& packet) {
            if (packet.eos || packet.data.empty() || packet.data.size() > remaining) return false;
            remaining -= packet.data.size();
            return true;
        };
        active = std::all_of(inputs_.begin(), inputs_.end(), fits) && (!held_input_ || fits(*held_input_)) &&
                 std::all_of(decoded_.begin(), decoded_.end(), [](const auto& p) { return !p.end && p.av_frame; });
    }
    const bool stopped = !running_ && !has_acquired_img_ && inputs_.empty() && !held_input_ && decoded_.empty();
    bool ready = (active || stopped) &&
        !rebuilding_ && !publishing_ && (!worker_busy_ || flushing_) &&
        pending_tex_invals_.empty() && !syncpt_waiter_pending_ && !stream_ended_ && !end_queued_ &&
        codec_mime_.size() <= 63 && config_data_.size() <= VdecCheckpoint::kMaxConfig &&
        registered_imgs_.size() <= VdecCheckpoint::kMaxImages &&
        free_imgs_.size() <= VdecCheckpoint::kMaxImages &&
        outputs_.size() <= VdecCheckpoint::kMaxImages && release_fences_.size() <= free_imgs_.size();
    std::vector<VdecAvailableImage> available;
    if (ready) {
        size_t releases = 0;
        available.reserve(free_imgs_.size());
        for (const auto& slot : free_imgs_) {
            VdecAvailableImage image{slot.id, slot.fence_done};
            if (auto it = release_fences_.find(slot.id); it != release_fences_.end()) {
                image.release = true;
                image.syncpt = it->second.first;
                image.value = it->second.second;
                ++releases;
            }
            available.push_back(image);
        }
        ready = releases == release_fences_.size() &&
                ValidImageQueue(registered_imgs_, available, active, HandedSyncpt(), CompletedSyncpt());
    }
    if (ready && out) {
        *out = {};
        out->configured = worker_started_;
        out->mime = codec_mime_;
        out->config = config_data_;
        out->width = width_;
        out->height = height_;
        out->completed = CompletedSyncpt();
        out->handed = HandedSyncpt();
        out->submitted = submitted_count_.load(std::memory_order_relaxed);
        out->decoded = DecodedFrames();
        out->last_pts = last_pts_us_;
        out->registered = registered_imgs_;
        out->available = std::move(available);
        out->outputs.assign(outputs_.begin(), outputs_.end());
        if (active) {
            const auto now = NowUs();
            out->active = true;
            out->prefix = history_;
            out->pending.assign(inputs_.begin(), inputs_.end());
            out->held = bool(held_input_);
            if (held_input_) out->pending.push_back(*held_input_);
            for (const auto& p : decoded_) out->ready.push_back({p.width, p.height, p.pts_us, p.frame_interval_us});
            out->has_decoded_pts = has_last_decoded_pts_;
            out->last_decoded_pts = last_decoded_pts_us_;
            if ((out->clock = has_clock_)) {
                out->clock_age = uint64_t(now - clock_host0_us_);
                out->clock_pts = clock_pts0_us_;
            }
            if ((out->acquired = has_acquired_img_)) {
                out->acquired_image = acquired_img_;
                out->acquired_age = uint64_t(now - last_acquire_host_us_);
                out->acquired_pts = last_acquire_pts_us_;
                out->acquired_presents = last_acquire_presents_;
                out->acquired_interval = last_acquire_interval_us_;
            }
            size_t budget = VdecCheckpoint::kMaxHistoryBytes;
            ready = out->ValidHistory(budget);
        }
    }
    if (ready && history_budget) *history_budget = remaining;
    pthread_mutex_unlock(&mtx_);
    return ready;
}

bool Nx2VideoEngine::RestoreQuiescent(const VdecCheckpoint& in, CancelFn canceled, const void* user) {
    size_t budget = VdecCheckpoint::kMaxHistoryBytes;
    if (worker_started_ || (canceled && canceled(user)) || !in.ValidHistory(budget) ||
        (in.active && (!timeline_ || !timeline_->Paused()))) return false;
    rebuilding_ = in.active;
    rebuild_tail_ = in.ready.size();
    if (in.configured) {
        Configure(in.mime.c_str(), in.width, in.height, in.completed, in.config.data(), in.config.size());
        if (!worker_started_) return false;
    } else {
        ResetSession(in.completed);
    }
    pthread_mutex_lock(&mtx_);
    if (in.active) {
        // The worker is private until all pictures have been reconstructed.
        // No output callbacks, guest memory writes or duplicate completions.
        cancel_rebuild_ = canceled;
        cancel_user_ = user;
        inputs_.assign(in.prefix.begin(), in.prefix.end());
        pthread_cond_signal(&cv_);
        while (rebuilding_ && !quit_) pthread_cond_wait(&cv_, &mtx_);
        cancel_rebuild_ = nullptr;
        cancel_user_ = nullptr;
        bool same = history_valid_ && history_.size() == in.prefix.size() && decoded_.size() == in.ready.size();
        for (size_t i = 0; same && i < in.ready.size(); ++i) {
            auto& actual = decoded_[i];
            const auto& want = in.ready[i];
            same = actual.av_frame && actual.width == want.width && actual.height == want.height &&
                   actual.pts_us == want.pts_us;
            actual.frame_interval_us = want.interval_us;
        }
        if (!same || quit_ || (canceled && canceled(user))) {
            pthread_mutex_unlock(&mtx_);
            return false;
        }
        inputs_.assign(in.pending.begin(), in.pending.end() - size_t(in.held));
        if (in.held) held_input_ = in.pending.back();
        const auto now = NowUs();
        has_clock_ = in.clock;
        clock_host0_us_ = now - int64_t(in.clock_age);
        clock_pts0_us_ = in.clock_pts;
        has_last_decoded_pts_ = in.has_decoded_pts;
        last_decoded_pts_us_ = in.last_decoded_pts;
        has_acquired_img_ = in.acquired;
        acquired_img_ = in.acquired_image;
        last_acquire_host_us_ = now - int64_t(in.acquired_age);
        last_acquire_pts_us_ = in.acquired_pts;
        last_acquire_presents_ = in.acquired_presents;
        last_acquire_interval_us_ = in.acquired_interval;
        running_ = true;
    }
    submitted_count_.store(in.submitted, std::memory_order_relaxed);
    frames_decoded_.store(in.decoded, std::memory_order_relaxed);
    last_pts_us_ = in.last_pts;
    handed_.store(in.handed, std::memory_order_release);
    registered_imgs_ = in.registered;
    for (const auto& image : in.available) {
        free_imgs_.push_back({image.id, image.fence_done});
        if (image.release) release_fences_[image.id] = {image.syncpt, image.value};
    }
    outputs_.assign(in.outputs.begin(), in.outputs.end());
    pthread_mutex_unlock(&mtx_);
    return true;
}

std::string Nx2VideoEngine::FormatDebugState() const {
    pthread_mutex_lock(&mtx_);
    char buf[256]{};
    std::snprintf(buf, sizeof(buf),
                  "run=%u end=%u eq=%u wp=%u in=%zu dec=%zu free=%zu out=%zu sp=%u/%u eos_us=%lld",
                  running_ ? 1u : 0u, stream_ended_ ? 1u : 0u, end_queued_ ? 1u : 0u,
                  syncpt_waiter_pending_ ? 1u : 0u, inputs_.size(), decoded_.size(),
                  free_imgs_.size(), outputs_.size(),
                  syncpt_cur_.load(std::memory_order_acquire),
                  handed_.load(std::memory_order_acquire),
                  static_cast<long long>(eos_reached_us_));
    pthread_mutex_unlock(&mtx_);
    return std::string(buf);
}

#ifdef MARIACHII_HOST_BUILD
void Nx2VideoEngine::TestStepPostEosDrainForUnitTest(bool force_elapsed) {
    pthread_mutex_lock(&mtx_);
    if (stream_ended_ && syncpt_waiter_pending_ && inputs_.empty() && decoded_.empty() &&
        !free_imgs_.empty()) {
        if (eos_reached_us_ == 0) eos_reached_us_ = NowUs();
        if (force_elapsed || NowUs() - eos_reached_us_ >= 250'000ll) {
            uint32_t cur_sp = syncpt_cur_.load(std::memory_order_acquire);
            while (!free_imgs_.empty()) {
                const FreeImg fimg = free_imgs_.front();
                free_imgs_.pop_front();
                outputs_.push_back({fimg.id, width_, height_, last_pts_us_, 0u, true});
                if (!fimg.fence_done && cur_sp < handed_.load(std::memory_order_acquire)) {
                    cur_sp = syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                }
            }
            if (cur_sp >= handed_.load(std::memory_order_acquire)) {
                syncpt_waiter_pending_ = false;
            }
            pthread_mutex_unlock(&mtx_);
            if (progress_fn_) progress_fn_(cur_sp, false, user_);
            return;
        }
    }
    pthread_mutex_unlock(&mtx_);
}
size_t Nx2VideoEngine::TestOutputCount() const {
    pthread_mutex_lock(&mtx_);
    const size_t n = outputs_.size();
    pthread_mutex_unlock(&mtx_);
    return n;
}
bool Nx2VideoEngine::TestSyncptWaiterPending() const {
    pthread_mutex_lock(&mtx_);
    const bool v = syncpt_waiter_pending_;
    pthread_mutex_unlock(&mtx_);
    return v;
}
size_t Nx2VideoEngine::TestFreeImgCount() const {
    pthread_mutex_lock(&mtx_);
    const size_t n = free_imgs_.size();
    pthread_mutex_unlock(&mtx_);
    return n;
}
#endif

void Nx2VideoEngine::UnregisterBuffer(uint32_t image_id) {
    pthread_mutex_lock(&mtx_);
    for (auto it = registered_imgs_.begin(); it != registered_imgs_.end();) {
        if (*it == image_id) it = registered_imgs_.erase(it);
        else ++it;
    }
    if (has_acquired_img_ && acquired_img_ == image_id) {
        has_acquired_img_ = false;
    }
    for (auto it = free_imgs_.begin(); it != free_imgs_.end();) {
        if (it->id == image_id) it = free_imgs_.erase(it);
        else ++it;
    }
    release_fences_.erase(image_id);
    pthread_mutex_unlock(&mtx_);
}

bool Nx2VideoEngine::HasInputRoomLocked() const {
    return running_ && !end_queued_ && !stream_ended_ && inputs_.size() < kMaxQueuedInputs;
}

bool Nx2VideoEngine::HasInputRoom() const {
    pthread_mutex_lock(&mtx_);
    const bool ok = HasInputRoomLocked();
    pthread_mutex_unlock(&mtx_);
    return ok;
}

std::optional<bool> Nx2VideoEngine::TryHasInputRoom() const {
    if (pthread_mutex_trylock(&mtx_)) return std::nullopt;
    const bool ok = HasInputRoomLocked();
    pthread_mutex_unlock(&mtx_);
    return ok;
}

bool Nx2VideoEngine::SubmitInput(const uint8_t* data, size_t size, uint64_t pts_us, bool eos,
                                 uint64_t* out_sub_id) {
    pthread_mutex_lock(&mtx_);
    InputPacket pkt{};
    if (data != nullptr && size > 0) {
        pkt.data.assign(data, data + size);
    }
    pkt.pts_us = pts_us;
    pkt.eos = eos;
    // Some clients ignore ResultDecoderBusy and advance to the next compressed frame without
    // retrying. Retain the refused packet in held_input_ and push it ahead of the next distinct
    // packet so inter-frame codecs (VP9/H.264/AV1) never lose reference frames, while retrying
    // clients that resubmit the identical packet are deduplicated cleanly.
    if (held_input_.has_value()) {
        if (held_input_->eos != pkt.eos || held_input_->pts_us != pkt.pts_us ||
            held_input_->data != pkt.data) {
            inputs_.push_back(std::move(*held_input_));
        }
        held_input_.reset();
    }
    if (!eos && inputs_.size() >= kMaxQueuedInputs) {
        held_input_ = std::move(pkt);
        pthread_mutex_unlock(&mtx_);
        return false; // Caller replies 0x1c266f (ResultDecoderBusy)
    }
    inputs_.push_back(std::move(pkt));
    stream_ended_ = false;
    if (eos) end_queued_ = true;
    const bool has_room = running_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
    const uint64_t sid = submitted_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    pthread_cond_signal(&cv_);
    pthread_mutex_unlock(&mtx_);

    if (out_sub_id) *out_sub_id = sid;
    if (has_room && progress_fn_) {
        progress_fn_(syncpt_cur_.load(std::memory_order_acquire), true, user_);
    }
    return true;
}

bool Nx2VideoEngine::GetOutputInfo(VdecOutputInfo* out, uint64_t present_count) {
    if (!out) return false;
    pthread_mutex_lock(&mtx_);
    if (outputs_.empty()) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    *out = outputs_.front();
    outputs_.pop_front();
    if (!out->end && out->pts_us < 0x1000000000000ull) {
        const int64_t now_us = NowUs();
        const int64_t acq_off = now_us - static_cast<int64_t>(out->pts_us);
        const int64_t cur_off = clock_host0_us_ - static_cast<int64_t>(clock_pts0_us_);
        if (!has_clock_ || (has_acquired_img_ && now_us - last_acquire_host_us_ > kPauseGapUs) ||
            (has_acquired_img_ && out->pts_us < last_acquire_pts_us_) ||
            (acq_off - cur_off > kMaxCatchUpUs)) {
            has_clock_ = true;
            clock_host0_us_ = now_us;
            clock_pts0_us_ = out->pts_us;
        }
        has_acquired_img_ = true;
        acquired_img_ = out->image;
        last_acquire_host_us_ = now_us;
        last_acquire_pts_us_ = out->pts_us;
        last_acquire_presents_ = present_count;
        last_acquire_interval_us_ = out->frame_interval_us;
    }
    pthread_mutex_unlock(&mtx_);
    return true;
}

void Nx2VideoEngine::DrainTextureInvalidations(std::vector<std::pair<uint64_t, uint64_t>>& out) {
    pthread_mutex_lock(&mtx_);
    if (!pending_tex_invals_.empty()) {
        out.insert(out.end(), pending_tex_invals_.begin(), pending_tex_invals_.end());
        pending_tex_invals_.clear();
    }
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::DrainNativeOrderWrites(std::vector<std::pair<uint64_t, uint64_t>>& out) {
    pthread_mutex_lock(&mtx_);
    if (!pending_native_order_writes_.empty()) {
        out.insert(out.end(), pending_native_order_writes_.begin(), pending_native_order_writes_.end());
        pending_native_order_writes_.clear();
    }
    pthread_mutex_unlock(&mtx_);
}

void Nx2VideoEngine::WriteDecodedFrame(const DecodedPic& pic, uint32_t image_id,
                                       uint32_t* out_w, uint32_t* out_h,
                                       void** io_sws, std::vector<uint8_t>& scratch,
                                       std::vector<uint8_t>& tiled) {
    *out_w = pic.width ? pic.width : width_;
    *out_h = pic.height ? pic.height : height_;
    if (!resolve_fn_ || !write_fn_) return;

    VdecImageTarget tgt{};
    if (!resolve_fn_(image_id, &tgt, user_) || tgt.addr == 0 || tgt.size == 0) {
        return;
    }
    const uint32_t w = std::min(*out_w, tgt.width > 0 ? tgt.width : *out_w);
    const uint32_t h = std::min(*out_h, tgt.height > 0 ? tgt.height : *out_h);
    *out_w = w;
    *out_h = h;

#ifdef MARIACHII_FFMPEG_VDEC
    const AVFrame* f = static_cast<const AVFrame*>(pic.av_frame);
    if (f == nullptr || w == 0 || h == 0 || tgt.pitch == 0) return;

    const bool block_linear = tgt.gpu_read && !tgt.is_nv12;
    const AVPixelFormat dst_fmt = tgt.is_nv12
                                      ? AV_PIX_FMT_NV12
                                      : ((tgt.is_bgra && !block_linear) ? AV_PIX_FMT_BGRA : AV_PIX_FMT_RGBA);
    const uint64_t needed = tgt.is_nv12
                                ? (tgt.chroma_offset + tgt.pitch * ((static_cast<uint64_t>(h) + 1u) / 2u))
                                : (tgt.pitch * static_cast<uint64_t>(h));
    if (tgt.size < needed) return;
    scratch.resize(static_cast<size_t>(tgt.size));

    bool fast_done = false;
    if (dst_fmt == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_YUV420P &&
        f->color_range != AVCOL_RANGE_JPEG &&
        static_cast<uint32_t>(f->width) == w && static_cast<uint32_t>(f->height) == h) {
        // Fast direct YUV420P -> NV12 plane copy + chroma interleave (zero swscale cost!)
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + static_cast<size_t>(y) * tgt.pitch,
                        f->data[0] + static_cast<size_t>(y) * f->linesize[0], w);
        }
        const uint32_t cw = (w + 1u) / 2u;
        const uint32_t ch = (h + 1u) / 2u;
        for (uint32_t y = 0; y < ch; ++y) {
            const uint8_t* u = f->data[1] + static_cast<size_t>(y) * f->linesize[1];
            const uint8_t* v = f->data[2] + static_cast<size_t>(y) * f->linesize[2];
            uint8_t* dst = scratch.data() + tgt.chroma_offset + static_cast<size_t>(y) * tgt.pitch;
            for (uint32_t x = 0; x < cw; ++x) {
                dst[x * 2u + 0u] = u[x];
                dst[x * 2u + 1u] = v[x];
            }
        }
        fast_done = true;
    } else if (dst_fmt == AV_PIX_FMT_NV12 && f->format == AV_PIX_FMT_NV12 &&
               static_cast<uint32_t>(f->width) == w && static_cast<uint32_t>(f->height) == h) {
        const uint32_t uv_bytes = ((w + 1u) / 2u) * 2u;
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + static_cast<size_t>(y) * tgt.pitch,
                        f->data[0] + static_cast<size_t>(y) * f->linesize[0], w);
        }
        for (uint32_t y = 0; y < (h + 1u) / 2u; ++y) {
            std::memcpy(scratch.data() + tgt.chroma_offset + static_cast<size_t>(y) * tgt.pitch,
                        f->data[1] + static_cast<size_t>(y) * f->linesize[1], uv_bytes);
        }
        fast_done = true;
    }

    if (!fast_done) {
        SwsContext* sws = static_cast<SwsContext*>(*io_sws);
        sws = sws_getCachedContext(sws, f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                   static_cast<int>(w), static_cast<int>(h), dst_fmt,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
        *io_sws = sws;
        if (!sws) return;
        int space = SWS_CS_ITU601;
        if (f->colorspace == AVCOL_SPC_BT709 ||
            (f->colorspace == AVCOL_SPC_UNSPECIFIED && f->height >= 720)) {
            space = SWS_CS_ITU709;
        } else if (f->colorspace == AVCOL_SPC_BT2020_NCL || f->colorspace == AVCOL_SPC_BT2020_CL) {
            space = SWS_CS_BT2020;
        }
        const int src_full = (f->color_range == AVCOL_RANGE_JPEG ||
                              f->format == AV_PIX_FMT_YUVJ420P ||
                              f->format == AV_PIX_FMT_YUVJ422P ||
                              f->format == AV_PIX_FMT_YUVJ444P) ? 1 : 0;
        const int* coeffs = sws_getCoefficients(space);
        sws_setColorspaceDetails(sws, coeffs, src_full, coeffs, tgt.is_nv12 ? 0 : 1, 0, 1 << 16, 1 << 16);
        uint8_t* planes[4]{scratch.data(), nullptr, nullptr, nullptr};
        int strides[4]{static_cast<int>(tgt.pitch), 0, 0, 0};
        if (tgt.is_nv12) {
            planes[1] = scratch.data() + tgt.chroma_offset;
            strides[1] = static_cast<int>(tgt.pitch);
        }
        sws_scale(sws, f->data, f->linesize, 0, f->height, planes, strides);
    }

    if (block_linear) {
        tiled.assign(static_cast<size_t>(tgt.size), 0);
        gpu::SwizzleBlockLinear(tiled.data(), scratch.data(),
                                static_cast<uint32_t>(tgt.pitch / 4u), tgt.height, 4u, 16u);
        write_fn_(tgt.addr, tgt.is_gpu_va, tiled.data(), tiled.size(), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, false, user_);
    } else if (tgt.is_nv12) {
        write_fn_(tgt.addr, tgt.is_gpu_va, scratch.data(), static_cast<size_t>(tgt.pitch * h), user_);
        write_fn_(tgt.addr + tgt.chroma_offset, tgt.is_gpu_va, scratch.data() + tgt.chroma_offset,
                  static_cast<size_t>(tgt.pitch * ((h + 1u) / 2u)), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, false, user_);
    } else {
        write_fn_(tgt.addr, tgt.is_gpu_va, scratch.data(), static_cast<size_t>(tgt.pitch * h), user_);
        if (pitch_frame_fn_) pitch_frame_fn_(image_id, true, user_);
    }

    if (tgt.gpu_inval_va != 0) {
        pthread_mutex_lock(&mtx_);
        pending_tex_invals_.emplace_back(tgt.gpu_inval_va, tgt.size);
        if (block_linear) {
            pending_native_order_writes_.emplace_back(tgt.gpu_inval_va, tgt.size);
        }
        pthread_mutex_unlock(&mtx_);
    }
#else
    (void)io_sws;
    (void)scratch;
    (void)tiled;
#endif
}

void* Nx2VideoEngine::WorkerEntry(void* arg) {
    static_cast<Nx2VideoEngine*>(arg)->WorkerLoop();
    return nullptr;
}

void Nx2VideoEngine::WorkerLoop() {
#ifdef MARIACHII_FFMPEG_VDEC
    // Background decode strictly off exclusive display CPU 5 and off even guest CPUs {0,2,4,6,8,10}.
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 1));
    (void)scePthreadSetprio(pthread_self(), 690);  // Below guest (600) and GPU (384)
#endif
    AVCodecContext* av_ctx = nullptr;
    AVPacket* av_pkt = av_packet_alloc();
    SwsContext* sws = nullptr;
    std::string open_mime;
    std::string failed_mime;
    std::vector<uint8_t> pkt_buf;
    std::vector<uint8_t> h264_tmp;
    std::multiset<uint64_t> pending_pts;
#else
    void* sws = nullptr;
#endif
    std::vector<uint8_t> scratch;
    std::vector<uint8_t> tiled;

    auto close_codec = [&]() {
#ifdef MARIACHII_FFMPEG_VDEC
        if (av_ctx) {
            avcodec_free_context(&av_ctx);
            av_ctx = nullptr;
        }
        open_mime.clear();
        pending_pts.clear();
#endif
    };

    // Progress callbacks can outlive Stop's last buffer write. A checkpoint
    // must not race a callback that is still updating guest events.
    auto publish = [&](uint32_t completed, bool ready) {
        publishing_ = true;
        pthread_mutex_unlock(&mtx_);
        if (progress_fn_) progress_fn_(completed, ready, user_);
        pthread_mutex_lock(&mtx_);
        publishing_ = false;
    };

    pthread_mutex_lock(&mtx_);
    const auto paused = [&] { return timeline_ && timeline_->Paused() && !rebuilding_; };
    for (;;) {
        while (!quit_ && !flush_req_ && !paused() &&
               !(running_ && !decoded_.empty() && !free_imgs_.empty()) &&
               !(!inputs_.empty() && (rebuilding_ || decoded_.size() < kMaxDecodedAhead))) {
            if (running_ && stream_ended_ && syncpt_waiter_pending_ &&
                inputs_.empty() && decoded_.empty() && !free_imgs_.empty()) {
                if (eos_reached_us_ == 0) eos_reached_us_ = NowUs();
                const int64_t elapsed_us = NowUs() - eos_reached_us_;
                if (elapsed_us >= 250'000ll) {
                    uint32_t cur_sp = syncpt_cur_.load(std::memory_order_acquire);
                    while (!free_imgs_.empty()) {
                        const FreeImg fimg = free_imgs_.front();
                        free_imgs_.pop_front();
                        outputs_.push_back({fimg.id, width_, height_, last_pts_us_, 0u, true});
                        if (!fimg.fence_done && cur_sp < handed_.load(std::memory_order_acquire)) {
                            cur_sp = syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                        }
                    }
                    if (cur_sp >= handed_.load(std::memory_order_acquire)) {
                        syncpt_waiter_pending_ = false;
                    }
                    publish(cur_sp, false);
                    continue;
                }
                const int64_t rem_us = 250'000ll - elapsed_us;
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                const int64_t wait_ns = std::min<int64_t>(rem_us, 20'000ll) * 1000ll;
                ts.tv_nsec += static_cast<long>(wait_ns);
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                pthread_cond_timedwait(&cv_, &mtx_, &ts);
                continue;
            }
            if (running_ && !end_queued_ && !stream_ended_ && inputs_.size() < kMaxQueuedInputs &&
                progress_fn_ != nullptr) {
                // Re-signal the auto-clearing submission-ready event every 4 ms while the input
                // queue has room so a concurrent guest ClearEvent can never deadlock submission.
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 4'000'000l;
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                if (pthread_cond_timedwait(&cv_, &mtx_, &ts) != 0) {
                    const bool still_ready = running_ && !quit_ && !flush_req_ &&
                                             !end_queued_ && !stream_ended_ &&
                                             inputs_.size() < kMaxQueuedInputs;
                    const uint32_t cur_sp = syncpt_cur_.load(std::memory_order_acquire);
                    if (still_ready && !paused()) publish(cur_sp, true);
                }
            } else {
                pthread_cond_wait(&cv_, &mtx_);
            }
        }
        if (quit_) break;
        if (paused()) {
            pthread_mutex_unlock(&mtx_);
            timeline_->Wait(quit_);
            pthread_mutex_lock(&mtx_);
            continue;
        }

        if (flush_req_) {
            flush_req_ = false;
            for (auto& p : decoded_) FreePic(p);
            decoded_.clear();
            flushing_ = worker_busy_ = true;
            pthread_mutex_unlock(&mtx_);
#ifdef MARIACHII_FFMPEG_VDEC
            if (av_ctx) avcodec_flush_buffers(av_ctx);
            pending_pts.clear();
#endif
            pthread_mutex_lock(&mtx_);
            flushing_ = worker_busy_ = false;
            pthread_cond_broadcast(&cv_);
            continue;
        }

        // 1. Deliver ready decoded frames into free output images.
        // Multi-buffer output rings (>= 3 registered images) pre-roll and fill free slots at full
        // decode speed matching hardware NVDEC so self-paced players never starve on startup;
        // 1-2 buffer non-self-paced streams keep real-time PTS pacing and drop-behind protection.
        if (running_ && !decoded_.empty() && !free_imgs_.empty()) {
            const size_t in_engine = free_imgs_.size() + outputs_.size();
            const size_t client_held =
                (registered_imgs_.size() > in_engine) ? (registered_imgs_.size() - in_engine) : 0u;
            // Drop overtaken intermediate frames only when client holds <= 2 images (matches NX2 GSV).
            if (has_clock_ && client_held <= 2u && decoded_.size() >= 2u) {
                const int64_t now_us = NowUs();
                const int64_t elapsed = now_us - clock_host0_us_;
                while (decoded_.size() >= 2u && !decoded_[0].end && !decoded_[1].end) {
                    const uint64_t next_pts = decoded_[1].pts_us;
                    if (next_pts > clock_pts0_us_ && next_pts < 0x1000000000000ull &&
                        static_cast<int64_t>(next_pts - clock_pts0_us_) + 34000ll < elapsed) {
                        FreePic(decoded_.front());
                        decoded_.pop_front();
                        ++frames_dropped_;
                    } else {
                        break;
                    }
                }
            }

            DecodedPic pic = decoded_.front();
            // Real-time PTS pacing only for 1-2 buffer non-self-paced rings (prevents fast-forward)
            // without starving multi-buffer startup pre-roll rings.
            bool deliver_now = true;
            if (has_clock_ && registered_imgs_.size() <= 2u &&
                !pic.end && pic.pts_us > clock_pts0_us_ && pic.pts_us < 0x1000000000000ull) {
                const int64_t due_us = clock_host0_us_ + static_cast<int64_t>(pic.pts_us - clock_pts0_us_);
                const int64_t wait_us = due_us - NowUs();
                if (wait_us > 5'000'000ll) {
                    // True timeline jump (> 5 s discontinuity): re-anchor playback clock cleanly.
                    clock_host0_us_ = NowUs();
                    clock_pts0_us_ = pic.pts_us;
                } else if (wait_us > 2000ll) {
                    if (!inputs_.empty() && decoded_.size() < kMaxDecodedAhead) {
                        deliver_now = false;
                    } else {
                        pthread_mutex_unlock(&mtx_);
                        usleep(static_cast<useconds_t>(std::min<int64_t>(wait_us, 4000)));
                        pthread_mutex_lock(&mtx_);
                        continue; // re-check flush/quit/clock
                    }
                }
            }

            if (deliver_now) {
                const FreeImg free_slot = free_imgs_.front();
                const uint32_t img_id = free_slot.id;
                const uint64_t gen = flush_gen_;
                if (auto rf_it = release_fences_.find(img_id); rf_it != release_fences_.end()) {
                    const auto fence = rf_it->second;
                    worker_busy_ = true;
                    pthread_mutex_unlock(&mtx_);
                    const bool available = wait_fence_fn_ && wait_fence_fn_(fence.first, fence.second, user_);
                    if (!available) usleep(1000);
                    pthread_mutex_lock(&mtx_);
                    worker_busy_ = false;
                    pthread_cond_broadcast(&cv_);
                    // Flush/unregister can run while waiting. Never touch the
                    // previously observed picture or image if either changed.
                    const auto current = release_fences_.find(img_id);
                    if (!available || gen != flush_gen_ || quit_ || flush_req_ || paused() || !running_ ||
                        decoded_.empty() || free_imgs_.empty() || free_imgs_.front().id != img_id ||
                        current == release_fences_.end() || current->second != fence) continue;
                    release_fences_.erase(current);
                }
                decoded_.pop_front();
                free_imgs_.pop_front();
                uint32_t out_w = width_;
                uint32_t out_h = height_;
                worker_busy_ = true;
                pthread_mutex_unlock(&mtx_);
                void* sws_ptr = static_cast<void*>(sws);
                WriteDecodedFrame(pic, img_id, &out_w, &out_h, &sws_ptr, scratch, tiled);
#ifdef MARIACHII_FFMPEG_VDEC
                sws = static_cast<SwsContext*>(sws_ptr);
#else
                sws = sws_ptr;
#endif
                FreePic(pic);

                pthread_mutex_lock(&mtx_);
                worker_busy_ = false;
                pthread_cond_broadcast(&cv_);
                if (gen != flush_gen_ || flush_req_ || quit_ || !running_) {
                    if (running_ && !quit_) {
                        if (!free_slot.fence_done &&
                            syncpt_cur_.load(std::memory_order_acquire) < handed_.load(std::memory_order_acquire)) {
                            const uint32_t new_sp = syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                            if (progress_fn_) publish(new_sp, true);
                            FreeImg done_slot = free_slot;
                            done_slot.fence_done = true;
                            free_imgs_.push_front(done_slot);
                        } else {
                            free_imgs_.push_front(free_slot);
                        }
                    }
                    continue;
                }
                // Playback clock arms on first GetOutputInfo() acquisition (not prematurely before
                // the guest has even consumed Frame #0) so initial output ring buffers pre-roll fast.
                outputs_.push_back({img_id, out_w, out_h, pic.pts_us, pic.frame_interval_us, pic.end});
                if (pic.end) {
                    stream_ended_ = true;
                    end_queued_ = false;
                    has_clock_ = false;
                    eos_reached_us_ = NowUs();
                }
                uint32_t new_sp = syncpt_cur_.load(std::memory_order_acquire);
                if (!free_slot.fence_done && new_sp < handed_.load(std::memory_order_acquire)) {
                    new_sp = syncpt_cur_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                }
                if (new_sp >= handed_.load(std::memory_order_acquire)) {
                    syncpt_waiter_pending_ = false;
                }
                ++frames_out_;
                if (frames_out_ == 1u || (frames_out_ % 300u) == 0u || pic.end) {
                    platform::Log("nx2:vdec: frame #%llu (%ux%u pts=%llu us%s) img=%u dropped=%llu syncpt=%u/%u",
                                  static_cast<unsigned long long>(frames_out_), out_w, out_h,
                                  static_cast<unsigned long long>(pic.pts_us),
                                  pic.end ? " EOS" : "", img_id,
                                  static_cast<unsigned long long>(frames_dropped_),
                                  new_sp, handed_.load(std::memory_order_relaxed));
                }
                const bool sig_ready = running_ && !stream_ended_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
                publish(new_sp, sig_ready);
                continue;
            }
        }

        // 2. Pop next compressed input packet and decode via FFmpeg/dav1d
        if (!inputs_.empty() && (rebuilding_ || decoded_.size() < kMaxDecodedAhead)) {
            if (rebuilding_ && cancel_rebuild_ && cancel_rebuild_(cancel_user_)) {
                inputs_.clear();
                ResetHistory(false);
                rebuilding_ = false;
                pthread_cond_broadcast(&cv_);
                continue;
            }
            InputPacket pkt = std::move(inputs_.front());
            inputs_.pop_front();
            std::string mime = codec_mime_;
            if (mime.empty() && LooksLikeH264(pkt.data)) {
                mime = "video/avc";
                codec_mime_ = mime;
            }
            std::vector<uint8_t> config_prefix;
            if (!config_sent_ && !config_data_.empty() && !pkt.data.empty()) {
                config_prefix = config_data_;
                config_sent_ = true;
            }
            if (pkt.eos) {
                config_sent_ = false;
            }
            const bool sig_ready = running_ && !stream_ended_ && !end_queued_ && inputs_.size() < kMaxQueuedInputs;
            const uint32_t cur_sp = syncpt_cur_.load(std::memory_order_acquire);
            const uint64_t dec_gen = flush_gen_;
            worker_busy_ = true;
            pthread_mutex_unlock(&mtx_);

            if (sig_ready && progress_fn_) progress_fn_(cur_sp, true, user_);

            std::vector<DecodedPic> batch;
            bool decoded_ok = false;
#ifdef MARIACHII_FFMPEG_VDEC
            if (!mime.empty() && (!av_ctx || open_mime != mime) && failed_mime != mime) {
                close_codec();
                const AVCodec* dec = FindDecoderForMime(mime);
                if (dec != nullptr) {
                    av_ctx = avcodec_alloc_context3(dec);
                    if (av_ctx) {
                        av_ctx->thread_count = 4; // 4 background threads (prio 690); slice-only avoids frame-thread delay
                        av_ctx->thread_type = FF_THREAD_SLICE;
                        if (avcodec_open2(av_ctx, dec, nullptr) == 0) {
                            open_mime = mime;
                            failed_mime.clear();
                            platform::Log("nx2:vdec: opened software decoder \"%s\" (%s, 4 threads)",
                                          mime.c_str(), dec->name);
                        } else {
                            platform::Log("nx2:vdec: avcodec_open2 failed for \"%s\"", mime.c_str());
                            avcodec_free_context(&av_ctx);
                            failed_mime = mime;
                        }
                    }
                } else {
                    platform::Log("nx2:vdec: no FFmpeg decoder for codec \"%s\"", mime.c_str());
                    failed_mime = mime;
                }
            }

            if (av_ctx && av_pkt) {
                decoded_ok = true;
                auto drain_frames = [&]() {
                    for (;;) {
                        AVFrame* fr = av_frame_alloc();
                        if (!fr) { decoded_ok = false; break; }
                        const int r = avcodec_receive_frame(av_ctx, fr);
                        if (r == 0) {
                            // Prefer fr->pts before best_effort_timestamp (libdav1d may leave best_effort_timestamp at 0)
                            int64_t stamp = (fr->pts != AV_NOPTS_VALUE) ? fr->pts : fr->best_effort_timestamp;
                            uint64_t fpts = pkt.pts_us;
                            if (stamp != AV_NOPTS_VALUE && (stamp != 0 || pending_pts.empty() || *pending_pts.begin() == 0)) {
                                fpts = static_cast<uint64_t>(stamp);
                                if (auto it = pending_pts.find(fpts); it != pending_pts.end()) {
                                    pending_pts.erase(it);
                                }
                            } else if (!pending_pts.empty()) {
                                fpts = *pending_pts.begin();
                                pending_pts.erase(pending_pts.begin());
                            }
                            batch.push_back({fr, static_cast<uint32_t>(fr->width),
                                             static_cast<uint32_t>(fr->height), fpts, 0u, false});
                        } else {
                            if (r != AVERROR(EAGAIN) && r != AVERROR_EOF) decoded_ok = false;
                            av_frame_free(&fr);
                            break;
                        }
                    }
                };
                if (!pkt.data.empty()) {
                    const std::vector<uint8_t>* use_data = &pkt.data;
                    const std::vector<uint8_t>* use_cfg = &config_prefix;
                    std::vector<uint8_t> h264_cfg_tmp;
                    if (open_mime.find("avc") != std::string::npos || open_mime.find("264") != std::string::npos) {
                        MaybeConvertH264ToAnnexB(pkt.data, h264_tmp);
                        use_data = &h264_tmp;
                        if (!config_prefix.empty()) {
                            MaybeConvertH264ToAnnexB(config_prefix, h264_cfg_tmp);
                            use_cfg = &h264_cfg_tmp;
                        }
                    }
                    const size_t total_sz = use_cfg->size() + use_data->size();
                    pkt_buf.assign(total_sz + AV_INPUT_BUFFER_PADDING_SIZE, 0);
                    if (!use_cfg->empty()) {
                        std::memcpy(pkt_buf.data(), use_cfg->data(), use_cfg->size());
                    }
                    if (!use_data->empty()) {
                        std::memcpy(pkt_buf.data() + use_cfg->size(), use_data->data(), use_data->size());
                    }
                    av_packet_unref(av_pkt);
                    av_pkt->data = pkt_buf.data();
                    av_pkt->size = static_cast<int>(total_sz);
                    av_pkt->pts = static_cast<int64_t>(pkt.pts_us);
                    av_pkt->dts = av_pkt->pts;
                    if (pending_pts.size() >= 64u) pending_pts.erase(pending_pts.begin());
                    pending_pts.insert(pkt.pts_us);
                    int sret = avcodec_send_packet(av_ctx, av_pkt);
                    if (sret == AVERROR(EAGAIN)) {
                        drain_frames();
                        sret = avcodec_send_packet(av_ctx, av_pkt);
                    }
                    drain_frames();
                    if (sret != 0) decoded_ok = false;
                }
                if (pkt.eos) {
                    avcodec_send_packet(av_ctx, nullptr);
                    drain_frames();
                    avcodec_flush_buffers(av_ctx);
                    pending_pts.clear();
                }
            } else {
                // Fallback when codec string unrecognized: emit paced blank frame so game never hangs
                if (!pkt.eos) {
                    batch.push_back({nullptr, width_, height_, pkt.pts_us, 0u, false});
                }
            }
#else
            if (!pkt.eos) {
                batch.push_back({nullptr, width_, height_, pkt.pts_us, 0u, false});
            }
#endif

            pthread_mutex_lock(&mtx_);
            worker_busy_ = false;
            pthread_cond_broadcast(&cv_);
            if (dec_gen != flush_gen_ || flush_req_ || quit_) {
                ResetHistory(false);
                for (auto& p : batch) FreePic(p);
                continue;
            }
            if (!decoded_ok || (rebuilding_ && pkt.pictures != batch.size())) ResetHistory(false);
            if (history_valid_) KeepPacket(std::move(pkt), batch.size());
            if (rebuilding_) {
                // Only the undelivered suffix is live. Throw away older
                // output immediately, leaving codec-internal references intact.
                for (auto& p : batch) {
                    decoded_.push_back(p);
                    if (decoded_.size() > rebuild_tail_) {
                        FreePic(decoded_.front());
                        decoded_.pop_front();
                    }
                }
                if (!history_valid_) inputs_.clear();
                if (inputs_.empty()) {
                    rebuilding_ = false;
                    pthread_cond_broadcast(&cv_);
                }
                continue;
            }
            frames_decoded_.fetch_add(batch.size(), std::memory_order_relaxed);
            for (auto& p : batch) {
                if (has_last_decoded_pts_ && p.pts_us > last_decoded_pts_us_ &&
                    p.pts_us - last_decoded_pts_us_ <= 1000000ull) {
                    const uint64_t dt = p.pts_us - last_decoded_pts_us_;
                    if (!decoded_.empty() && decoded_.back().pts_us == last_decoded_pts_us_ &&
                        decoded_.back().frame_interval_us == 0u) {
                        decoded_.back().frame_interval_us = dt;
                    }
                    if (!outputs_.empty() && outputs_.back().pts_us == last_decoded_pts_us_ &&
                        outputs_.back().frame_interval_us == 0u) {
                        outputs_.back().frame_interval_us = dt;
                    }
                    if (has_clock_ && has_acquired_img_ && last_acquire_interval_us_ == 0u &&
                        last_acquire_pts_us_ == last_decoded_pts_us_) {
                        last_acquire_interval_us_ = dt;
                    }
                    p.frame_interval_us = dt;
                }
                has_last_decoded_pts_ = true;
                last_decoded_pts_us_ = p.pts_us;
                last_pts_us_ = p.pts_us;
                decoded_.push_back(p);
            }
            if (pkt.eos) {
                if (decoded_.empty()) {
                    decoded_.push_back({nullptr, width_, height_, pkt.pts_us, 0u, true});
                } else {
                    decoded_.back().end = true;
                }
            }
        }
    }
    pthread_mutex_unlock(&mtx_);

    close_codec();
#ifdef MARIACHII_FFMPEG_VDEC
    if (sws) sws_freeContext(sws);
    if (av_pkt) av_packet_free(&av_pkt);
#endif
}

} // namespace mariachii::video
