// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/audio_out.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
#define MARIACHII_AUDIO_HISTORY 1
#include "platform/ps5/audio_history.h"
#include <new>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int sceAudioOutInit(void);
int sceAudioOutOpen(int user_id, int type, int index, uint32_t length, uint32_t frequency, uint32_t format);
int sceAudioOutClose(int handle);
int sceAudioOutOutput(int handle, const void* samples);
int sceAudioOutSetVolume(int handle, int flags, const int* volumes);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}
#endif

namespace mariachii::platform {

Ps5AudioOut::Ps5AudioOut() {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&pump_mtx_, &attr);
    pthread_mutex_init(&ring_mtx_, &attr);
    pthread_mutexattr_destroy(&attr);
}

Ps5AudioOut::~Ps5AudioOut() {
    Shutdown();
    pthread_mutex_destroy(&pump_mtx_);
    pthread_mutex_destroy(&ring_mtx_);
}

uint64_t Ps5AudioOut::RequestPlayback(unsigned speed) {
    speed = std::min(speed, 16u);
    auto last = requested_playback_.load(std::memory_order_acquire);
    while ((last & 255u) != speed) {
        const auto next = ((last + 256u) & ~uint64_t{255}) | speed;
        if (requested_playback_.compare_exchange_weak(last, next, std::memory_order_acq_rel))
            return next;
    }
    return last;
}

void Ps5AudioOut::ApplyPlaybackLocked(bool wait) {
    if (requested_playback_.load(std::memory_order_acquire) ==
        applied_playback_.load(std::memory_order_relaxed)) return;
    if (wait) pthread_mutex_lock(&ring_mtx_);
    else if (pthread_mutex_trylock(&ring_mtx_)) return;
    const auto request = requested_playback_.load(std::memory_order_acquire);
    speed_ = static_cast<unsigned>(request & 255u);
    if (speed_) {
        menu_ring_.Reset();
#ifdef MARIACHII_AUDIO_HISTORY
        if (game_history_) game_history_->StopPreview();
#endif
    }
    pthread_mutex_unlock(&ring_mtx_);
    applied_playback_.store(request, std::memory_order_release);
}

void Ps5AudioOut::SetPlayback(unsigned speed) {
    // Boot restore must wait for consumption and its event as one unit.
    RequestPlayback(speed);
    pthread_mutex_lock(&pump_mtx_);
    ApplyPlaybackLocked(true);
    pthread_mutex_unlock(&pump_mtx_);
}

bool Ps5AudioOut::TrySetPlayback(unsigned speed) {
    const auto request = RequestPlayback(speed);
    if (applied_playback_.load(std::memory_order_acquire) == request) return true;
    // Keep a busy device's request posted. The pump applies it at the next
    // grain boundary, even if the ticker has already cancelled and resumed.
    if (!pthread_mutex_trylock(&pump_mtx_)) {
        ApplyPlaybackLocked(false);
        pthread_mutex_unlock(&pump_mtx_);
    }
    return applied_playback_.load(std::memory_order_acquire) == request;
}

void Ps5AudioOut::MenuSound(const int16_t* samples, size_t n) {
    if (!samples || !n) return;
    pthread_mutex_lock(&ring_mtx_);
    if (!speed_) {
#ifdef MARIACHII_AUDIO_HISTORY
        if (game_history_) game_history_->StopPreview();
#endif
        menu_ring_.Reset();
        menu_ring_.Push(samples, std::min(n, kRingFrames), kRingFrames);
    }
    pthread_mutex_unlock(&ring_mtx_);
}

#ifdef MARIACHII_AUDIO_HISTORY
void Ps5AudioOut::EnableGameAudioHistory() {
    // Only the guest output opts in, before the pump starts. The launcher
    // also creates an output device and must never feed a recording.
    if (!IsRunning() && !thread_started_ && !game_history_)
        game_history_ = new (std::nothrow) GameAudioHistory;
}

bool Ps5AudioOut::HistoryPausedLocked() const {
    // Playback changes hold pump_mtx_ then ring_mtx_. Once zero speed has
    // been applied the last submitted grain is committed, and ring_mtx_
    // alone keeps the pump from resuming while the reader uses the samples.
    const auto request = requested_playback_.load(std::memory_order_acquire);
    return IsRunning() && !speed_ && !(request & 255u) &&
           request == applied_playback_.load(std::memory_order_acquire) && game_history_;
}

bool Ps5AudioOut::BeginGameAudioCapture() {
    pthread_mutex_lock(&ring_mtx_);
    const bool ready = HistoryPausedLocked() && !capture_audio_.load(std::memory_order_acquire);
    if (ready) {
        game_history_->Reset();
        capture_audio_.store(true, std::memory_order_release);
    }
    pthread_mutex_unlock(&ring_mtx_);
    return ready;
}

void Ps5AudioOut::DiscardGameAudio() {
    EndGameAudioCapture();
    pthread_mutex_lock(&ring_mtx_);
    if (HistoryPausedLocked()) game_history_->Reset();
    pthread_mutex_unlock(&ring_mtx_);
}

bool Ps5AudioOut::CopyRecentGameAudio(std::vector<int16_t>& out) const {
    out.clear();
    if (!IsRunning() || (requested_playback_.load(std::memory_order_acquire) & 255u)) return false;
    out.reserve(GameAudioHistory::kFrames * kChannels);
    pthread_mutex_lock(&ring_mtx_);
    const bool copied = HistoryPausedLocked() && !capture_audio_.load() && game_history_->Copy(out);
    pthread_mutex_unlock(&ring_mtx_);
    return copied;
}

bool Ps5AudioOut::PreviewRecentGameAudio() {
    pthread_mutex_lock(&ring_mtx_);
    const bool started = HistoryPausedLocked() && !capture_audio_.load() && game_history_->StartPreview();
    if (started) menu_ring_.Reset();
    pthread_mutex_unlock(&ring_mtx_);
    return started;
}

void Ps5AudioOut::StopGameAudioPreview() {
    pthread_mutex_lock(&ring_mtx_);
    if (game_history_) game_history_->StopPreview();
    pthread_mutex_unlock(&ring_mtx_);
}

bool Ps5AudioOut::PreviewingGameAudio() const {
    pthread_mutex_lock(&ring_mtx_);
    const bool playing = HistoryPausedLocked() && game_history_->Previewing();
    pthread_mutex_unlock(&ring_mtx_);
    return playing;
}
#endif

bool Ps5AudioOut::Init(ConsumedCallback on_consumed, void* user) {
    if (running_.load(std::memory_order_acquire)) {
        return true;
    }
    on_consumed_ = on_consumed;
    on_consumed_user_ = user;
    pthread_mutex_lock(&ring_mtx_);
    main_ring_.Reset();
    aux_ring_.Reset();
    menu_ring_.Reset();
    speed_ = 1;
    requested_playback_.store(1, std::memory_order_relaxed);
    applied_playback_.store(1, std::memory_order_relaxed);
    pthread_mutex_unlock(&ring_mtx_);
    frames_pushed_.store(0, std::memory_order_relaxed);
    frames_output_.store(0, std::memory_order_relaxed);
    underrun_grains_.store(0, std::memory_order_relaxed);
    frames_dropped_.store(0, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_release);

#ifndef MARIACHII_HOST_BUILD
    // sceAudioOutInit() is process-global on PS5 and returns SCE_AUDIO_OUT_ERROR_ALREADY_INIT
    // (0x80260009) on subsequent calls (e.g. launching a title after Home UI MenuAudio ran).
    // Initialize once per process and treat ALREADY_INIT as success.
    static pthread_mutex_t s_init_mtx = PTHREAD_MUTEX_INITIALIZER;
    static bool s_audio_out_inited = false;
    pthread_mutex_lock(&s_init_mtx);
    if (!s_audio_out_inited) {
        const int init_rc = sceAudioOutInit();
        const uint32_t urc = static_cast<uint32_t>(init_rc);
        if (init_rc < 0 && urc != 0x80260009u && urc != 0x80260001u) {
            pthread_mutex_unlock(&s_init_mtx);
            Log("audio_out: sceAudioOutInit failed: 0x%08x", urc);
            return false;
        }
        s_audio_out_inited = true;
    }
    pthread_mutex_unlock(&s_init_mtx);
    // user_id=0xff (system default), type=0 (MAIN), index=0, grain=256, rate=48000, format=1 (S16_STEREO)
    port_handle_ = sceAudioOutOpen(0xff, 0, 0, kGrainFrames, kSampleRate, 1u);
    if (port_handle_ < 0) {
        Log("audio_out: sceAudioOutOpen failed: 0x%08x", static_cast<uint32_t>(port_handle_));
        port_handle_ = -1;
        return false;
    }
    int vols[8]{};
    for (int i = 0; i < 8; ++i) vols[i] = 0x8000;
    (void)sceAudioOutSetVolume(port_handle_, 3, vols);

    if (pthread_create(&thread_, nullptr, ThreadEntry, this) != 0) {
        (void)sceAudioOutClose(port_handle_);
        port_handle_ = -1;
        Log("audio_out: pthread_create failed");
        return false;
    }
    thread_started_ = true;
    running_.store(true, std::memory_order_release);
    Log("audio_out: PS5 libSceAudioOut ready (handle=%d, 48000 Hz stereo S16, grain=%u)",
        port_handle_, kGrainFrames);
    return true;
#else
    if (pthread_create(&thread_, nullptr, ThreadEntry, this) != 0) {
        Log("audio_out: host pthread_create failed");
        return false;
    }
    thread_started_ = true;
    running_.store(true, std::memory_order_release);
    return true;
#endif
}

void Ps5AudioOut::Shutdown() {
    if (running_.exchange(false, std::memory_order_acq_rel) || thread_started_ || port_handle_ >= 0) {
        stop_.store(true, std::memory_order_release);
        if (thread_started_) {
            pthread_join(thread_, nullptr);
            thread_started_ = false;
        }
#ifndef MARIACHII_HOST_BUILD
        if (port_handle_ >= 0) {
            (void)sceAudioOutOutput(port_handle_, nullptr);
            (void)sceAudioOutClose(port_handle_);
            port_handle_ = -1;
        }
#endif
    }
#ifdef MARIACHII_AUDIO_HISTORY
    // Also release a preallocated history if device startup failed.
    pthread_mutex_lock(&ring_mtx_);
    EndGameAudioCapture();
    auto* history = game_history_;
    game_history_ = nullptr;
    pthread_mutex_unlock(&ring_mtx_);
    if (history) {
        history->Reset();
        delete history;
    }
#endif
}

void Ps5AudioOut::SetMasterVolume(float vol) {
    if (!std::isfinite(vol) || vol < 0.0f) vol = 0.0f;
    else if (vol > 1.0f) vol = 1.0f;
    master_vol_.store(vol, std::memory_order_relaxed);
}

size_t Ps5AudioOut::BufferedFrames() const {
    pthread_mutex_lock(&ring_mtx_);
    const size_t b = main_ring_.buffered;
    pthread_mutex_unlock(&ring_mtx_);
    return b;
}

size_t Ps5AudioOut::AuxBufferedFrames() const {
    pthread_mutex_lock(&ring_mtx_);
    const size_t b = aux_ring_.buffered;
    pthread_mutex_unlock(&ring_mtx_);
    return b;
}

bool Ps5AudioOut::TryBufferedFrames(uint32_t& main, uint32_t& aux) const {
    if (pthread_mutex_trylock(&ring_mtx_) != 0) return false;
    main = static_cast<uint32_t>(main_ring_.buffered);
    aux = static_cast<uint32_t>(aux_ring_.buffered);
    pthread_mutex_unlock(&ring_mtx_);
    return true;
}

void Ps5AudioOut::ClearAux() {
    pthread_mutex_lock(&ring_mtx_);
    aux_ring_.Reset();
    pthread_mutex_unlock(&ring_mtx_);
}

void Ps5AudioOut::CaptureGuestPcm(std::vector<int16_t>& main, std::vector<int16_t>& aux) const {
    // The pump has acknowledged pause. Copy only occupied stereo frames,
    // in playback order, excluding host menu cues and unused ring storage.
    auto copy = [](const RingChannel& channel, std::vector<int16_t>& pcm) {
        const size_t first = std::min(channel.buffered, kRingFrames - channel.read_pos);
        const auto* begin = channel.samples + kChannels * channel.read_pos;
        pcm.assign(begin, begin + kChannels * first);
        if (first < channel.buffered)
            pcm.insert(pcm.end(), channel.samples, channel.samples + kChannels * (channel.buffered - first));
    };
    pthread_mutex_lock(&ring_mtx_);
    copy(main_ring_, main);
    copy(aux_ring_, aux);
    pthread_mutex_unlock(&ring_mtx_);
}

bool Ps5AudioOut::RestoreGuestPcm(const std::vector<int16_t>& main, const std::vector<int16_t>& aux) {
    auto valid = [](const auto& pcm) {
        return pcm.size() <= kRingFrames * kChannels && pcm.size() % kChannels == 0;
    };
    if (!valid(main) || !valid(aux)) return false;
#ifdef MARIACHII_AUDIO_HISTORY
    pthread_mutex_lock(&pump_mtx_);
#endif
    pthread_mutex_lock(&ring_mtx_);
#ifdef MARIACHII_AUDIO_HISTORY
    EndGameAudioCapture();
    if (game_history_) game_history_->Reset();
#endif
    main_ring_.Reset();
    aux_ring_.Reset();
    main_ring_.Push(main.data(), main.size() / kChannels, kRingFrames);
    aux_ring_.Push(aux.data(), aux.size() / kChannels, kRingFrames);
    pthread_mutex_unlock(&ring_mtx_);
#ifdef MARIACHII_AUDIO_HISTORY
    pthread_mutex_unlock(&pump_mtx_);
#endif
    return true;
}

size_t Ps5AudioOut::RingChannel::Push(const int16_t* interleaved_lr, size_t stereo_frames,
                                      size_t max_latency_frames) {
    if (!interleaved_lr || stereo_frames == 0u) return 0u;
    // Cap ring lag (default ~80 ms) so audio never drifts behind gameplay after a pause or load spike.
    const size_t cap_limit = std::clamp<size_t>(max_latency_frames, 1u, kRingFrames);
    size_t dropped = 0u;
    if (stereo_frames >= cap_limit) {
        const size_t skip = stereo_frames - cap_limit;
        dropped = buffered + skip;
        interleaved_lr += skip * kChannels;
        stereo_frames = cap_limit;
        Reset();
    } else if (buffered + stereo_frames > cap_limit) {
        const size_t target = cap_limit - stereo_frames;
        const size_t drop = buffered - target;
        read_pos = (read_pos + drop) & (kRingFrames - 1u);
        buffered -= drop;
        dropped = drop;
    }
    const size_t avail = kRingFrames - buffered;
    const size_t take = (stereo_frames <= avail) ? stereo_frames : avail;
    const size_t wp = write_pos;
    const size_t first = std::min(take, kRingFrames - wp);
    std::memcpy(samples + wp * kChannels, interleaved_lr, first * kChannels * sizeof(int16_t));
    if (take > first) {
        std::memcpy(samples, interleaved_lr + first * kChannels, (take - first) * kChannels * sizeof(int16_t));
    }
    write_pos = (wp + take) & (kRingFrames - 1u);
    buffered += take;
    return dropped;
}

size_t Ps5AudioOut::RingChannel::Pop(int16_t* out, size_t max_frames) {
    const size_t got = (buffered >= max_frames) ? max_frames : buffered;
    if (got > 0u) {
        const size_t rp = read_pos;
        const size_t first = std::min(got, kRingFrames - rp);
        std::memcpy(out, samples + rp * kChannels, first * kChannels * sizeof(int16_t));
        if (got > first) {
            std::memcpy(out + first * kChannels, samples, (got - first) * kChannels * sizeof(int16_t));
        }
        read_pos = (rp + got) & (kRingFrames - 1u);
        buffered -= got;
    }
    return got;
}

void Ps5AudioOut::PushChannel(RingChannel& ch, const int16_t* interleaved_lr, size_t stereo_frames) {
    if (!interleaved_lr || stereo_frames == 0) return;
    frames_pushed_.fetch_add(stereo_frames, std::memory_order_relaxed);
    if (!running_.load(std::memory_order_acquire)) return;

    const size_t lat_ms = std::min<size_t>(HOT_PARAM(hle_audio_latency_ms), 1000u);
    const size_t max_latency_frames =
        std::clamp<size_t>(lat_ms * (kSampleRate / 1000u), kGrainFrames, kRingFrames - kGrainFrames);
    pthread_mutex_lock(&ring_mtx_);
    const size_t dropped = ch.Push(interleaved_lr, stereo_frames, max_latency_frames);
    pthread_mutex_unlock(&ring_mtx_);
    if (dropped > 0u) {
        frames_dropped_.fetch_add(dropped, std::memory_order_relaxed);
    }
}

void Ps5AudioOut::PushStereoS16(const int16_t* interleaved_lr, size_t stereo_frames) {
    PushChannel(main_ring_, interleaved_lr, stereo_frames);
}

void Ps5AudioOut::PushAuxStereoS16(const int16_t* interleaved_lr, size_t stereo_frames) {
    PushChannel(aux_ring_, interleaved_lr, stereo_frames);
}

size_t Ps5AudioOut::PopMixedGrain(int16_t* out_grain, size_t max_frames) {
#ifdef MARIACHII_AUDIO_HISTORY
    bool preview = false;
    return PopOutput(out_grain, max_frames, preview);
}

size_t Ps5AudioOut::PopOutput(int16_t* out_grain, size_t max_frames, bool& preview) {
#endif
    if (!out_grain || max_frames == 0u) return 0u;
    pthread_mutex_lock(&ring_mtx_);
    if (!speed_) {
#ifdef MARIACHII_AUDIO_HISTORY
        if (game_history_ && game_history_->Previewing()) {
            preview = true;
            const size_t count = game_history_->ReadPreview(out_grain, max_frames);
            pthread_mutex_unlock(&ring_mtx_);
            return count;
        }
#endif
        const size_t count = menu_ring_.Pop(out_grain, max_frames);
        pthread_mutex_unlock(&ring_mtx_);
        return count;
    }
    if (speed_ > 1) {
        auto advance = [&](RingChannel& ring) {
            const size_t n = std::min(ring.buffered, max_frames * speed_);
            ring.buffered -= n;
            ring.read_pos = (ring.read_pos + n) & (kRingFrames - 1);
        };
        advance(main_ring_);
        advance(aux_ring_);
        pthread_mutex_unlock(&ring_mtx_);
        std::memset(out_grain, 0, max_frames * kChannels * sizeof(int16_t));
        return max_frames;
    }
    const size_t main_n = main_ring_.buffered;
    const size_t aux_n = aux_ring_.buffered;
    size_t got = 0u;
    if (aux_n == 0u) {
        got = main_ring_.Pop(out_grain, max_frames);
    } else if (main_n == 0u) {
        got = aux_ring_.Pop(out_grain, max_frames);
    } else {
        const size_t got_main = main_ring_.Pop(out_grain, max_frames);
        int16_t aux_tmp[kGrainFrames * kChannels];
        size_t aux_done = 0u;
        const size_t aux_want = std::min(aux_n, max_frames);
        if (aux_want > got_main) {
            std::memset(out_grain + got_main * kChannels, 0,
                        (aux_want - got_main) * kChannels * sizeof(int16_t));
        }
        while (aux_done < aux_want) {
            const size_t chunk = std::min<size_t>(kGrainFrames, aux_want - aux_done);
            const size_t got_aux = aux_ring_.Pop(aux_tmp, chunk);
            if (got_aux == 0u) break;
            for (size_t i = 0; i < got_aux * kChannels; ++i) {
                const size_t dst = aux_done * kChannels + i;
                const int32_t sum = static_cast<int32_t>(out_grain[dst]) + static_cast<int32_t>(aux_tmp[i]);
                out_grain[dst] = static_cast<int16_t>(std::clamp(sum, -32768, 32767));
            }
            aux_done += got_aux;
        }
        got = std::max(got_main, aux_done);
    }
    pthread_mutex_unlock(&ring_mtx_);
    return got;
}

void* Ps5AudioOut::ThreadEntry(void* arg) {
    static_cast<Ps5AudioOut*>(arg)->ThreadLoop();
    return nullptr;
}

void Ps5AudioOut::ThreadLoop() {
#ifdef MARIACHII_HOST_BUILD
    // 256 frames @ 48000 Hz = 5.333 ms per grain (matches PS5 sceAudioOutOutput hardware pacing).
    const struct timespec grain_ts{0, 5333333};
#else
    uint64_t audio_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_audio_mask), sched::kAudioCpuMask);
    (void)scePthreadSetaffinity(pthread_self(), audio_mask); // Dedicated off CPU 5 and off solo CPU 12
    (void)scePthreadSetprio(pthread_self(), sched::kPrioAudio); // Above guest (600) so audio never starves; below GPU (384)
#endif
    int16_t grain[kGrainFrames * kChannels]{};
    constexpr int kFadeFrames = 96;
    constexpr int kUnderrunRampFrames = 32;
    int16_t previous[kChannels]{};
    unsigned old_speed = 1;
    bool prev_underrun = false;
    while (!stop_.load(std::memory_order_acquire)) {
#ifdef MARIACHII_HOST_BUILD
        if (!host_sink_) nanosleep(&grain_ts, nullptr);
        if (stop_.load(std::memory_order_acquire)) break;
#else
        const uint64_t want_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_audio_mask), sched::kAudioCpuMask);
        if (want_mask != audio_mask) {
            audio_mask = want_mask;
            (void)scePthreadSetaffinity(pthread_self(), audio_mask);
        }
#endif
        pthread_mutex_lock(&pump_mtx_);
        ApplyPlaybackLocked(true);
        const unsigned speed = speed_;
#ifdef MARIACHII_AUDIO_HISTORY
        bool preview = false;
        const size_t got = PopOutput(grain, kGrainFrames, preview);
        // Preview already has guest gain. Never mix a menu transition into it.
        if (preview) old_speed = speed;
#else
        const size_t got = PopMixedGrain(grain, kGrainFrames);
#endif

        if (got < kGrainFrames) {
            std::memset(grain + got * kChannels, 0, (kGrainFrames - got) * kChannels * sizeof(int16_t));
            if (speed == 1 && frames_pushed_.load(std::memory_order_relaxed) > 0) {
                underrun_grains_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const float vol = speed ? master_vol_.load(std::memory_order_relaxed) : 1.f;
        if (vol < 0.999f && got > 0) {
            for (size_t i = 0; i < got * kChannels; ++i) {
                grain[i] = static_cast<int16_t>(static_cast<float>(grain[i]) * vol);
            }
        }
        const bool silent = silent_step_.load(std::memory_order_acquire);
#ifdef MARIACHII_AUDIO_HISTORY
        // Record the guest mix, including genuine underruns, before the
        // device-only crossfade and mute. Ordinary steps collect nothing.
        if (silent && speed == 1 && capture_audio_.load(std::memory_order_acquire) && game_history_)
            game_history_->Append(grain);
#endif
        if (speed != old_speed) {
            for (int i = 0; i < kFadeFrames; ++i) {
                for (int c = 0; c < 2; ++c)
                    grain[2*i+c] = static_cast<int16_t>((grain[2*i+c]*i + previous[c]*(kFadeFrames-i)) / kFadeFrames);
            }
            old_speed = speed;
            prev_underrun = false;
        } else if (speed == 1) {
            const bool is_underrun = (got < kGrainFrames && frames_pushed_.load(std::memory_order_relaxed) > 0);
            if (prev_underrun && got > 0u) {
                // Smooth fade-in after an underrun gap to avoid hard-step DC clicks.
                const size_t ramp = std::min<size_t>(got, static_cast<size_t>(kUnderrunRampFrames));
                for (size_t i = 0; i < ramp; ++i) {
                    const int32_t num = static_cast<int32_t>(i + 1u);
                    const int32_t den = static_cast<int32_t>(ramp);
                    grain[2 * i] = static_cast<int16_t>((static_cast<int32_t>(grain[2 * i]) * num) / den);
                    grain[2 * i + 1] = static_cast<int16_t>((static_cast<int32_t>(grain[2 * i + 1]) * num) / den);
                }
            }
            if (is_underrun && got > 0u) {
                // Smooth fade-out at the tail of a partially filled grain into silence.
                const size_t ramp = std::min<size_t>(got, static_cast<size_t>(kUnderrunRampFrames));
                const size_t start = got - ramp;
                for (size_t i = 0; i < ramp; ++i) {
                    const int32_t num = static_cast<int32_t>(ramp - 1u - i);
                    const int32_t den = static_cast<int32_t>(ramp);
                    const size_t idx = start + i;
                    grain[2 * idx] = static_cast<int16_t>((static_cast<int32_t>(grain[2 * idx]) * num) / den);
                    grain[2 * idx + 1] = static_cast<int16_t>((static_cast<int32_t>(grain[2 * idx + 1]) * num) / den);
                }
            }
            prev_underrun = is_underrun;
        } else {
            prev_underrun = false;
        }
        if (silent) std::memset(grain, 0, sizeof(grain));
        std::memcpy(previous, grain + (kGrainFrames - 1) * kChannels, sizeof(previous));
#ifdef MARIACHII_AUDIO_HISTORY
        if (preview) std::memset(previous, 0, sizeof(previous));
#endif
#ifndef MARIACHII_HOST_BUILD
        if (sceAudioOutOutput(port_handle_, grain) < 0) {
            pthread_mutex_unlock(&pump_mtx_);
            running_.store(false, std::memory_order_release);
            break;
        }
#endif
        frames_output_.fetch_add(speed * kGrainFrames, std::memory_order_relaxed);
        if (speed && on_consumed_ != nullptr) on_consumed_(speed * kGrainFrames, on_consumed_user_);
        pthread_mutex_unlock(&pump_mtx_);
#ifdef MARIACHII_HOST_BUILD
        if (host_sink_) host_sink_(host_context_, grain, kGrainFrames);
#endif
    }
}

} // namespace mariachii::platform
