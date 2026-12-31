// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_audio.h"
#include "kernel/ipc_hle.h"
#include "audio/audren_mixer.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mariachii::kernel {
using namespace ipc_internal;

void IpcHle::OnAudioGrainConsumed(uint32_t stereo_frames) {
    // Autonomous 200 Hz DSP fallback: real Switch/Switch 2 hardware renders 240 samples every
    // 5.000 ms even when a title calls RequestUpdate at 50-60 Hz or hitches during streaming/shader
    // compiles. Wait at least 2 full grains (~10.6 ms) since the last guest RequestUpdate and
    // trigger only when the aux ring drops below 512 frames (< 2 grains), so standard 200 Hz
    // callers and deterministic D11 conformance probes never receive unrequested extra ticks.
    if (!vsync_stop_.load(std::memory_order_acquire) &&
        stereo_frames <= platform::Ps5AudioOut::kGrainFrames &&
        audren_started_.load(std::memory_order_acquire) &&
        audren_has_updated_.load(std::memory_order_acquire) &&
        fastmem_base_ != nullptr) {
        const uint32_t grains =
            audren_grains_since_update_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (grains >= 2u && audio_out_.AuxBufferedFrames() < 512u &&
            pthread_mutex_trylock(&audren_mtx_) == 0) {
            int16_t stereo_240[audio::AudrenMixer::kFrameSamples * 2u]{};
            for (uint32_t tick = 0u;
                 tick < 2u &&
                 !vsync_stop_.load(std::memory_order_acquire) &&
                 audren_started_.load(std::memory_order_acquire) &&
                 audren_has_updated_.load(std::memory_order_acquire) &&
                 audio_out_.AuxBufferedFrames() < 512u;
                 ++tick) {
                if (!audren_mixer_->RenderFrame(fastmem_base_, stereo_240)) break;
                if (pthread_mutex_trylock(&audsmx_mtx_) == 0) {
                    const size_t mix_n = std::min<size_t>(audsmx_mix_cnt_, audio::AudrenMixer::kFrameSamples);
                    for (size_t fi = 0; fi < mix_n; ++fi) {
                        const size_t rp = (audsmx_mix_r_ + fi) & (kAudSmxMixFrames - 1u);
                        const int32_t l = static_cast<int32_t>(stereo_240[fi * 2u]) +
                                          static_cast<int32_t>(audsmx_mix_ring_[rp * 2u]);
                        const int32_t r = static_cast<int32_t>(stereo_240[fi * 2u + 1u]) +
                                          static_cast<int32_t>(audsmx_mix_ring_[rp * 2u + 1u]);
                        stereo_240[fi * 2u] = static_cast<int16_t>(std::clamp(l, -32768, 32767));
                        stereo_240[fi * 2u + 1u] = static_cast<int16_t>(std::clamp(r, -32768, 32767));
                    }
                    audsmx_mix_r_ = (audsmx_mix_r_ + mix_n) & (kAudSmxMixFrames - 1u);
                    audsmx_mix_cnt_ -= mix_n;
                    pthread_mutex_unlock(&audsmx_mtx_);
                }
                audio_out_.PushAuxStereoS16(stereo_240, audio::AudrenMixer::kFrameSamples);
            }
            pthread_mutex_unlock(&audren_mtx_);
        }
    }

    if (signal_event_fn_) {
        // Pace IAudioRenderer at exact 200 Hz (240 frames = 5.000 ms @ 48 kHz) from the
        // real-time 256-frame hardware audio grain clock. Protect credit refill + event signal
        // with audren_pace_mtx_ so RequestUpdate can never clear a freshly signalled tick.
        const uint32_t sc = (audren_sample_count_ >= 160u && audren_sample_count_ <= 960u)
                                ? audren_sample_count_ : 240u;
        const uint32_t acc = audren_tick_acc_.fetch_add(stereo_frames, std::memory_order_acq_rel) + stereo_frames;
        if (acc >= sc) {
            const uint32_t ticks = acc / sc;
            audren_tick_acc_.fetch_sub(ticks * sc, std::memory_order_acq_rel);
            pthread_mutex_lock(&audren_pace_mtx_);
            const uint32_t cur_cr = audren_tick_credits_.load(std::memory_order_relaxed);
            const uint32_t next_cr = (cur_cr + ticks > 8u) ? 8u : (cur_cr + ticks);
            audren_tick_credits_.store(next_cr, std::memory_order_release);
            const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
            if (aev != 0u) signal_event_fn_(signal_event_ctx_, aev);
            pthread_mutex_unlock(&audren_pace_mtx_);
        }
    }
    PumpAudOut(stereo_frames);
    PumpAudSmxStreams(stereo_frames);
}

void IpcHle::PumpAudOut(uint32_t stereo_frames) {
    if (stereo_frames == 0u) return;
    uint32_t events_to_signal[16]{};
    uint32_t event_cnt = 0u;
    int32_t mix_acc[2048 * 2];
    int16_t mix_out[2048 * 2];
    const size_t mix_cap = (stereo_frames < 2048u) ? static_cast<size_t>(stereo_frames) : 2048u;
    bool any_audio = false;
    std::memset(mix_acc, 0, mix_cap * 2u * sizeof(int32_t));

    pthread_mutex_lock(&audout_mtx_);
    for (auto& kv : audout_sessions_) {
        auto& sess = *kv.second;
        bool released_any = false;
        if (sess.state == 0u) {
            auto promote = [&]() {
                while (sess.registered.size() < 4u && !sess.appended.empty()) {
                    sess.registered.push_back(sess.appended.front());
                    sess.appended.pop_front();
                }
            };
            promote();
            size_t rem = stereo_frames;
            size_t out_pos = 0u;
            while (rem > 0u && !sess.registered.empty()) {
                auto& cur = sess.registered.front();
                if (cur.frames_total <= cur.frames_consumed) {
                    sess.released.push_back(cur.client_ptr);
                    sess.registered.pop_front();
                    released_any = true;
                    promote();
                    continue;
                }
                const size_t left = cur.frames_total - cur.frames_consumed;
                const size_t take = (rem < left) ? rem : left;
                const size_t mix_take = (out_pos < mix_cap)
                                            ? ((take < mix_cap - out_pos) ? take : (mix_cap - out_pos))
                                            : 0u;
                if (mix_take > 0u && fastmem_base_ != nullptr && cur.samples_va >= 0x100000ull &&
                    cur.data_sz >= 4u && cur.data_sz <= 0x1000000ull &&
                    cur.samples_va + cur.data_sz <= 0x3F80000000ull) {
                    const size_t stride_s = (cur.channels == 6u) ? 6u : 2u;
                    const size_t avail_frames = static_cast<size_t>(cur.data_sz / (stride_s * 2u));
                    const size_t readable = (cur.frames_consumed < avail_frames)
                                                ? std::min(mix_take, avail_frames - cur.frames_consumed)
                                                : 0u;
                    if (readable > 0u) {
                        const auto* src = reinterpret_cast<const int16_t*>(fastmem_base_ + cur.samples_va);
                        if (cur.channels == 6u) {
                            for (size_t i = 0u; i < readable; ++i) {
                                const int16_t* f = src + (cur.frames_consumed + i) * 6u;
                                const int32_t c_mix = (static_cast<int32_t>(f[2]) * 724) >> 10;
                                const int32_t lfe_mix = static_cast<int32_t>(f[3]) >> 1;
                                mix_acc[(out_pos + i) * 2u] +=
                                    static_cast<int32_t>(f[0]) + c_mix + lfe_mix +
                                    ((static_cast<int32_t>(f[4]) * 724) >> 10);
                                mix_acc[(out_pos + i) * 2u + 1u] +=
                                    static_cast<int32_t>(f[1]) + c_mix + lfe_mix +
                                    ((static_cast<int32_t>(f[5]) * 724) >> 10);
                            }
                        } else {
                            for (size_t i = 0u; i < readable; ++i) {
                                const int16_t* f = src + (cur.frames_consumed + i) * 2u;
                                mix_acc[(out_pos + i) * 2u] += static_cast<int32_t>(f[0]);
                                mix_acc[(out_pos + i) * 2u + 1u] += static_cast<int32_t>(f[1]);
                            }
                        }
                        any_audio = true;
                    }
                }
                cur.frames_consumed += take;
                sess.played_samples += take;
                out_pos += take;
                rem -= take;
                if (cur.frames_consumed >= cur.frames_total) {
                    sess.released.push_back(cur.client_ptr);
                    sess.registered.pop_front();
                    released_any = true;
                    promote();
                }
            }
        }
        if ((released_any || !sess.released.empty()) && sess.event_handle != 0u && event_cnt < 16u) {
            events_to_signal[event_cnt++] = sess.event_handle;
        }
    }
    if (any_audio) {
        for (size_t i = 0u; i < mix_cap * 2u; ++i) {
            int32_t v = mix_acc[i];
            if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
            mix_out[i] = static_cast<int16_t>(v);
        }
        audio_out_.PushStereoS16(mix_out, mix_cap);
    }
    pthread_mutex_unlock(&audout_mtx_);
    if (signal_event_fn_) {
        for (uint32_t i = 0u; i < event_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, events_to_signal[i]);
        }
    }
}


void IpcHle::PumpAudSmxStreams(uint32_t stereo_frames, EventSignalFn signal) {
    if (!fastmem_base_) return;
    if (pthread_mutex_trylock(&audsmx_mtx_) != 0) return;
    if (audsmx_streams_.empty()) {
        pthread_mutex_unlock(&audsmx_mtx_);
        return;
    }
    constexpr uint64_t kReadOff = 0x44u;
    constexpr uint64_t kWriteOff = 0x1004u;
    constexpr uint64_t kPayloadOff = 0x1040u;
    constexpr uint32_t kMaxBlockFrames = 1024u;
    const bool audren_active = (audren_event_handle_.load(std::memory_order_acquire) != 0u);
    uint32_t want_frames = (stereo_frames > 0u) ? stereo_frames : 256u;
    if (!audren_active && audio_out_.BufferedFrames() < 512u) {
        // Maintain a ~10-16 ms (512-768 frame) ring cushion above the 256-frame PS5 grain so
        // audsmx:u never inserts 16-sample zero-gaps or drifts below 48 kHz real-time.
        want_frames = want_frames * 2u;
    }
    if (want_frames > kMaxBlockFrames) want_frames = kMaxBlockFrames;
    uint32_t sig_evs[32]{};
    uint32_t sig_cnt = 0;
    auto push_sig = [&](uint32_t ev) {
        if (ev != 0u && sig_cnt < 32u) sig_evs[sig_cnt++] = ev;
    };
    int16_t direct_stereo[kMaxBlockFrames * 2u]{};
    uint32_t direct_frames = 0;

    for (auto& kv : audsmx_streams_) {
        auto& s = *kv.second;
        if (!s.open || s.faulted || s.slots == 0u || s.buffer == 0u) continue;
        ++s.ticks;
        auto* rptr = reinterpret_cast<uint32_t*>(fastmem_base_ + s.buffer + kReadOff);
        auto* wptr = reinterpret_cast<uint32_t*>(fastmem_base_ + s.buffer + kWriteOff);
        uint32_t r = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
        uint32_t w = __atomic_load_n(wptr, __ATOMIC_ACQUIRE);
        if ((s.input_stream ? w : r) != s.consumer || r >= s.slots || w >= s.slots) {
            s.faulted = true;
            s.engaged = false;
            push_sig(s.state_event);
            continue;
        }
        uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + s.slots - r) % s.slots);
        if (!s.engaged) {
            const uint32_t avail = s.input_stream ? filled : (s.slots - 1u - filled);
            if (s.data_mode == 2u && avail >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
            continue;
        }
        if (s.input_stream) {
            const uint32_t avail = std::min(s.slots - 1u - filled, want_frames);
            if (avail > 0u) {
                const uint32_t first = std::min(avail, s.slots - w);
                const uint32_t second = avail - first;
                std::memset(fastmem_base_ + s.buffer + kPayloadOff + static_cast<uint64_t>(w) * s.frame_bytes,
                            0, static_cast<size_t>(first) * s.frame_bytes);
                if (second > 0u) {
                    std::memset(fastmem_base_ + s.buffer + kPayloadOff,
                                0, static_cast<size_t>(second) * s.frame_bytes);
                }
                const uint32_t next = (w + avail) % s.slots;
                if (__atomic_compare_exchange_n(wptr, &w, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    s.consumer = next;
                    s.copied_frames += avail;
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), s.buffer + kWriteOff, 4u);
                    filled = static_cast<uint32_t>((static_cast<uint64_t>(next) + s.slots - r) % s.slots);
                }
            }
            if (s.data_mode == 2u && filled >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
            continue;
        }
        // Output stream: consume exact host AudioOut grain size (plus low-water cushion) so
        // 48 kHz audsmx:u streams match PS5 256-frame grains with zero underruns.
        const uint32_t taken = std::min(filled, want_frames);
        if (taken > 0u) {
            int16_t pcm_lr[kMaxBlockFrames * 2u]{};
            const uint8_t* payload = fastmem_base_ + s.buffer + kPayloadOff;
            const float gain = s.gain;
            for (uint32_t f = 0; f < taken; ++f) {
                const uint32_t idx = (r + f) % s.slots;
                const uint8_t* src = payload + static_cast<uint64_t>(idx) * s.frame_bytes;
                float chv[6]{};
                for (uint32_t c = 0; c < s.channels && c < 6u; ++c) {
                    if (s.sample_type == 2u) {
                        int16_t v = 0;
                        std::memcpy(&v, src + c * 2u, 2u);
                        chv[c] = static_cast<float>(v) / 32768.0f;
                    } else {
                        float v = 0.0f;
                        std::memcpy(&v, src + c * 4u, 4u);
                        chv[c] = std::isfinite(v) ? v : 0.0f;
                    }
                }
                float l = chv[0];
                float rv = (s.channels > 1u) ? chv[1] : chv[0];
                if (s.channels == 6u) {
                    l += 0.70710678f * chv[2] + 0.5f * chv[4];
                    rv += 0.70710678f * chv[2] + 0.5f * chv[5];
                }
                const int32_t ls = static_cast<int32_t>(std::clamp(l * gain, -1.0f, 1.0f) * 32767.0f);
                const int32_t rs = static_cast<int32_t>(std::clamp(rv * gain, -1.0f, 1.0f) * 32767.0f);
                pcm_lr[f * 2u] = static_cast<int16_t>(std::clamp(ls, -32768, 32767));
                pcm_lr[f * 2u + 1u] = static_cast<int16_t>(std::clamp(rs, -32768, 32767));
            }
            const uint32_t next = (r + taken) % s.slots;
            if (!__atomic_compare_exchange_n(rptr, &r, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                s.faulted = true;
                s.engaged = false;
                push_sig(s.state_event);
                continue;
            }
            s.consumer = next;
            s.copied_frames += taken;
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), s.buffer + kReadOff, 4u);
            filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + s.slots - next) % s.slots);
            if (audren_active) {
                for (uint32_t f = 0; f < taken; ++f) {
                    if (audsmx_mix_cnt_ >= kAudSmxMixFrames) {
                        audsmx_mix_r_ = (audsmx_mix_r_ + 1u) & (kAudSmxMixFrames - 1u);
                        --audsmx_mix_cnt_;
                    }
                    const size_t wp = audsmx_mix_w_;
                    audsmx_mix_ring_[wp * 2u] = pcm_lr[f * 2u];
                    audsmx_mix_ring_[wp * 2u + 1u] = pcm_lr[f * 2u + 1u];
                    audsmx_mix_w_ = (wp + 1u) & (kAudSmxMixFrames - 1u);
                    ++audsmx_mix_cnt_;
                }
            } else {
                for (uint32_t f = 0; f < taken; ++f) {
                    const int32_t l = static_cast<int32_t>(direct_stereo[f * 2u]) + static_cast<int32_t>(pcm_lr[f * 2u]);
                    const int32_t rv = static_cast<int32_t>(direct_stereo[f * 2u + 1u]) + static_cast<int32_t>(pcm_lr[f * 2u + 1u]);
                    direct_stereo[f * 2u] = static_cast<int16_t>(std::clamp(l, -32768, 32767));
                    direct_stereo[f * 2u + 1u] = static_cast<int16_t>(std::clamp(rv, -32768, 32767));
                }
                if (taken > direct_frames) direct_frames = taken;
            }
        }
        const uint32_t avail = s.slots - 1u - filled;
        if (s.data_mode == 2u && avail >= static_cast<uint32_t>(s.threshold)) push_sig(s.data_event);
    }
    pthread_mutex_unlock(&audsmx_mtx_);
    if (!audren_active && direct_frames > 0u) {
        audio_out_.PushStereoS16(direct_stereo, direct_frames);
    }
    if (!signal) signal = signal_event_fn_;
    if (signal) {
        for (uint32_t i = 0; i < sig_cnt; ++i) {
            signal(signal_event_ctx_, sig_evs[i]);
        }
    }
}


uint64_t IpcHle::HandleAudRenRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                     uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                                     const uint32_t* args, bool is_domain) {
        static int s_aud_log = 0;
        if (s_aud_log < 30) {
            ++s_aud_log;
            platform::Log("aud: svc=%s(0x%x dom=%d) cmd=%u args=[0x%x 0x%x]",
                          handle_name_[slot], session_handle, is_domain ? 1 : 0, cmd_id, args[0], args[1]);
        }
        if (std::strcmp(handle_name_[slot], "aud:u") == 0) {
            // Switch 2 INx2AudioUserClient: cmd 0=In, 1=Out, 2=Renderer manager
            const ServiceKind sub_kind = (cmd_id == 1) ? ServiceKind::AudOut : ServiceKind::AudRen;
            if (is_domain) {
                ReplyDomainObj(tls, DomainObjKind::Generic);
            } else {
                const uint32_t sub_h = AllocHandle(sub_kind);
                if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], (cmd_id == 1) ? "audout:u" : "audren:u", 9);
                WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "audren:u") == 0) {
            if (cmd_id == 0 || cmd_id == 2 || cmd_id == 3 || cmd_id == 4) {
                if (cmd_id == 0 || cmd_id == 3) {
                    const uint32_t sr = args[0];
                    const uint32_t sc = args[1];
                    const uint32_t mb = args[2];
                    if (sr >= 8000u && sr <= 192000u) audren_sample_rate_ = sr;
                    if (sc >= 32u && sc <= 2048u) audren_sample_count_ = sc;
                    if (mb >= 1u && mb <= 256u) audren_mix_buffer_count_ = mb;
                    static int s_audren_open_log = 0;
                    if (s_audren_open_log < 8) {
                        ++s_audren_open_log;
                        const uint32_t tmem_h = GetCmifCopyHandle(tls, 0);
                        uint64_t tmem_va = 0u, tmem_sz = 0u;
                        if (tmem_h != 0u && tmem_lookup_fn_) {
                            tmem_lookup_fn_(tmem_lookup_ctx_, tmem_h, &tmem_va, &tmem_sz);
                        }
                        if (tmem_sz == 0u && sfci_pos + 4u + 16u <= 64u) {
                            tmem_sz = static_cast<uint64_t>(args[14]) |
                                      (static_cast<uint64_t>(args[15]) << 32);
                        }
                        platform::Log("audren: OpenAudioRenderer(tmem=0x%x va=0x%llx sz=0x%llx)",
                                      tmem_h, static_cast<unsigned long long>(tmem_va),
                                      static_cast<unsigned long long>(tmem_sz));
                    }
                    audren_started_.store(false, std::memory_order_release);
                    audren_has_updated_.store(false, std::memory_order_release);
                    audren_grains_since_update_.store(0u, std::memory_order_release);
                    pthread_mutex_lock(&audren_mtx_);
                    audren_mixer_->SetStarted(false);
                    audio_out_.ClearAux();
                    pthread_mutex_unlock(&audren_mtx_);
                }
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::Generic);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudRen);
                    const char* sub_name = (cmd_id == 2 || cmd_id == 4) ? "auddev:s" : "audren:s";
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], sub_name, 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            if (cmd_id == 1) { // GetWorkBufferSize(AudioRendererParameterInternal)
                AudioRendererParameterInternal ap{};
                if (sfci_pos + 4u + 13u <= 64u) {
                    std::memcpy(static_cast<void*>(&ap), args, sizeof(ap));
                } else {
                    ap.sample_rate = audren_sample_rate_;
                    ap.sample_count = audren_sample_count_;
                    ap.mixes = audren_mix_buffer_count_;
                }
                const uint64_t wb_sz = ComputeAudioRendererWorkBufferSize(ap);
                static int s_audren_gwb_log = 0;
                if (s_audren_gwb_log < 8) {
                    ++s_audren_gwb_log;
                    platform::Log(
                        "audren: GetWorkBufferSize(rev=0x%x sr=%u sc=%u mix=%u sub=%u v=%u sk=%u eff=%u pf=%u vd=%u si=%u sd=%d ext=%u) -> 0x%llx",
                        ap.revision, ap.sample_rate, ap.sample_count, ap.mixes, ap.sub_mixes,
                        ap.voices, ap.sinks, ap.effects, ap.perf_frames,
                        static_cast<unsigned>(ap.voice_drop_enabled), ap.splitter_infos,
                        ap.splitter_destinations, ap.external_context_size,
                        static_cast<unsigned long long>(wb_sz));
                }
                const uint32_t sz[2] = {
                    static_cast<uint32_t>(wb_sz & 0xFFFFFFFFull),
                    static_cast<uint32_t>(wb_sz >> 32),
                };
                WriteCmifResponse(tls, kResultSuccess, 0, sz, 2, is_domain);
                return kResultSuccess;
            }
        }
        if (std::strcmp(handle_name_[slot], "auddev:s") == 0) {
            if (cmd_id == 0 || cmd_id == 3 || cmd_id == 6 || cmd_id == 10 || cmd_id == 13 || cmd_id == 14) {
                // ListAudioDeviceName{,Auto} (0,6,14) -> "AudioTvOutput" + out_count=1
                // GetActiveAudio{,Output}DeviceName{,Auto} (3,10,13) -> "AudioTvOutput"
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (fastmem_base_ != nullptr && dst_addr != 0 && dst_sz >= 0x100u &&
                    dst_sz <= memory::kFastmemSize && dst_addr <= memory::kFastmemSize - dst_sz) {
                    std::memset(fastmem_base_ + dst_addr, 0, static_cast<size_t>(dst_sz));
                    std::memcpy(fastmem_base_ + dst_addr, "AudioTvOutput", 14);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, static_cast<size_t>(dst_sz));
                }
                if (cmd_id == 0 || cmd_id == 6 || cmd_id == 14) {
                    const uint32_t one[2] = {1u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, one, 2, is_domain);
                } else {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                }
                return kResultSuccess;
            }
            if (cmd_id == 4 || cmd_id == 11 || cmd_id == 12) {
                // QueryAudioDeviceSystemEvent / InputEvent / OutputEvent -> dedicated event (never collide with 0x50000!)
                if (auddev_event_handle_ == 0u) {
                    auddev_event_handle_ = next_event_handle_++;
                    TagEventName(auddev_event_handle_, "auddev");
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, auddev_event_handle_);
                } else if (cmd_id == 4 && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, auddev_event_handle_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddev_event_handle_);
                return kResultSuccess;
            }
            if (cmd_id == 15 || cmd_id == 17) {
                // AcquireAudioInputDeviceNotification / AcquireAudioOutputDeviceNotification (FW 17.0.0+)
                if (auddev_notif_event_handle_ == 0u) {
                    auddev_notif_event_handle_ = next_event_handle_++;
                    TagEventName(auddev_notif_event_handle_, "auddev:notif");
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddev_notif_event_handle_);
                return kResultSuccess;
            }
            if (cmd_id == 5) { // GetActiveChannelCount -> 2
                const uint32_t ch[2] = {2u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, ch, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 8) { // GetAudioDeviceOutputVolume{,Auto} -> 1.0f
                const uint32_t vol[2] = {0x3f800000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, vol, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1 || cmd_id == 7 || cmd_id == 16 || cmd_id == 18 || cmd_id == 19) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
            return kResultSuccess;
        }
        // IAudioRenderer session (audren:s)
        if (cmd_id == 0) { // GetSampleRate
            const uint32_t v[2] = {audren_sample_rate_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // GetSampleCount
            const uint32_t v[2] = {audren_sample_count_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetMixBufferCount
            const uint32_t v[2] = {audren_mix_buffer_count_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetState: 0=Started, 1=Stopped
            const uint32_t v[2] = {audren_started_.load(std::memory_order_acquire) ? 0u : 1u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4 || cmd_id == 10) { // RequestUpdate / RequestUpdateAuto
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t x_start = dw;
            const uint32_t a_start = x_start + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
            if (num_a > 0) {
                const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if ((a_addr == 0 || a_sz == 0) && num_x > 0) {
                const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                a_sz = (w0 >> 16) & 0xFFFFu;
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            }
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if ((b_addr == 0 || b_sz == 0) && num_c > 0) {
                const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                b_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                b_sz = (w1 >> 16) & 0xFFFFu;
            }
            int16_t stereo_240[audio::AudrenMixer::kFrameSamples * 2u]{};
            audio::AudrenMixer::UpdateStats astats{};
            const bool live_audio = audio_out_.IsRunning();
            const size_t lat_ms = std::min<size_t>(HOT_PARAM(hle_audio_latency_ms), 1000u);
            const size_t target_buf = std::clamp<size_t>((lat_ms * 48u) / 2u, 1440u, 2880u);
            bool updated = false;
            bool rendered = false;
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            if (fastmem_base_ != nullptr && b_addr != 0u && b_sz >= 0x40u) {
                audio::AudrenMixer::UpdateContext uctx{};
                if (audren_mixer_->ApplyUpdateInput(fastmem_base_, a_addr, a_sz, uctx)) {
                    uint32_t sink_pre_pos[audio::AudrenMixer::kMaxSinks]{};
                    const size_t buf_before = live_audio ? audio_out_.AuxBufferedFrames() : 0u;
                    const bool do_render = !live_audio || (buf_before < target_buf);
                    if (do_render && audren_mixer_->RenderFrame(fastmem_base_, stereo_240, &astats,
                                                                sink_pre_pos, audio::AudrenMixer::kMaxSinks)) {
                        rendered = true;
                        // Blend any concurrently pumped audsmx:u output frames into the audren grain.
                        if (pthread_mutex_trylock(&audsmx_mtx_) == 0) {
                            const size_t mix_n = std::min<size_t>(audsmx_mix_cnt_, audio::AudrenMixer::kFrameSamples);
                            for (size_t fi = 0; fi < mix_n; ++fi) {
                                const size_t rp = (audsmx_mix_r_ + fi) & (kAudSmxMixFrames - 1u);
                                const int32_t l = static_cast<int32_t>(stereo_240[fi * 2u]) +
                                                  static_cast<int32_t>(audsmx_mix_ring_[rp * 2u]);
                                const int32_t r = static_cast<int32_t>(stereo_240[fi * 2u + 1u]) +
                                                  static_cast<int32_t>(audsmx_mix_ring_[rp * 2u + 1u]);
                                stereo_240[fi * 2u] = static_cast<int16_t>(std::clamp(l, -32768, 32767));
                                stereo_240[fi * 2u + 1u] = static_cast<int16_t>(std::clamp(r, -32768, 32767));
                            }
                            audsmx_mix_r_ = (audsmx_mix_r_ + mix_n) & (kAudSmxMixFrames - 1u);
                            audsmx_mix_cnt_ -= mix_n;
                            pthread_mutex_unlock(&audsmx_mtx_);
                        }
                        audio_out_.PushAuxStereoS16(stereo_240, audio::AudrenMixer::kFrameSamples);
                    }
                    updated = audren_mixer_->WriteUpdateOutput(fastmem_base_, a_addr, a_sz, b_addr, b_sz, uctx,
                                                               rendered ? sink_pre_pos : nullptr,
                                                               audio::AudrenMixer::kMaxSinks);
                    astats.mem_pools = uctx.mem_pools;
                    astats.effects = uctx.effects;
                    astats.sinks = uctx.sinks;
                    if (updated) {
                        audren_has_updated_.store(true, std::memory_order_release);
                        audren_grains_since_update_.store(0u, std::memory_order_release);
                    }
                }
            }
            pthread_mutex_unlock(&audren_mtx_);
            if (updated) {
                const size_t buf_now = audio_out_.AuxBufferedFrames();
                pthread_mutex_lock(&audren_pace_mtx_);
                const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
                if (live_audio) {
                    uint32_t rem_cr = audren_tick_credits_.load(std::memory_order_relaxed);
                    if (rem_cr > 0u) {
                        --rem_cr;
                        audren_tick_credits_.store(rem_cr, std::memory_order_release);
                    }
                    if (rem_cr > 0u && buf_now < target_buf) {
                        if (aev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, aev);
                    } else if (aev != 0u && clear_event_fn_) {
                        clear_event_fn_(signal_event_ctx_, aev);
                    }
                } else if (aev != 0u && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, aev);
                }
                pthread_mutex_unlock(&audren_pace_mtx_);
                if (rendered && (astats.frames_elapsed == 1u || (astats.frames_elapsed % 1000u) == 0u)) {
                    platform::Log("audren: tick #%llu voices=%u/%u(adpcm=%u pcm=%u) mp=%u eff=%u sinks=%u peak=%u | buf=%zu out=%llu underruns=%llu hwopus=%llu",
                                  static_cast<unsigned long long>(astats.frames_elapsed),
                                  astats.active_voices, astats.total_voices,
                                  astats.adpcm_voices, astats.pcm_voices,
                                  astats.mem_pools, astats.effects, astats.sinks, astats.peak_abs_s16,
                                  buf_now,
                                  static_cast<unsigned long long>(audio_out_.TotalFramesOutput()),
                                  static_cast<unsigned long long>(audio_out_.UnderrunGrains()),
                                  static_cast<unsigned long long>(hwopus_pool_->TotalPacketsDecoded()));
                }
            }
            pthread_mutex_lock(&ipc_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // Start
            audren_started_.store(true, std::memory_order_release);
            audren_grains_since_update_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            audren_mixer_->SetStarted(true);
            pthread_mutex_unlock(&audren_mtx_);
            pthread_mutex_lock(&audren_pace_mtx_);
            audren_tick_acc_.store(0u, std::memory_order_release);
            audren_tick_credits_.store(4u, std::memory_order_release);
            const uint32_t aev = audren_event_handle_.load(std::memory_order_acquire);
            if (aev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, aev);
            pthread_mutex_unlock(&audren_pace_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 6) { // Stop
            audren_started_.store(false, std::memory_order_release);
            audren_grains_since_update_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&ipc_mtx_);
            pthread_mutex_lock(&audren_mtx_);
            audren_mixer_->SetStarted(false);
            pthread_mutex_unlock(&audren_mtx_);
            pthread_mutex_lock(&ipc_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // QuerySystemEvent -> 200Hz hardware-paced audio event
            uint32_t ev = audren_event_handle_.load(std::memory_order_acquire);
            if (ev == 0u) {
                ev = next_event_handle_++;
                audren_event_handle_.store(ev, std::memory_order_release);
            }
            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
            return kResultSuccess;
        }
        if (cmd_id == 8) { // SetRenderingTimeLimit
            const uint32_t lim = args[0];
            if (lim > 0u && lim <= 100u) audren_time_limit_ = lim;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 9) { // GetRenderingTimeLimit
            const uint32_t v[2] = {audren_time_limit_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 12) { // SetVoiceDropParameter
            audren_voice_drop_param_ = args[0];
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 13) { // GetVoiceDropParameter
            const uint32_t v[2] = {audren_voice_drop_param_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, v, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 14) { // SetAsyncMemoryPoolControlEnabled (FW 23+)
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero_cfg[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero_cfg, 2, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleAudDmgRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                     const uint32_t* args, bool is_domain, DomainObjKind dom_kind) {
        constexpr uint64_t kAudResNotFound = 153u | (1u << 9);
        constexpr uint64_t kAudResOpFailed = 153u | (2u << 9);
        constexpr uint64_t kAudResNotSupported = 153u | (513u << 9);
        const bool is_mgr = is_domain ? (dom_kind == DomainObjKind::AudDmgMgr)
                                      : (std::strcmp(handle_name_[slot], "auddmg:m") == 0);
        if (!is_mgr) {
            if (cmd_id == 0) { // OpenVirtualDeviceManager
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::AudDmgMgr);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudDmg);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "auddmg:m", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        auto copy_dev_name = [](uint8_t* dst, const char* s) {
            const size_t n = std::min<size_t>(std::strlen(s), 0xFFu);
            std::memcpy(dst, s, n);
            dst[n] = '\0';
        };
        if (cmd_id == 0) { // ListVirtualOutputDevices(u32 functionality)
            const uint32_t func = args[0];
            uint64_t out_va = 0, out_sz = 0;
            uint32_t cnt = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz >= 0x100u &&
                out_va + 0x100u <= memory::kFastmemSize) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                copy_dev_name(fastmem_base_ + out_va, (func == 2u) ? "AudioVirtualInput0" : "AudioVirtualOutput0");
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
                cnt = 1u;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 100) { // GetDefaultVirtualOutputDevice(u32 functionality)
            const uint32_t func = args[0];
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz > 0 &&
                out_va + out_sz <= memory::kFastmemSize) {
                const size_t n = std::min<size_t>(static_cast<size_t>(out_sz), 0x100u);
                std::memset(fastmem_base_ + out_va, 0, n);
                const char* nm = (func == 2u) ? "AudioVirtualInput0" : "AudioVirtualOutput0";
                const size_t cn = std::min<size_t>(std::strlen(nm), n > 0 ? n - 1u : 0u);
                std::memcpy(fastmem_base_ + out_va, nm, cn);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 300) { // IsVirtualOutputDeviceStreamFormatSupported(u32 type, u32 ch, u32 rate, u32 func)
            const uint32_t stype = args[0];
            const uint32_t ch = args[1];
            const uint32_t rate = args[2];
            const uint32_t func = args[3];
            const bool fmt_ok = (stype == 2u || stype == 5u) && rate == 48000u;
            const bool supported = fmt_ok && ((func == 2u && (ch == 1u || ch == 2u)) ||
                                              (func == 1u && (ch == 2u || ch == 6u)));
            WriteCmifResponse(tls, supported ? kResultSuccess : kAudResNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 401) { // GetVirtualOutputDeviceProperties(u32 functionality)
            const uint32_t func = args[0];
            const bool input = (func == 2u);
            uint8_t block[0x228]{};
            uint64_t in_va = 0, in_sz = 0;
            if (GetCmifSendBuffer(tls, 0, &in_va, &in_sz) && in_sz > 0 &&
                in_va + in_sz <= memory::kFastmemSize) {
                const size_t cn = std::min<size_t>(static_cast<size_t>(in_sz), 0xFFu);
                std::memcpy(block, fastmem_base_ + in_va, cn);
            }
            if (block[0] == 0) {
                copy_dev_name(block, input ? "AudioVirtualInput0" : "AudioVirtualOutput0");
            }
            auto put32 = [&](size_t off, uint32_t v) { std::memcpy(block + off, &v, 4u); };
            put32(0x100u, 3u);
            put32(0x104u, 2u);
            put32(0x108u, 2u); // matches auddev:s GetActiveChannelCount -> 2
            put32(0x10cu, 48000u);
            copy_dev_name(block + 0x110u, input ? "AudioBuiltInMicrophone" : "AudioTvOutput");
            const uint64_t latency_ns = 10'000'000ull;
            std::memcpy(block + 0x218u, &latency_ns, 8u);
            put32(0x220u, input ? 2u : 1u); // nonzero device id required by CreateStream
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && out_sz > 0 &&
                out_va + out_sz <= memory::kFastmemSize) {
                const size_t n = std::min<size_t>(static_cast<size_t>(out_sz), sizeof(block));
                std::memcpy(fastmem_base_ + out_va, block, n);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, n);
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 500) { // AcquireStateChangeEvent
            if (auddmg_state_ev_ == 0u) auddmg_state_ev_ = next_event_handle_++;
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, auddmg_state_ev_);
            return kResultSuccess;
        }
        if (cmd_id == 700 || cmd_id == 800) { // AttachStream(id, func) / DetachStream(id)
            const uint32_t sid = args[0];
            const uint32_t func = args[1];
            uint64_t res = kResultSuccess;
            uint32_t sig_ev = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            auto it = audsmx_streams_.find(sid);
            if (it == audsmx_streams_.end()) {
                res = kAudResNotFound;
            } else {
                auto& s = *it->second;
                if (cmd_id == 700 && func != (s.input_stream ? 2u : 1u)) {
                    res = kAudResNotSupported;
                } else if (!s.open || s.faulted) {
                    res = kAudResOpFailed;
                } else {
                    const bool want = (cmd_id == 700);
                    if (s.engaged != want) {
                        s.engaged = want;
                        sig_ev = s.state_event;
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_ev);
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleAudSmxRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                     uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                     bool is_domain, DomainObjKind dom_kind) {
        constexpr uint64_t kAudResNotFound = 153u | (1u << 9);
        constexpr uint64_t kAudResOpFailed = 153u | (2u << 9);
        constexpr uint64_t kAudResInsuffBuf = 153u | (4u << 9);
        constexpr uint64_t kAudResInvalidAddr = 153u | (42u << 9);
        constexpr uint64_t kAudResNotSupported = 153u | (513u << 9);
        constexpr uint64_t kAudResInvalidArg = 153u | (900u << 9);
        constexpr uint64_t kReadOff = 0x44u;
        constexpr uint64_t kWriteOff = 0x1004u;
        constexpr uint64_t kPayloadOff = 0x1040u;

        const bool is_root = is_domain ? (dom_kind == DomainObjKind::Root)
                                       : (std::strcmp(handle_name_[slot], "audsmx:u") == 0);
        const bool is_sess = is_domain ? (dom_kind == DomainObjKind::AudSmxSession)
                                       : (std::strcmp(handle_name_[slot], "audsmx:s") == 0);
        if (is_root) {
            if (cmd_id == 0) { // OpenUserSession
                if (is_domain) {
                    ReplyDomainObj(tls, DomainObjKind::AudSmxSession);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudSmx);
                    if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "audsmx:s", 9);
                    WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                }
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (is_sess) {
            if (cmd_id == 1) { // CreateStream(u32 device, u32 flags, u64 aruid, u64 buffer, u64 size)
                const uint32_t device = args[0];
                const uint32_t flags = args[1];
                const uint64_t buf = static_cast<uint64_t>(args[4]) | (static_cast<uint64_t>(args[5]) << 32);
                const uint64_t sz = static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32);
                const bool input = (device == 2u);
                uint64_t res = kResultSuccess;
                if (device != 1u && device != 2u) {
                    res = kAudResInvalidArg;
                } else if (input ? ((flags & ~0x20u) != 2u) : ((flags & ~0x20u) != 4u)) {
                    res = kAudResNotSupported;
                } else if (buf == 0 || (buf & 0xFFFu) != 0 || (sz & 0xFFFu) != 0 || sz < 0x2000u ||
                           buf + sz < buf || buf + sz > memory::kFastmemSize) {
                    res = kAudResInvalidAddr;
                }
                if (res != kResultSuccess) {
                    WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                    return kResultSuccess;
                }
                if (guest_mem_ != nullptr) {
                    (void)guest_mem_->EnsureFastmemRangeResident(buf, static_cast<size_t>(sz));
                }
                auto st = std::make_shared<AudSmxStream>();
                st->buffer = buf;
                st->size = sz;
                st->creation_flags = flags;
                st->input_stream = input;
                st->state_event = next_event_handle_++; TagEventName(st->state_event, "am:state");
                st->data_event = next_event_handle_++; TagEventName(st->data_event, "am:data");
                pthread_mutex_lock(&audsmx_mtx_);
                const uint32_t sid = audsmx_next_id_++;
                st->id = sid;
                audsmx_streams_.emplace(sid, st);
                pthread_mutex_unlock(&audsmx_mtx_);
                platform::Log("audsmx: CreateStream id=%u dev=%u flags=0x%x buf=0x%llx sz=0x%llx",
                              sid, device, flags, static_cast<unsigned long long>(buf),
                              static_cast<unsigned long long>(sz));
                if (is_domain) {
                    const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::AudSmxStream);
                    if (in_dom_obj_id < 2u || in_dom_obj_id >= kMaxDomainObjs) {
                        pthread_mutex_lock(&audsmx_mtx_);
                        audsmx_streams_.erase(sid);
                        pthread_mutex_unlock(&audsmx_mtx_);
                        WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                        return kResultSuccess;
                    }
                    pthread_mutex_lock(&audsmx_mtx_);
                    audsmx_dom_to_id_[in_dom_obj_id] = sid;
                    pthread_mutex_unlock(&audsmx_mtx_);
                    WriteCmifResponse(tls, kResultSuccess, 0, &sid, 1, true, in_dom_obj_id);
                } else {
                    const uint32_t sub_h = AllocHandle(ServiceKind::AudSmx);
                    if (sub_h != 0) {
                        std::memcpy(handle_name_[sub_h - 0x10000u], "audsmx:t", 9);
                        pthread_mutex_lock(&audsmx_mtx_);
                        audsmx_handle_to_id_[sub_h] = sid;
                        pthread_mutex_unlock(&audsmx_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, sub_h, &sid, 1, false);
                }
                return kResultSuccess;
            }
            if (cmd_id == 2 || cmd_id == 3) { // EngageStreams / DisengageStreams
                const bool want = (cmd_id == 2);
                uint64_t in_va = 0, in_sz = 0;
                uint64_t res = kAudResInvalidArg;
                uint32_t sig_evs[16]{};
                uint32_t sig_cnt = 0;
                if (GetCmifSendBuffer(tls, 0, &in_va, &in_sz) && (in_sz % 4u) == 0 &&
                    in_va + in_sz <= memory::kFastmemSize) {
                    res = kResultSuccess;
                    pthread_mutex_lock(&audsmx_mtx_);
                    for (uint64_t off = 0; off < in_sz; off += 4u) {
                        uint32_t sid = 0;
                        std::memcpy(&sid, fastmem_base_ + in_va + off, 4u);
                        auto it = audsmx_streams_.find(sid);
                        if (it == audsmx_streams_.end()) {
                            res = kAudResNotFound;
                            break;
                        }
                        auto& s = *it->second;
                        if (!s.open || s.faulted) {
                            res = kAudResOpFailed;
                            break;
                        }
                        if (s.engaged != want) {
                            s.engaged = want;
                            if (sig_cnt < 16u && s.state_event != 0u) sig_evs[sig_cnt++] = s.state_event;
                        }
                    }
                    pthread_mutex_unlock(&audsmx_mtx_);
                }
                if (signal_event_fn_) {
                    for (uint32_t i = 0; i < sig_cnt; ++i) signal_event_fn_(signal_event_ctx_, sig_evs[i]);
                }
                WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        // Stream session (nx2:audsmx:u:stream)
        std::shared_ptr<AudSmxStream> st;
        pthread_mutex_lock(&audsmx_mtx_);
        if (is_domain) {
            auto dit = audsmx_dom_to_id_.find(in_dom_obj_id);
            if (dit != audsmx_dom_to_id_.end()) {
                auto sit = audsmx_streams_.find(dit->second);
                if (sit != audsmx_streams_.end()) st = sit->second;
            }
        } else {
            auto hit = audsmx_handle_to_id_.find(session_handle);
            if (hit != audsmx_handle_to_id_.end()) {
                auto sit = audsmx_streams_.find(hit->second);
                if (sit != audsmx_streams_.end()) st = sit->second;
            }
        }
        pthread_mutex_unlock(&audsmx_mtx_);
        if (!st) {
            WriteCmifResponse(tls, kAudResNotFound, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        auto align_up64 = [](uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); };
        if (cmd_id == 0) { // OpenStream(u32 sample_type, u32 ch, u32 rate, u32 frames, u32 prefill, u32 flags)
            const uint32_t stype = args[0];
            const uint32_t ch = args[1];
            const uint32_t rate = args[2];
            const uint32_t frames = args[3];
            const uint32_t prefill = args[4];
            const uint32_t flags = args[5];
            uint64_t res = kResultSuccess;
            uint32_t sig_state = 0, sig_data = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            const bool fmt_ok = (stype == 2u || stype == 5u) && rate == 48000u &&
                                (st->input_stream ? (ch == 1u || ch == 2u) : (ch == 2u || ch == 6u));
            if (st->open) {
                res = kAudResOpFailed;
            } else if (!fmt_ok || prefill != 0u || flags != 0u) {
                res = kAudResNotSupported;
            } else if (frames == 0u || frames >= 0x7FFFFFFFu) {
                res = kAudResInvalidArg;
            } else {
                const uint64_t slots = static_cast<uint64_t>(frames) + 1ull;
                const uint32_t fbytes = ch * (stype == 2u ? 2u : 4u);
                const uint64_t ts_bytes =
                    (!st->input_stream && (st->creation_flags & 0x20u) != 0u)
                        ? (std::min<uint64_t>(16ull, slots) * 8ull)
                        : 0ull;
                const uint64_t min_sz = align_up64(0x1000ull + align_up64(0x40ull + ts_bytes, 64ull) +
                                                   align_up64(slots * fbytes, 64ull), 0x1000ull);
                if (st->size < min_sz || kPayloadOff + slots * fbytes > st->size) {
                    res = kAudResInsuffBuf;
                } else {
                    const uint32_t r = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff), __ATOMIC_ACQUIRE);
                    const uint32_t w = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff), __ATOMIC_ACQUIRE);
                    if (r >= slots || w >= slots) {
                        res = kAudResInvalidAddr;
                    } else {
                        st->sample_type = stype;
                        st->channels = ch;
                        st->sample_rate = rate;
                        st->frame_bytes = fbytes;
                        st->slots = static_cast<uint32_t>(slots);
                        st->consumer = st->input_stream ? w : r;
                        st->faulted = false;
                        st->open = true;
                        st->engaged = false;
                        st->gain = 1.0f;
                        sig_state = st->state_event;
                        const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + slots - r) % slots);
                        const uint32_t avail = st->input_stream ? filled : (st->slots - 1u - filled);
                        if (st->data_mode == 2u && avail >= static_cast<uint32_t>(st->threshold)) {
                            sig_data = st->data_event;
                        }
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (signal_event_fn_) {
                if (sig_state != 0u) signal_event_fn_(signal_event_ctx_, sig_state);
                if (sig_data != 0u) signal_event_fn_(signal_event_ctx_, sig_data);
            }
            platform::Log("audsmx: OpenStream id=%u type=%u ch=%u rate=%u frames=%u -> 0x%llx",
                          st->id, stype, ch, rate, frames, static_cast<unsigned long long>(res));
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // CloseStream
            uint32_t sig_state = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            st->open = false;
            st->engaged = false;
            st->data_mode = 0u;
            sig_state = st->state_event;
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_state != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_state);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // GetStreamState
            pthread_mutex_lock(&audsmx_mtx_);
            const uint32_t state = (st->open && !st->faulted) ? (st->engaged ? 2u : 1u) : 0u;
            pthread_mutex_unlock(&audsmx_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, &state, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetStreamGain
            pthread_mutex_lock(&audsmx_mtx_);
            const float g = st->gain;
            pthread_mutex_unlock(&audsmx_mtx_);
            uint32_t bits = 0;
            std::memcpy(&bits, &g, 4u);
            WriteCmifResponse(tls, kResultSuccess, 0, &bits, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // SetStreamGain(f32 gain, u32 pad, s64 ramp_ns)
            float g = 1.0f;
            std::memcpy(&g, &args[0], 4u);
            const int64_t ramp = static_cast<int64_t>(static_cast<uint64_t>(args[2]) |
                                                      (static_cast<uint64_t>(args[3]) << 32));
            uint64_t res = kResultSuccess;
            if (ramp != 0) {
                res = kAudResNotSupported;
            } else if (!std::isfinite(g) || g < 0.0f || g > 128.0f) {
                res = kAudResInvalidArg;
            } else {
                pthread_mutex_lock(&audsmx_mtx_);
                st->gain = g;
                pthread_mutex_unlock(&audsmx_mtx_);
            }
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // AcquireStateChangeEvent
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, st->state_event);
            return kResultSuccess;
        }
        if (cmd_id == 6 || cmd_id == 12) { // ReleaseStateChangeEvent / RenameStream
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // AcquireDataEvent(u32 mode, s32 threshold)
            const uint32_t mode = args[0];
            const int32_t thresh = static_cast<int32_t>(args[1]);
            uint64_t res = kResultSuccess;
            uint32_t sig_data = 0;
            uint32_t copy_ev = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            if (mode != 0u && mode != 2u) {
                res = kAudResNotSupported;
            } else if (!st->open || st->faulted || thresh < 0 || static_cast<uint32_t>(thresh) >= st->slots) {
                res = kAudResInvalidArg;
            } else {
                const uint32_t r = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff), __ATOMIC_ACQUIRE);
                const uint32_t w = __atomic_load_n(reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff), __ATOMIC_ACQUIRE);
                if ((st->input_stream ? w : r) != st->consumer || r >= st->slots || w >= st->slots) {
                    st->faulted = true;
                    st->engaged = false;
                    res = kAudResInvalidAddr;
                } else {
                    st->data_mode = mode;
                    st->threshold = thresh;
                    copy_ev = st->data_event;
                    const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - r) % st->slots);
                    const uint32_t avail = st->input_stream ? filled : (st->slots - 1u - filled);
                    if (mode == 2u && avail >= static_cast<uint32_t>(thresh)) {
                        sig_data = st->data_event;
                    }
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_data != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_data);
            WriteCmifResponse(tls, res, 0, nullptr, 0, is_domain, 0, copy_ev);
            return kResultSuccess;
        }
        if (cmd_id == 8) { // ReleaseDataEvent
            pthread_mutex_lock(&audsmx_mtx_);
            st->data_mode = 0u;
            st->threshold = 0;
            pthread_mutex_unlock(&audsmx_mtx_);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 9 || cmd_id == 10) { // ClockStream / PrimeStream -> NotSupported
            WriteCmifResponse(tls, kAudResNotSupported, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // PurgeStream(u32 frames) -> u32 purged
            const uint32_t req = args[0];
            uint32_t purged = 0;
            uint64_t res = kAudResOpFailed;
            uint32_t sig_data = 0;
            pthread_mutex_lock(&audsmx_mtx_);
            if (st->open && !st->faulted) {
                auto* rptr = reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kReadOff);
                auto* wptr = reinterpret_cast<uint32_t*>(fastmem_base_ + st->buffer + kWriteOff);
                for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
                    uint32_t r = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
                    const uint32_t w = __atomic_load_n(wptr, __ATOMIC_ACQUIRE);
                    if ((st->input_stream ? w : r) != st->consumer || r >= st->slots || w >= st->slots) {
                        st->faulted = true;
                        st->engaged = false;
                        res = kAudResInvalidAddr;
                        break;
                    }
                    const uint32_t filled = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - r) % st->slots);
                    const uint32_t cnt = (req == 0u) ? filled : std::min(req, filled);
                    const uint32_t next = (r + cnt) % st->slots;
                    if (!__atomic_compare_exchange_n(rptr, &r, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                        continue;
                    }
                    if (!st->input_stream) st->consumer = next;
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), st->buffer + kReadOff, 4u);
                    purged = cnt;
                    res = kResultSuccess;
                    const uint32_t filled2 = static_cast<uint32_t>((static_cast<uint64_t>(w) + st->slots - next) % st->slots);
                    const uint32_t avail = st->input_stream ? filled2 : (st->slots - 1u - filled2);
                    if (st->data_mode == 2u && avail >= static_cast<uint32_t>(st->threshold)) {
                        sig_data = st->data_event;
                    }
                    break;
                }
            }
            pthread_mutex_unlock(&audsmx_mtx_);
            if (sig_data != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, sig_data);
            WriteCmifResponse(tls, res, 0, &purged, 1, is_domain);
            return kResultSuccess;
        }
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
        return kResultSuccess;
}

uint64_t IpcHle::HandleAudOutRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                     uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                     bool is_domain, DomainObjKind dom_kind) {
        static int s_aout_log = 0;
        if (s_aout_log < 20) {
            ++s_aout_log;
            platform::Log("audout: svc=%s(0x%x dom=%d) cmd=%u args=[0x%x 0x%x]",
                          handle_name_[slot], session_handle, is_domain ? 1 : 0, cmd_id, args[0], args[1]);
        }
        if (std::strcmp(handle_name_[slot], "audout:u") == 0 && (cmd_id == 0 || cmd_id == 2)) {
            // ListAudioOuts(0) / ListAudioOutsAuto(2) -> writes "DeviceOut" (0x100 B) + device count
            uint64_t out_va = 0, out_sz = 0;
            uint32_t count = 0u;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                out_sz >= 0x100u && out_va <= memory::kFastmemSize - 0x100u) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                std::memcpy(fastmem_base_ + out_va, "MainAudioOut", 13);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
                count = 1u;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &count, 1, is_domain);
            return kResultSuccess;
        }
        const bool is_audout_mgr =
            (std::strcmp(handle_name_[slot], "audout:u") == 0) && (!is_domain || dom_kind == DomainObjKind::Root);
        if (is_audout_mgr && (cmd_id == 1 || cmd_id == 3)) {
            // OpenAudioOut(1) / OpenAudioOutAuto(3) -> (sample_rate, channels, pcm_format, state) + IAudioOut handle
            uint64_t out_va = 0, out_sz = 0;
            if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                out_sz >= 0x100u && out_va <= memory::kFastmemSize - 0x100u) {
                std::memset(fastmem_base_ + out_va, 0, 0x100u);
                std::memcpy(fastmem_base_ + out_va, "MainAudioOut", 13);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, 0x100u);
            }
            // AudioOutParameter: u32 sample_rate (args[0]), u16 channel_count (args[1] & 0xFFFF), u16 reserved.
            // Horizon OS accepts channel_count 0 (default stereo), 2 (stereo), or 6 (5.1 surround).
            const uint16_t req_ch = static_cast<uint16_t>(args[1] & 0xFFFFu);
            if (req_ch != 0u && req_ch != 2u && req_ch != 6u) {
                constexpr uint64_t kResultAudOutInvalidChannelCount = (153ull << 9) | 5ull;
                WriteCmifResponse(tls, kResultAudOutInvalidChannelCount, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            const uint32_t ch = (req_ch == 6u) ? 6u : 2u;
            auto sess = std::make_shared<AudOutSessionState>();
            sess->channels = ch;
            sess->state = 1u;
            const uint32_t cfg[4] = {48000u, ch, 2u, 1u};
            if (is_domain) {
                const uint32_t in_dom_obj_id = AllocDomainObj(DomainObjKind::AudOutSession);
                const uint64_t akey = (static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id;
                pthread_mutex_lock(&audout_mtx_);
                audout_sessions_[akey] = std::move(sess);
                audout_last_channels_ = ch;
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, cfg, 4, true, in_dom_obj_id);
            } else {
                const uint32_t sub_h = AllocHandle(ServiceKind::AudOut);
                if (sub_h != 0) {
                    std::memcpy(handle_name_[sub_h - 0x10000u], "audout:s", 9);
                    pthread_mutex_lock(&audout_mtx_);
                    audout_sessions_[static_cast<uint64_t>(sub_h)] = std::move(sess);
                    audout_last_channels_ = ch;
                    pthread_mutex_unlock(&audout_mtx_);
                }
                WriteCmifResponse(tls, kResultSuccess, sub_h, cfg, 4, false);
            }
            return kResultSuccess;
        }
        const bool is_audout_sess =
            (!is_domain && std::strcmp(handle_name_[slot], "audout:s") == 0) ||
            (is_domain && dom_kind == DomainObjKind::AudOutSession);
        if (is_audout_sess) {
            const uint64_t akey = is_domain
                                      ? ((static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id)
                                      : static_cast<uint64_t>(session_handle);
            auto get_audout_sess_locked = [&]() -> std::shared_ptr<AudOutSessionState> {
                auto it = audout_sessions_.find(akey);
                if (it != audout_sessions_.end()) return it->second;
                auto s = std::make_shared<AudOutSessionState>();
                audout_sessions_[akey] = s;
                return s;
            };
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t x_start = dw;
            const uint32_t a_start = x_start + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
            auto get_in_buf = [&](uint64_t* addr, uint64_t* sz) -> bool {
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    *sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                if (num_x > 0) {
                    const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                    *sz = (w0 >> 16) & 0xFFFFu;
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                return false;
            };
            auto get_out_buf = [&](uint64_t* addr, uint64_t* sz) -> bool {
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    *sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    *addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (*addr != 0 && *sz > 0) return true;
                }
                if (num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    *addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    *sz = (w1 >> 16) & 0xFFFFu;
                    if (*addr != 0 && *sz > 0) return true;
                }
                return false;
            };
            if (cmd_id == 0) { // GetAudioOutState
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                const uint32_t st[1] = {sess->state};
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, st, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // Start
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                sess->state = 0u;
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 2) { // Stop
                bool released_any = false;
                uint32_t ev = 0u;
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                sess->state = 1u;
                while (!sess->registered.empty()) {
                    sess->released.push_back(sess->registered.front().client_ptr);
                    sess->registered.pop_front();
                    released_any = true;
                }
                while (!sess->appended.empty()) {
                    sess->released.push_back(sess->appended.front().client_ptr);
                    sess->appended.pop_front();
                    released_any = true;
                }
                ev = sess->event_handle;
                pthread_mutex_unlock(&audout_mtx_);
                if (released_any && ev != 0u && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 3 || cmd_id == 7) { // AppendAudioOutBuffer / AppendAudioOutBufferAuto
                const uint64_t client_ptr = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                AudOutBuf entry{};
                entry.client_ptr = client_ptr;
                uint64_t in_addr = 0, in_sz = 0;
                if (get_in_buf(&in_addr, &in_sz) && in_sz >= 0x28 && fastmem_base_ != nullptr &&
                    in_addr >= 0x100000ull && in_addr < 0x3F80000000ull) {
                    uint64_t buf_desc[5]{};
                    std::memcpy(buf_desc, fastmem_base_ + in_addr, 0x28);
                    entry.samples_va = buf_desc[1];
                    entry.data_sz = buf_desc[3];
                }
                constexpr uint64_t kResultAudOutFull = (153ull << 9) | 8ull;
                bool ok = false;
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                const uint32_t ch = (sess->channels == 6u) ? 6u : 2u;
                entry.channels = ch;
                entry.frames_total = static_cast<size_t>(entry.data_sz / (static_cast<uint64_t>(ch) * 2u));
                if (entry.frames_total == 0u) entry.frames_total = 256u;
                if (sess->appended.size() + sess->registered.size() < 32u) {
                    sess->appended.push_back(entry);
                    ok = true;
                }
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, ok ? kResultSuccess : kResultAudOutFull, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 4) { // RegisterBufferEvent
                uint32_t ev = 0u;
                bool has_rel = false;
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                if (sess->event_handle == 0u) {
                    sess->event_handle = next_event_handle_++; TagEventName(sess->event_handle, "nvdrv:sess");
                }
                ev = sess->event_handle;
                has_rel = !sess->released.empty();
                pthread_mutex_unlock(&audout_mtx_);
                if (has_rel && ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 5 || cmd_id == 8) { // GetReleasedAudioOutBuffers / Auto
                uint64_t out_addr = 0, out_sz = 0;
                uint32_t cnt = 0;
                if (get_out_buf(&out_addr, &out_sz) && fastmem_base_ != nullptr &&
                    out_addr >= 0x100000ull && out_addr < memory::kFastmemSize &&
                    out_sz <= memory::kFastmemSize - out_addr) {
                    const uint32_t max_cnt = static_cast<uint32_t>(out_sz / 8u);
                    bool more_rel = false;
                    uint32_t oev = 0u;
                    pthread_mutex_lock(&audout_mtx_);
                    const auto sess = get_audout_sess_locked();
                    while (cnt < max_cnt && !sess->released.empty()) {
                        const uint64_t ptr = sess->released.front();
                        sess->released.pop_front();
                        std::memcpy(fastmem_base_ + out_addr + static_cast<size_t>(cnt) * 8u, &ptr, 8);
                        ++cnt;
                    }
                    more_rel = !sess->released.empty();
                    oev = sess->event_handle;
                    pthread_mutex_unlock(&audout_mtx_);
                    if (max_cnt > 0u) {
                        if (cnt == 0u) {
                            const uint64_t zero = 0ull;
                            std::memcpy(fastmem_base_ + out_addr, &zero, 8u);
                            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_addr, 8u);
                        } else {
                            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_addr, static_cast<size_t>(cnt) * 8u);
                        }
                    }
                    if (more_rel && oev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, oev);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 6) { // ContainsAudioOutBuffer
                const uint64_t client_ptr = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                uint32_t found = 0u;
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                for (const auto& b : sess->appended) {
                    if (b.client_ptr == client_ptr) { found = 1u; break; }
                }
                if (!found) {
                    for (const auto& b : sess->registered) {
                        if (b.client_ptr == client_ptr) { found = 1u; break; }
                    }
                }
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, &found, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 9) { // GetAudioOutBufferCount
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                const uint32_t cnt = static_cast<uint32_t>(sess->appended.size() + sess->registered.size());
                pthread_mutex_unlock(&audout_mtx_);
                WriteCmifResponse(tls, kResultSuccess, 0, &cnt, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // GetAudioOutPlayedSampleCount
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                const uint64_t played = sess->played_samples;
                pthread_mutex_unlock(&audout_mtx_);
                const uint32_t out[2] = {static_cast<uint32_t>(played),
                                         static_cast<uint32_t>(played >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 11) { // FlushAudioOutBuffers
                bool flushed = false;
                uint32_t ev = 0u;
                pthread_mutex_lock(&audout_mtx_);
                const auto sess = get_audout_sess_locked();
                while (!sess->registered.empty()) {
                    sess->released.push_back(sess->registered.front().client_ptr);
                    sess->registered.pop_front();
                    flushed = true;
                }
                while (!sess->appended.empty()) {
                    sess->released.push_back(sess->appended.front().client_ptr);
                    sess->appended.pop_front();
                    flushed = true;
                }
                ev = sess->event_handle;
                const uint32_t fl[1] = {(flushed || !sess->released.empty()) ? 1u : 0u};
                pthread_mutex_unlock(&audout_mtx_);
                if (flushed && ev != 0u && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteCmifResponse(tls, kResultSuccess, 0, fl, 1, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 12) { // SetAudioOutVolume(f32 vol)
                float v = 1.0f;
                std::memcpy(&v, &args[0], 4);
                audio_out_.SetMasterVolume(v);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                return kResultSuccess;
            }
            if (cmd_id == 13) { // GetAudioOutVolume -> 1.0f
                const uint32_t one_f = 0x3f800000u;
                WriteCmifResponse(tls, kResultSuccess, 0, &one_f, 1, is_domain);
                return kResultSuccess;
            }
        }
        const uint32_t cfg[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, cfg, 4, is_domain);
        return kResultSuccess;
}

bool IpcHle::HandleHwOpusRequest(uint32_t session_handle, uint32_t slot, uint32_t in_dom_obj_id,
                                 uint32_t* tls, uint32_t sfci_pos, uint32_t cmd_id,
                                 const uint32_t* args, bool is_domain, DomainObjKind dom_kind,
                                 uint64_t* out_result) {
        if (std::strcmp(handle_name_[slot], "hwopus") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:dec") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:cli") == 0 ||
            std::strcmp(handle_name_[slot], "hwopus:mgr") == 0) {
            const bool is_hwacod_cli = (std::strcmp(handle_name_[slot], "hwopus:cli") == 0) ||
                                       (is_domain && dom_kind == DomainObjKind::HwacodClient);
            const bool is_hwacod_mgr = (std::strcmp(handle_name_[slot], "hwopus:mgr") == 0) ||
                                       (is_domain && dom_kind == DomainObjKind::HwacodManager);
            auto get_hw_in_buf = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
                const uint32_t nx = (tls[0] >> 16) & 0xFu;
                const uint32_t na = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t xs = dw;
                const uint32_t as = xs + nx * 2u;
                if (na > 0) {
                    const uint32_t w0 = tls[as], w1 = tls[as + 1], w2 = tls[as + 2];
                    const uint64_t sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    const uint64_t ad = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                    if (sz > 0) { *out_addr = ad; *out_sz = sz; return true; }
                }
                if (nx > 0) {
                    const uint32_t w0 = tls[xs], w1 = tls[xs + 1];
                    const uint64_t sz = (w0 >> 16) & 0xFFFFu;
                    const uint64_t ad = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                        (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                    *out_addr = ad; *out_sz = sz; return true;
                }
                return false;
            };
            if (is_hwacod_cli) {
                if (cmd_id == 0) { // IClientSession::GetInstanceSize
                    uint32_t bytes = 0x8000u;
                    uint64_t paddr = 0, psz = 0;
                    if (get_hw_in_buf(&paddr, &psz) && psz >= 0x20 && fastmem_base_ != nullptr &&
                        paddr >= 0x100000ull && paddr < 0x3F80000000ull) {
                        uint64_t kind = 1;
                        int32_t streams = 1;
                        std::memcpy(&kind, fastmem_base_ + paddr, 8);
                        std::memcpy(&streams, fastmem_base_ + paddr + 24, 4);
                        if (kind == 2 && streams > 1) {
                            bytes = static_cast<uint32_t>((0x4000u + 0x4000u * static_cast<uint32_t>(streams) + 63u) & ~63u);
                        }
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, &bytes, 1, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                if (cmd_id == 1) { // IClientSession::GetManagerSize
                    const uint32_t io_cnt = args[0] ? args[0] : 1u;
                    const uint32_t bytes = static_cast<uint32_t>((64ull + static_cast<uint64_t>(io_cnt) * 16ull + 63ull) & ~63ull);
                    WriteCmifResponse(tls, kResultSuccess, 0, &bytes, 1, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                if (cmd_id == 10) { // IClientSession::OpenManager
                    uint32_t io_size = 0, io_offset = 0, comp_off = 0;
                    uint32_t inst_cnt = 1, in_stride = 0x600, out_stride = 0x1000, io_cnt = 1;
                    uint64_t proc_addr = 0, proc_sz = 0;
                    if (sfci_pos + 36u <= 64u) {
                        io_size = args[8];
                        io_offset = args[9];
                        comp_off = args[11];
                        inst_cnt = args[14];
                        in_stride = args[15];
                        out_stride = args[16];
                        io_cnt = args[17];
                        proc_addr = static_cast<uint64_t>(args[26]) | (static_cast<uint64_t>(args[27]) << 32);
                        proc_sz = static_cast<uint64_t>(args[28]) | (static_cast<uint64_t>(args[29]) << 32);
                    }
                    const uint16_t tag = hwacod_next_tag_;
                    hwacod_next_tag_ = (hwacod_next_tag_ == 65535u) ? 1u : static_cast<uint16_t>(hwacod_next_tag_ + 1u);
                    const uint32_t ev = next_event_handle_++;
                    uint32_t new_dom = 0, sub_h = 0;
                    uint64_t mgr_key = 0;
                    if (is_domain) {
                        new_dom = AllocDomainObj(DomainObjKind::HwacodManager);
                        if (new_dom < 2u || new_dom >= kMaxDomainObjs) {
                            WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                            { *out_result = kResultSuccess; return true; }
                        }
                        mgr_key = (static_cast<uint64_t>(session_handle) << 32) | new_dom;
                    } else {
                        sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], "hwopus:mgr", 11);
                        mgr_key = sub_h;
                    }
                    HwacodManagerState st{};
                    st.tag = tag;
                    st.event_handle = ev;
                    st.process_address = proc_addr;
                    st.process_size = proc_sz;
                    st.ring = proc_addr + comp_off;
                    st.io_offset = io_offset;
                    st.io_size = io_size;
                    st.instance_count = inst_cnt;
                    st.input_stride = in_stride;
                    st.output_stride = out_stride;
                    st.io_count = io_cnt ? io_cnt : 1u;
                    st.write_index = 0u;
                    st.instances.resize(inst_cnt <= 65536u ? inst_cnt : 65536u);
                    if (fastmem_base_ != nullptr && st.ring >= 0x100000ull && st.ring + 0x80ull < 0x3F80000000ull) {
                        std::memset(fastmem_base_ + st.ring, 0, 64);
                        const size_t comp_bytes = static_cast<size_t>(st.io_count + 1u) * 64u;
                        if (st.ring + 0x80ull + comp_bytes <= proc_addr + proc_sz) {
                            std::memset(fastmem_base_ + st.ring + 0x80ull, 0, comp_bytes);
                        }
                    }
                    hwacod_managers_[mgr_key] = std::move(st);
                    platform::Log("hwacod: OpenManager tag=%u ev=0x%x inst=%u io=%u in=%u out=%u proc=0x%llx(0x%llx) ring=0x%llx",
                                  tag, ev, inst_cnt, io_cnt, in_stride, out_stride,
                                  static_cast<unsigned long long>(proc_addr),
                                  static_cast<unsigned long long>(proc_sz),
                                  static_cast<unsigned long long>(proc_addr + comp_off));
                    const uint32_t out_tag = tag;
                    WriteCmifResponse(tls, kResultSuccess, is_domain ? 0u : sub_h, &out_tag, 1, is_domain, new_dom, ev);
                    { *out_result = kResultSuccess; return true; }
                }
                const uint32_t zero[4]{};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                { *out_result = kResultSuccess; return true; }
            }
            if (is_hwacod_mgr) {
                const uint64_t mgr_key = is_domain ? ((static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id)
                                                   : static_cast<uint64_t>(session_handle);
                auto mit = hwacod_managers_.find(mgr_key);
                if (mit == hwacod_managers_.end()) {
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                auto& mgr = mit->second;
                if (cmd_id == 0) { // InitializeInstance(u32 id, X-buf 0x120)
                    const uint32_t id = args[0];
                    uint64_t paddr = 0, psz = 0;
                    if (id < mgr.instances.size() && get_hw_in_buf(&paddr, &psz) && psz >= 0x20 &&
                        fastmem_base_ != nullptr && paddr >= 0x100000ull && paddr + psz <= 0x3F80000000ull) {
                        uint64_t kind = 1;
                        int32_t rate = 48000, ch = 2, streams = 1, coupled = 0;
                        int64_t dur = 20000000;
                        std::memcpy(&kind, fastmem_base_ + paddr + 0, 8);
                        std::memcpy(&rate, fastmem_base_ + paddr + 8, 4);
                        std::memcpy(&ch, fastmem_base_ + paddr + 12, 4);
                        std::memcpy(&dur, fastmem_base_ + paddr + 16, 8);
                        std::memcpy(&streams, fastmem_base_ + paddr + 24, 4);
                        std::memcpy(&coupled, fastmem_base_ + paddr + 28, 4);
                        uint8_t mapping[256]{};
                        if (psz >= 0x120) std::memcpy(mapping, fastmem_base_ + paddr + 0x20, 256);
                        auto& inst = mgr.instances[id];
                        inst.live = true;
                        inst.kind = static_cast<uint32_t>(kind);
                        inst.rate = rate > 0 ? static_cast<uint32_t>(rate) : 48000u;
                        inst.channels = ch > 0 ? static_cast<uint32_t>(ch) : 2u;
                        inst.frame_samples = static_cast<uint32_t>((static_cast<uint64_t>(inst.rate) * static_cast<uint64_t>(dur > 0 ? dur : 20000000ll) + 999999999ull) / 1000000000ull);
                        inst.pool_key = (0x8000000000000000ull | (static_cast<uint64_t>(mgr.tag) << 32) | id);
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        if (kind == 2) {
                            hwopus_pool_->OpenMultiStream(inst.pool_key, inst.rate, inst.channels,
                                                         static_cast<uint32_t>(streams > 0 ? streams : 1),
                                                         static_cast<uint32_t>(coupled >= 0 ? coupled : 0),
                                                         mapping);
                        } else {
                            hwopus_pool_->OpenSingle(inst.pool_key, inst.rate, inst.channels);
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                if (cmd_id == 1) { // FinalizeInstance(u32 id)
                    const uint32_t id = args[0];
                    if (id < mgr.instances.size() && mgr.instances[id].live) {
                        const uint64_t pkey = mgr.instances[id].pool_key;
                        mgr.instances[id].live = false;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        hwopus_pool_->Close(pkey);
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                if (cmd_id == 10) { // Execute(X/A-buf Task[16B])
                    struct HwacodTask {
                        uint16_t tag, instance, io, sequence;
                        uint32_t input_bytes;
                        uint8_t reset, notify;
                        uint16_t reserved;
                    };
                    struct HwacodCompletion {
                        uint16_t tag, instance, io, sequence;
                        int64_t duration_ns;
                        uint32_t output_bytes, result;
                        uint8_t reserved[40];
                    };
                    uint64_t taddr = 0, tsz = 0;
                    bool want_notify = false;
                    const uint32_t mgr_ev = mgr.event_handle;
                    if (get_hw_in_buf(&taddr, &tsz) && tsz >= sizeof(HwacodTask) &&
                        (tsz % sizeof(HwacodTask)) == 0 && fastmem_base_ != nullptr &&
                        taddr >= 0x100000ull && taddr + tsz <= 0x3F80000000ull) {
                        const size_t ntasks = static_cast<size_t>(tsz / sizeof(HwacodTask));
                        std::vector<HwacodTask> tasks(ntasks);
                        std::memcpy(tasks.data(), fastmem_base_ + taddr, tsz);
                        const uint64_t proc_addr = mgr.process_address;
                        const uint64_t ring = mgr.ring;
                        const uint32_t io_off = mgr.io_offset;
                        const uint32_t in_s = mgr.input_stride;
                        const uint32_t out_s = mgr.output_stride;
                        const uint32_t io_cnt = mgr.io_count;
                        uint32_t widx = mgr.write_index;
                        std::vector<HwacodInstance> inst_snap = mgr.instances;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        for (const auto& t : tasks) {
                            const uint64_t t0 = platform::NowNs();
                            uint32_t out_bytes = 0u;
                            uint32_t res_code = 0u;
                            if (t.instance < inst_snap.size() && inst_snap[t.instance].live && t.io < io_cnt) {
                                const auto& inst = inst_snap[t.instance];
                                const uint64_t slot_va = proc_addr + io_off +
                                    static_cast<uint64_t>(t.io) * (static_cast<uint64_t>(in_s) + out_s);
                                const uint64_t out_va = slot_va + in_s;
                                uint32_t consumed = 0, samples = 0;
                                if (slot_va >= 0x100000ull && out_va + out_s <= 0x3F80000000ull &&
                                    t.input_bytes <= in_s &&
                                    hwopus_pool_->DecodePacket(inst.pool_key, fastmem_base_ + slot_va, t.input_bytes,
                                                              fastmem_base_ + out_va, out_s, t.reset != 0,
                                                              &consumed, &samples)) {
                                    out_bytes = samples * inst.channels * 2u;
                                } else {
                                    res_code = (153u << 9) | 1003u;
                                }
                            } else {
                                res_code = (153u << 9) | 1003u;
                            }
                            HwacodCompletion comp{};
                            comp.tag = t.tag;
                            comp.instance = t.instance;
                            comp.io = t.io;
                            comp.sequence = t.sequence;
                            comp.duration_ns = static_cast<int64_t>(platform::NowNs() - t0);
                            comp.output_bytes = out_bytes;
                            comp.result = res_code;
                            const uint64_t cva = ring + 0x80ull + static_cast<uint64_t>(widx) * sizeof(HwacodCompletion);
                            if (cva >= 0x100000ull && cva + sizeof(HwacodCompletion) <= 0x3F80000000ull) {
                                std::memcpy(fastmem_base_ + cva, &comp, sizeof(comp));
                                widx = (widx + 1u) % (io_cnt + 1u);
                                __atomic_store_n(reinterpret_cast<uint32_t*>(fastmem_base_ + ring + 4), widx, __ATOMIC_RELEASE);
                            }
                            if (t.notify) want_notify = true;
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                        auto mit2 = hwacod_managers_.find(mgr_key);
                        if (mit2 != hwacod_managers_.end()) mit2->second.write_index = widx;
                    }
                    if (want_notify && mgr_ev != 0u && signal_event_fn_) {
                        signal_event_fn_(signal_event_ctx_, mgr_ev);
                    }
                    WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                { *out_result = kResultSuccess; return true; }
            }
            const bool is_dec_call = (std::strcmp(handle_name_[slot], "hwopus:dec") == 0) ||
                                     (is_domain && dom_kind == DomainObjKind::HwOpusDecoder);
            if (!is_dec_call) {
                if (cmd_id == 0 || cmd_id == 2 || cmd_id == 4 || cmd_id == 6 || cmd_id == 100) {
                    const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                    const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                    uint32_t dw = 2;
                    if ((tls[1] >> 31) & 1u) {
                        const uint32_t sh = tls[dw++];
                        if (sh & 1u) dw += 2;
                        dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                    }
                    const uint32_t x_start = dw;
                    const uint32_t a_start = x_start + num_x * 2u;
                    uint64_t dec_key = 0;
                    uint32_t new_dom = 0;
                    uint32_t sub_h = 0;
                    if (is_domain) {
                        new_dom = AllocDomainObj(cmd_id == 100 ? DomainObjKind::HwacodClient : DomainObjKind::HwOpusDecoder);
                        if (new_dom < 2u || new_dom >= kMaxDomainObjs) {
                            WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                            { *out_result = kResultSuccess; return true; }
                        }
                        dec_key = (static_cast<uint64_t>(session_handle) << 32) | new_dom;
                    } else {
                        sub_h = AllocHandle(ServiceKind::GenericStub);
                        if (sub_h != 0) std::memcpy(handle_name_[sub_h - 0x10000u], cmd_id == 100 ? "hwopus:cli" : "hwopus:dec", 11);
                        dec_key = sub_h;
                    }
                    if (cmd_id == 0 || cmd_id == 4) {
                        const uint32_t sr = args[0] ? args[0] : 48000u;
                        const uint32_t ch = (args[1] >= 1u && args[1] <= 2u) ? args[1] : 2u;
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        hwopus_pool_->OpenSingle(dec_key, sr, ch);
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    } else if (cmd_id == 2 || cmd_id == 6) {
                        uint64_t paddr = 0, psz = 0;
                        if (num_x > 0) {
                            const uint32_t w0 = tls[x_start], w1 = tls[x_start + 1];
                            psz = (w0 >> 16) & 0xFFFFu;
                            paddr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                                    (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                        } else if (num_a > 0) {
                            const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                            psz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                            paddr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                                    (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                        }
                        pthread_mutex_unlock(&ipc_mtx_);
                        pthread_mutex_lock(&hwopus_mtx_);
                        if (paddr >= 0x100000ull && paddr < 0x3F80000000ull && psz >= 24u && fastmem_base_ != nullptr) {
                            const uint8_t* pp = fastmem_base_ + paddr;
                            uint32_t hdr4[4]{};
                            std::memcpy(hdr4, pp, 16);
                            const size_t map_off = (cmd_id == 6) ? 24u : 16u;
                            hwopus_pool_->OpenMultiStream(dec_key, hdr4[0], hdr4[1], hdr4[2], hdr4[3],
                                                         (psz > map_off) ? (pp + map_off) : nullptr);
                        } else {
                            hwopus_pool_->OpenSingle(dec_key, 48000u, 2u);
                        }
                        pthread_mutex_unlock(&hwopus_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    }
                    if (is_domain) {
                        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, new_dom);
                    } else {
                        WriteCmifResponse(tls, kResultSuccess, sub_h, nullptr, 0, false);
                    }
                    { *out_result = kResultSuccess; return true; }
                }
                if (cmd_id == 1 || cmd_id == 3 || cmd_id == 5 || cmd_id == 7 || cmd_id == 8 || cmd_id == 9) {
                    auto align64 = [](uint32_t v) -> uint32_t { return (v + 63u) & ~63u; };
                    auto valid_sr = [](uint32_t sr) -> bool {
                        return sr == 8000u || sr == 12000u || sr == 16000u || sr == 24000u || sr == 48000u;
                    };
                    constexpr uint32_t kResBadSr = (153u << 9) | 1001u;
                    constexpr uint32_t kResBadCh = (153u << 9) | 1002u;
                    uint32_t out_bytes = 0x10000u;
                    uint32_t res_code = kResultSuccess;
                    if (cmd_id == 1 || cmd_id == 5 || cmd_id == 8) {
                        const uint32_t sr = args[0];
                        const uint32_t ch = args[1];
                        const bool large = (cmd_id != 1) && ((args[2] & 0xFFu) != 0u);
                        if (ch != 1u && ch != 2u) {
                            res_code = kResBadCh;
                        } else if (!valid_sr(sr)) {
                            res_code = kResBadSr;
                        } else {
                            const uint32_t frame = large ? 5760u : 1920u;
                            const uint32_t pcm = align64((frame * ch) / (48000u / sr));
                            const uint32_t base = (ch == 1u) ? 45936u : 54656u;
                            out_bytes = base + pcm;
                        }
                    } else {
                        uint64_t paddr = 0, psz = 0;
                        if (get_hw_in_buf(&paddr, &psz) && psz >= 16u && fastmem_base_ != nullptr &&
                            paddr >= 0x100000ull && paddr + psz <= 0x3F80000000ull) {
                            uint32_t hdr4[4]{};
                            std::memcpy(hdr4, fastmem_base_ + paddr, 16);
                            const uint32_t sr = hdr4[0];
                            const uint32_t ch = hdr4[1];
                            const uint32_t st = hdr4[2];
                            const uint32_t co = hdr4[3];
                            const bool large = (cmd_id != 3) && (psz >= 17u) && (fastmem_base_[paddr + 16u] != 0u);
                            if (ch == 0u || ch > 255u) {
                                res_code = kResBadCh;
                            } else if (!valid_sr(sr) || st == 0u || co > st || (st + co) > ch) {
                                res_code = kResBadSr;
                            } else {
                                const uint32_t frame = large ? 5760u : 1920u;
                                const uint32_t pcm = align64((frame * ch) / (48000u / sr));
                                const uint32_t pkt = align64(1500u * st);
                                out_bytes = 47320u + (st - co) * 17820u + co * 26540u + pkt + pcm;
                            }
                        }
                    }
                    const uint32_t sz[2] = {out_bytes, 0u};
                    WriteCmifResponse(tls, res_code, 0, sz, 2, is_domain);
                    { *out_result = kResultSuccess; return true; }
                }
                const uint32_t zero[4] = {0u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
                { *out_result = kResultSuccess; return true; }
            }
            // IHardwareOpusDecoder methods (cmd 0/2/4/5/6/7/8/9 DecodeInterleaved*, cmd 1/3 SetContext*)
            if (cmd_id == 1 || cmd_id == 3) {
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
                { *out_result = kResultSuccess; return true; }
            }
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            uint32_t dw = 2;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[dw++];
                if (sh & 1u) dw += 2;
                dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
            }
            const uint32_t a_start = dw + num_x * 2u;
            const uint32_t b_start = a_start + num_a * 3u;
            uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
            if (num_a > 0) {
                const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            if (num_b > 0) {
                const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            }
            const uint64_t dec_key = is_domain ? ((static_cast<uint64_t>(session_handle) << 32) | in_dom_obj_id)
                                               : static_cast<uint64_t>(session_handle);
            const bool reset = (cmd_id >= 6u && (args[0] & 0xFFu) != 0);
            uint32_t consumed = 0, samples = 0;
            const uint64_t t0 = platform::NowNs();
            if (fastmem_base_ != nullptr && a_addr >= 0x100000ull && b_addr >= 0x100000ull &&
                a_addr < 0x3F80000000ull && b_addr < 0x3F80000000ull) {
                pthread_mutex_unlock(&ipc_mtx_);
                pthread_mutex_lock(&hwopus_mtx_);
                (void)hwopus_pool_->DecodePacket(dec_key, fastmem_base_ + a_addr, static_cast<size_t>(a_sz),
                                                fastmem_base_ + b_addr, static_cast<size_t>(b_sz),
                                                reset, &consumed, &samples);
                pthread_mutex_unlock(&hwopus_mtx_);
                pthread_mutex_lock(&ipc_mtx_);
            }
            const uint64_t dt_us = (platform::NowNs() - t0) / 1000ull;
            const uint32_t out[4] = {consumed, samples, static_cast<uint32_t>(dt_us),
                                     static_cast<uint32_t>(dt_us >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, (cmd_id == 0 || cmd_id == 2) ? 2u : 4u, is_domain);
            { *out_result = kResultSuccess; return true; }
        }
    return false;
}

} // namespace mariachii::kernel
