// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <vector>

#ifdef MARIACHII_HOST_BUILD
namespace mariachii::kernel { class DisplayHandoffTest; }
#endif

namespace mariachii::platform {

// Real PS5 libSceAudioOut 48 kHz stereo S16LE output pump (256-sample grains = 5.33 ms).
// Runs on a dedicated background thread (CPUs 4,6,8,10, prio 550) so audio never blocks
// guest threads or GPU frame pacing. Host builds default to a timed null sink.
class Ps5AudioOut {
public:
    static constexpr uint32_t kSampleRate = 48000u;
    static constexpr uint32_t kChannels = 2u;
    static constexpr uint32_t kGrainFrames = 256u;
    static constexpr size_t kRingFrames = 16384u; // ~341 ms capacity (power of 2)
    static constexpr size_t kMaxLatencyFrames = 3840u; // ~80 ms cap to prevent drift buildup

    using ConsumedCallback = void (*)(uint32_t stereo_frames, void* user);

#ifdef MARIACHII_HOST_BUILD
    // The desktop player installs the device before starting any guest and
    // removes it after Shutdown joins the audio pump. The sink paces output.
    using HostSink = void (*)(void*, const int16_t* samples, size_t stereo_frames);
    static void SetHostSink(HostSink sink, void* context) {
        host_sink_ = sink;
        host_context_ = context;
    }
#endif

    Ps5AudioOut();
    ~Ps5AudioOut();

    Ps5AudioOut(const Ps5AudioOut&) = delete;
    Ps5AudioOut& operator=(const Ps5AudioOut&) = delete;

    bool Init(ConsumedCallback on_consumed = nullptr, void* user = nullptr);
    void Shutdown();

    // Appends interleaved stereo S16LE frames into the primary output ring (audout / direct, non-blocking).
    void PushStereoS16(const int16_t* interleaved_lr, size_t stereo_frames);
    // Appends interleaved stereo S16LE frames into the independent auxiliary ring (audren, non-blocking).
    void PushAuxStereoS16(const int16_t* interleaved_lr, size_t stereo_frames);
    // Clears only the auxiliary ring (e.g. when reopening the audio renderer session).
    void ClearAux();
    void CaptureGuestPcm(std::vector<int16_t>& main, std::vector<int16_t>& aux) const;
    bool RestoreGuestPcm(const std::vector<int16_t>& main, const std::vector<int16_t>& aux);
    // Zero freezes guest consumption. Higher rates advance the guest mixer
    // silently while keeping menu cues on their own real-time channel.
    void SetPlayback(unsigned speed);
    // Requests are coalesced. False means the prior grain or its callback
    // may still be running. Poll again before reading guest audio state.
    bool TrySetPlayback(unsigned speed);
    // Explicit frame stepping still needs the audio device clock and callback credits.
    void SilenceStep(bool active) { silent_step_.store(active, std::memory_order_release); }
    void MenuSound(const int16_t* samples, size_t stereo_frames);

#if defined(MARIACHII_HOST_BUILD) || (defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD))
    // Only an explicit forward capture may collect audio. The guest ticker
    // arms the recorder at a verified pause and the final Present disarms it.
    void EnableGameAudioHistory();
    bool BeginGameAudioCapture();
    void EndGameAudioCapture() { capture_audio_.store(false, std::memory_order_release); }
    void DiscardGameAudio();
    bool CopyRecentGameAudio(std::vector<int16_t>& out) const;
    bool PreviewRecentGameAudio();
    void StopGameAudioPreview();
    bool PreviewingGameAudio() const;
#endif

    // Pops up to `max_frames` interleaved stereo S16LE frames, summing active main and aux rings
    // with int16 saturation. Used by the PS5 output thread and host unit tests.
    size_t PopMixedGrain(int16_t* out_grain, size_t max_frames);

    // Optional volume scale [0.0 .. 1.0].
    void SetMasterVolume(float vol);

    bool IsRunning() const { return running_.load(std::memory_order_acquire); }
    uint64_t TotalFramesPushed() const { return frames_pushed_.load(std::memory_order_relaxed); }
    uint64_t TotalFramesOutput() const { return frames_output_.load(std::memory_order_relaxed); }
    uint64_t UnderrunGrains() const { return underrun_grains_.load(std::memory_order_relaxed); }
    uint64_t DroppedFrames() const { return frames_dropped_.load(std::memory_order_relaxed); }
    size_t BufferedFrames() const;
    size_t AuxBufferedFrames() const;
    // Sample both queues together. Leave the outputs untouched if busy.
    bool TryBufferedFrames(uint32_t& main, uint32_t& aux) const;

private:
#ifdef MARIACHII_HOST_BUILD
    friend class kernel::DisplayHandoffTest;
    inline static HostSink host_sink_ = nullptr;
    inline static void* host_context_ = nullptr;
#endif
    struct RingChannel {
        int16_t samples[kRingFrames * kChannels]{};
        size_t read_pos = 0;
        size_t write_pos = 0;
        size_t buffered = 0;

        void Reset() {
            read_pos = 0;
            write_pos = 0;
            buffered = 0;
        }
        size_t Push(const int16_t* interleaved_lr, size_t stereo_frames, size_t max_latency_frames);
        size_t Pop(int16_t* out, size_t max_frames);
    };

    void PushChannel(RingChannel& ch, const int16_t* interleaved_lr, size_t stereo_frames);
    static void* ThreadEntry(void* arg);
    void ThreadLoop();
    uint64_t RequestPlayback(unsigned speed);
    void ApplyPlaybackLocked(bool wait);

    int32_t port_handle_ = -1;
    pthread_t thread_{};
    bool thread_started_ = false;
    std::atomic<bool> running_{false};
    std::atomic<bool> silent_step_{false};
    std::atomic<bool> stop_{false};

    pthread_mutex_t pump_mtx_{};
    mutable pthread_mutex_t ring_mtx_{};
    unsigned speed_ = 1;
    // Speed in the low byte. A cancel followed by another pause must not
    // reuse a prior acknowledgment of the same speed.
    std::atomic<uint64_t> requested_playback_{1};
    std::atomic<uint64_t> applied_playback_{1};
    RingChannel menu_ring_{};
    RingChannel main_ring_{};
    RingChannel aux_ring_{};

    std::atomic<float> master_vol_{1.0f};
    std::atomic<uint64_t> frames_pushed_{0};
    std::atomic<uint64_t> frames_output_{0};
    std::atomic<uint64_t> underrun_grains_{0};
    std::atomic<uint64_t> frames_dropped_{0};

    ConsumedCallback on_consumed_ = nullptr;
    void* on_consumed_user_ = nullptr;

#if defined(MARIACHII_HOST_BUILD) || (defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD))
    // Host tests also link a common non-tester core. Keep its class layout identical.
    class GameAudioHistory* game_history_ = nullptr;
    std::atomic<bool> capture_audio_{false};
    bool HistoryPausedLocked() const;
    size_t PopOutput(int16_t* out, size_t max_frames, bool& preview);
#endif
};

} // namespace mariachii::platform
