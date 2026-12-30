// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef MARIACHII_HOST_BUILD
namespace mariachii::kernel { class DisplayHandoffTest; }
#endif

namespace mariachii::video {

struct VdecImageTarget {
    uint32_t image_id = 0;
    uint64_t addr = 0;          // guest address (CPU VA from 114/423, or GPU VA if > fastmem)
    uint64_t gpu_inval_va = 0;  // GPU VA to invalidate in TextureCache (if known)
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t pitch = 0;
    uint64_t chroma_offset = 0;
    uint64_t size = 0;
    bool is_nv12 = true;
    bool is_bgra = false;
    bool gpu_read = false;
    bool is_gpu_va = false;
};

struct VdecOutputInfo {
    uint32_t image = 0;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    uint64_t pts_us = 0;
    uint64_t frame_interval_us = 0;
    bool end = false;
};

// One clock per guest. Pausing the guest must not age the decoder's PTS,
// time out EOS, or let another session consume all the history budget.
class VideoTimeline {
public:
    VideoTimeline();
    ~VideoTimeline();
    void Pause();
    void Resume();
    void NotifyShutdown();
    int64_t Now();
    bool Paused() const { return paused_.load(std::memory_order_acquire); }
    void Wait(const std::atomic<bool>& quit);
    bool Reserve(size_t bytes);
    void Release(size_t bytes);
private:
    pthread_mutex_t mutex_{};
    pthread_cond_t changed_ = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> paused_{false};
    std::atomic<size_t> bytes_{0};
    int64_t stopped_at_ = 0, elapsed_ = 0;
};

struct VideoPacket {
    std::vector<uint8_t> data;
    uint64_t pts_us = 0;
    bool eos = false;
    uint32_t pictures = 0;
};

struct VideoPictureRef {
    uint32_t width = 0, height = 0;
    uint64_t pts_us = 0, interval_us = 0;
};

// The completion handed to the client and the fence required before
// overwriting its image are independent. Stop completes only the former.
struct VdecAvailableImage {
    uint32_t id = 0;
    bool fence_done = false, release = false;
    uint32_t syncpt = 0, value = 0;
};

// Unread output pixels already reside in guest memory. Rebuild reference
// pictures from a complete prefix rather than storing host decoder objects.
struct VdecCheckpoint {
    static constexpr size_t kMaxImages = 1024;
    static constexpr uint32_t kMaxSyncpoints = 288u;
    static constexpr size_t kMaxConfig = 128u << 10;
    static constexpr size_t kMaxHistoryBytes = 16u << 20;
    static constexpr size_t kMaxPackets = 2048;
    bool configured = false;
    std::string mime;
    std::vector<uint8_t> config;
    uint32_t width = 1280, height = 720, completed = 0, handed = 0;
    uint64_t submitted = 0, decoded = 0, last_pts = 0;
    std::vector<uint32_t> registered;
    std::vector<VdecAvailableImage> available;
    std::vector<VdecOutputInfo> outputs;
    bool active = false, clock = false, acquired = false, has_decoded_pts = false;
    uint32_t acquired_image = 0;
    uint64_t clock_age = 0, clock_pts = 0, acquired_age = 0, acquired_pts = 0;
    uint64_t acquired_presents = 0, acquired_interval = 0, last_decoded_pts = 0;
    std::vector<VideoPacket> prefix, pending;
    bool held = false;
    std::vector<VideoPictureRef> ready;
    bool ValidHistory(size_t& remaining) const;
};

// Real Switch 2 nx2:vdec software video decoder (FFmpeg libavcodec + libdav1d + libswscale).
// Supports AV1 (dav1d), VP9, VP8, and H.264/AVC on a dedicated low-priority worker thread
// (CPUs 4,6,8,10, prio 690) with bounded input backpressure (ResultDecoderBusy), PTS pacing,
// overtaken-frame dropping, and Tegra NV12/RGBA/block-linear output.
class Nx2VideoEngine {
public:
    static constexpr size_t kMaxQueuedInputs = 24u;
    static constexpr size_t kMaxDecodedAhead = 3u;

    using ResolveImageFn = bool (*)(uint32_t image_id, VdecImageTarget* out, void* user);
    using WriteGuestFn = void (*)(uint64_t guest_addr, bool is_gpu_va, const uint8_t* src, size_t len, void* user);
    using OnProgressFn = void (*)(uint32_t completed_count, bool signal_input_ready, void* user);
    // False leaves both queues intact and lets the worker check for pause or teardown.
    using WaitFenceFn = bool (*)(uint32_t syncpt, uint32_t val, void* user);
    using PitchFrameFn = void (*)(uint32_t image_id, bool wrote_pitch, void* user);

    Nx2VideoEngine();
    ~Nx2VideoEngine();

    Nx2VideoEngine(const Nx2VideoEngine&) = delete;
    Nx2VideoEngine& operator=(const Nx2VideoEngine&) = delete;

    void Init(ResolveImageFn resolve_fn, WriteGuestFn write_fn, OnProgressFn progress_fn, void* user);
    void SetTimeline(VideoTimeline* timeline) { timeline_ = timeline; }
    bool TryQuiescent() const;
    void SetWaitFenceFn(WaitFenceFn fn) { wait_fence_fn_ = fn; }
    void SetPitchFrameFn(PitchFrameFn fn) { pitch_frame_fn_ = fn; }
    void Shutdown();

    void ResetSession(uint32_t base_syncpt_val);
    void Configure(const char* codec_mime, uint32_t width, uint32_t height, uint32_t base_syncpt_val,
                   const uint8_t* config_data = nullptr, size_t config_size = 0);
    void Start();
    void Flush();
    void Stop();
    void Finalize();

    // Returns the syncpoint threshold assigned to this output buffer.
    uint32_t RegisterOrReleaseBuffer(uint32_t image_id, bool is_release, uint64_t present_count = 0,
                                     bool has_release_fence = false, uint32_t rel_syncpt = 0,
                                     uint32_t rel_val = 0);
    void UnregisterBuffer(uint32_t image_id);
    // Signals that a guest thread is actively waiting on this decoder's syncpoint.
    // Used with a 250 ms post-EOS grace window so looping movies (Flush+Start) never get
    // spurious synthetic EOS outputs, while teardown clients that wait on post-EOS released
    // buffers before calling Stop() still unblock cleanly.
    void NotifySyncptWaiter();

    // Returns false when the input queue is full (!eos && queued >= kMaxQueuedInputs) so caller
    // can reply ResultDecoderBusy (0x1c266f). Always accepts EOS packets.
    bool SubmitInput(const uint8_t* data, size_t size, uint64_t pts_us, bool eos, uint64_t* out_sub_id);

    // Returns false when no decoded frame is ready (caller replies 0x1c286f).
    bool GetOutputInfo(VdecOutputInfo* out, uint64_t present_count = 0);

    // Drains GPU VA ranges written by the decoder thread for main-GPU-thread TextureCache invalidation.
    void DrainTextureInvalidations(std::vector<std::pair<uint64_t, uint64_t>>& out);
    // Drains GPU VA ranges written in Switch 2 native block-linear GOB order by the decoder thread.
    void DrainNativeOrderWrites(std::vector<std::pair<uint64_t, uint64_t>>& out);

    bool CaptureQuiescent(VdecCheckpoint* out = nullptr, size_t* history_budget = nullptr) const;
    // Polled between packets by the private restore worker. Must not block.
    using CancelFn = bool (*)(const void*);
    bool RestoreQuiescent(const VdecCheckpoint& in, CancelFn canceled = nullptr, const void* user = nullptr);
    bool HasInputRoom() const;
    std::optional<bool> TryHasInputRoom() const;
    uint32_t CompletedSyncpt() const { return syncpt_cur_.load(std::memory_order_acquire); }
    uint32_t HandedSyncpt() const { return handed_.load(std::memory_order_acquire); }
    uint64_t DecodedFrames() const { return frames_decoded_.load(std::memory_order_relaxed); }
    std::string FormatDebugState() const;
#ifdef MARIACHII_HOST_BUILD
    friend class mariachii::kernel::DisplayHandoffTest;
    void TestStepPostEosDrainForUnitTest(bool force_elapsed);
    size_t TestOutputCount() const;
    bool TestSyncptWaiterPending() const;
    size_t TestFreeImgCount() const;
#endif

private:
    bool HasInputRoomLocked() const;
    using InputPacket = VideoPacket;
    int64_t NowUs() const;
    void ResetHistory(bool safe);
    void KeepPacket(InputPacket&& pkt, size_t pictures);

    struct DecodedPic {
        void* av_frame = nullptr; // AVFrame* on PS5 build, nullptr for synthetic EOS / host stub
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t pts_us = 0;
        uint64_t frame_interval_us = 0;
        bool end = false;
    };

    static void* WorkerEntry(void* arg);
    void WorkerLoop();
    void FreePic(DecodedPic& p);
    void CompleteHandedLocked();
    void WriteDecodedFrame(const DecodedPic& pic, uint32_t image_id,
                           uint32_t* out_w, uint32_t* out_h,
                           void** io_sws, std::vector<uint8_t>& scratch,
                           std::vector<uint8_t>& tiled);

    ResolveImageFn resolve_fn_ = nullptr;
    WriteGuestFn write_fn_ = nullptr;
    OnProgressFn progress_fn_ = nullptr;
    WaitFenceFn wait_fence_fn_ = nullptr;
    PitchFrameFn pitch_frame_fn_ = nullptr;
    void* user_ = nullptr;

    pthread_t worker_{};
    bool worker_started_ = false;
    mutable pthread_mutex_t mtx_{};
    pthread_cond_t cv_ = PTHREAD_COND_INITIALIZER;

    std::atomic<bool> quit_{false};
    VideoTimeline* timeline_ = nullptr;
    std::vector<InputPacket> history_;
    size_t history_bytes_ = 0;
    bool history_valid_ = true;
    bool rebuilding_ = false;
    size_t rebuild_tail_ = 0;
    CancelFn cancel_rebuild_ = nullptr;
    const void* cancel_user_ = nullptr;
    bool running_ = false;
    bool flush_req_ = false;
    bool worker_busy_ = false;
    bool publishing_ = false;
    bool flushing_ = false;
    uint64_t flush_gen_ = 0;
    bool stream_ended_ = false;
    bool end_queued_ = false;
    bool syncpt_waiter_pending_ = false;
    int64_t eos_reached_us_ = 0;
    std::string codec_mime_;
    std::vector<uint8_t> config_data_;
    bool config_sent_ = false;
    uint32_t width_ = 1280u;
    uint32_t height_ = 720u;

    std::atomic<uint32_t> handed_{0};
    std::atomic<uint32_t> syncpt_cur_{0};
    std::atomic<uint64_t> submitted_count_{0};
    std::atomic<uint64_t> frames_decoded_{0};
    uint64_t frames_out_ = 0;
    uint64_t frames_dropped_ = 0;
    static constexpr uint64_t kPacedPresents = 2u;
    static constexpr int64_t kPauseGapUs = 500000ll;
    static constexpr int64_t kMaxCatchUpUs = 500000ll;

    bool has_clock_ = false;
    int64_t clock_host0_us_ = 0;
    uint64_t clock_pts0_us_ = 0;
    uint64_t last_pts_us_ = 0;
    bool has_last_decoded_pts_ = false;
    uint64_t last_decoded_pts_us_ = 0;
    bool has_acquired_img_ = false;
    uint32_t acquired_img_ = 0;
    int64_t last_acquire_host_us_ = 0;
    uint64_t last_acquire_pts_us_ = 0;
    uint64_t last_acquire_presents_ = 0;
    uint64_t last_acquire_interval_us_ = 0;

    std::deque<InputPacket> inputs_;
    std::optional<InputPacket> held_input_;
    std::deque<DecodedPic> decoded_;
    std::vector<uint32_t> registered_imgs_;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> release_fences_;
    struct FreeImg {
        uint32_t id = 0;
        bool fence_done = false;
    };
    std::deque<FreeImg> free_imgs_;
    std::deque<VdecOutputInfo> outputs_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_tex_invals_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_native_order_writes_;
};

} // namespace mariachii::video
