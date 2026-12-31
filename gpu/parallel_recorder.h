// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"
#include "gpu/arena_allocator.h"
#include "gpu/attachment.hpp"
#include "gpu/bindless_demand.h"
#include "gpu/pipeline_index.h"
#include "gpu/debug_server.h"
#include "gpu/capture_reads.h"
#include "gpu/draw_packet.h"
#include "gpu/frame_limits.h"
#include "gpu/image_registry.h"
#include "gpu/image_history.h"
#include "gpu/memory_version.h"
#include "gpu/ssbo_read_watch.h"
#include "gpu/pending_views.h"
#include "gpu/storage_span.h"
#include "gpu/storage_writes.h"
#include "gpu/tegra_regs.h"
#include "gpu/texture_cache.h"
#include "gpu/ubo_ring.h"
#include "gpu/vk_context.h"
#include "gpu/worker_completion.h"
#include "platform/hot_config.h"
#include "platform/ps5/video_out.h"
#include "shader/pipeline_cache.h"

namespace mariachii::ui {
class PerfOverlay;
struct GameBackdrop;
}

#include <algorithm>
#include <deque>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef MARIACHII_HOST_BUILD
namespace mariachii::kernel { class DisplayHandoffTest; }
#endif

namespace mariachii::gpu {

class DepthReservation;


// Graphics BDA tables use one address-ordered list per priority.
// Higher `prio` wins; ties break by smaller `gva`, then larger `(gend - gva)`.
struct BdaSpanEntry {
    uint64_t gva = 0ull;
    uint64_t gend = 0ull;
    uint64_t bda = 0ull;
    uint8_t prio = 0u;
};

struct BdaMergeScratch {
    std::vector<BdaSpanEntry> layer;
    std::vector<BdaSpanEntry> combined;
};

struct BdaSpanDedupSlot {
    uint64_t gva;
    uint32_t index;
    uint32_t epoch;
};

// Workers own full 32-draw words. Keep the guest pointer walk in draw order
// without searching every pipeline a second time after the workers join.
struct SnapshotDrawReads {
    struct Index {
        std::vector<uint32_t> words;
        bool enabled = false;

        void Begin(size_t n, bool collect) {
            enabled = collect;
            if (collect) words.assign((n + 31u) / 32u, 0u);
        }
        void Add(uint32_t di) {
            if (enabled) words[di >> 5] |= 1u << (di & 31);
        }
        size_t Next(size_t i, size_t n) const {
            if (!enabled || i >= n) return i;
            size_t word = i >> 5;
            uint32_t bits = words[word] & (UINT32_MAX << (i & 31));
            while (!bits) {
                if (++word == words.size()) return n;
                bits = words[word];
            }
            return word * 32u + static_cast<unsigned>(__builtin_ctz(bits));
        }
    } fills, feedback;

    void Begin(size_t n, bool collect, bool collect_feedback = false) {
        fills.Begin(n, collect);
        feedback.Begin(n, collect_feedback);
    }
    void AddFill(uint32_t di) { fills.Add(di); }
    size_t NextFill(size_t i, size_t n) const { return fills.Next(i, n); }

    // Bindless demand reads draw descriptors. Pointer fills can dereference
    // uniforms and change guest bytes. An existing indirect IB can be rebound.
    static bool NeedsBindings(bool bindless, bool fill, bool indirect_ib) {
        return bindless || fill || indirect_ib;
    }
};

// Preflight owns disjoint draws. Only streams explicitly left to GPU
// aliases may need a guest snapshot when the texture workers have joined.
struct SkippedVertexStreams {
    std::vector<uint16_t> masks;

    void Begin(size_t count) { masks.assign(count, 0u); }
    void Mark(size_t di, uint32_t s) {
        masks[di] |= static_cast<uint16_t>(1u << s);
    }
    template<class Copy>
    void SnapshotMissing(size_t n, const DrawResources* resources, Copy copy) {
        for (size_t i = 0, count = n < masks.size() ? n : masks.size(); i < count; ++i) {
            if (masks[i] == 0u) continue;
            const auto& dr = resources[i];
            uint32_t missing = masks[i] & dr.vb_valid_mask & ~dr.vb_in_ssbo_mask;
            while (missing) {
                const auto s = static_cast<uint32_t>(__builtin_ctz(missing));
                missing &= missing - 1u;
                if (dr.host_vb_off[s] == UINT64_MAX) copy(i, s);
            }
        }
        masks.clear();
    }
};

// One texture worker owns a chunk from assignment through alias resolution.
// Only point tests are reusable. Stream lengths, snapshots and pass order
// must still be checked on every positive result.
struct VbPointChecks {
    static constexpr uint32_t kChunk = 128;
    struct Result {
        uint16_t misses, possible;
        void Record(uint32_t s, bool may_hit) {
            (may_hit ? possible : misses) |= static_cast<uint16_t>(1u << s);
        }
    };
    Result draws[kChunk];
    uint64_t prev_vb_gva[kMaxVbStreams]{};
    uint32_t valid = 0, hits = 0;

    template<class Probe>
    bool MayHit(uint32_t stream, uint64_t address, Probe probe) {
        const uint32_t bit = 1u << stream;
        if ((valid & bit) && prev_vb_gva[stream] == address) return (hits & bit) != 0;
        prev_vb_gva[stream] = address;
        valid |= bit;
        const bool hit = probe(address);
        hits = (hits & ~bit) | (hit ? bit : 0);
        return hit;
    }
};

struct FrameTimings {
    double cpu_record_ms = 0.0;
    double cpu_submit_wait_ms = 0.0;
    double gpu_busy_ms = 0.0;
    double acquire_ms = 0.0;
    double present_ms = 0.0;
    uint32_t draws_recorded = 0;
    uint32_t passes_recorded = 0;
    uint64_t submit_serial = 0;
    uint64_t blit_source_serial = 0;
    bool ok = false;
};

// Stage 2 GPU Backend Prototype:
// - VK_EXT_descriptor_buffer (zero vkUpdateDescriptorSets)
// - VK_KHR_dynamic_rendering
// - 4 persistent worker pthreads pinned to CCX 1 (CPUs 4..7), each with its own VkCommandPool
//   recording Secondary Command Buffers in parallel across render passes.
class ParallelRecorder {
public:
    static constexpr uint32_t kMaxWorkers = 4;
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr uint32_t kMaxPassesPerFrame = frame_limits::kMaxPassesPerFrame;
    static constexpr uint32_t kMaxSecChunksPerFrame = 4352;
    static constexpr uint32_t kMaxSecCbsPerWorker = kMaxSecChunksPerFrame;
    static constexpr uint32_t kSecCbAllocBatch = 16;
    static constexpr uint32_t kRtWidth = frame_limits::kRtWidth;
    static constexpr uint32_t kRtHeight = frame_limits::kRtHeight;
    static constexpr uint32_t kDefaultRtDimW = 2560;
    static constexpr uint32_t kDefaultRtDimH = 1440;
    static constexpr uint32_t kMaxRtDimW = frame_limits::kMaxRtDimW;
    static constexpr uint32_t kMaxRtDimH = frame_limits::kMaxRtDimH;
    static constexpr uint32_t kBindlessTicSlots = 65536u;
    static constexpr uint32_t kBindlessTscSlots = 4096u;

    ParallelRecorder() = default;
    ~ParallelRecorder() { Shutdown(); }

    bool Init(VkContext* ctx, uint64_t program_id = 0);
#ifdef MARIACHII_HOST_BUILD
    friend struct MipFeedbackTest;
    friend struct CubemapCopyTest;
    friend struct IndexedVbTest;
    friend struct DeferredGwGrowthTest;
    friend class mariachii::kernel::DisplayHandoffTest;
    size_t replay_staging_bytes = 0;
    bool replay_compare_targets = false;
    bool replay_mesh_reserve = false;
    // Optional host presenter. The pixels are borrowed only for the duration of the call.
    using HostPresent = void (*)(void*, const uint32_t*, VkFormat);
    HostPresent host_present = nullptr;
    void* host_present_context = nullptr;
    struct DepthWindow {
        uint32_t pass = UINT32_MAX, first = 0, step = 0, count = 0;
        bool color = false;
        bool Contains(uint32_t p, uint32_t done) const {
            return p == pass && done >= first && step && (done - first) % step == 0 &&
                   (done - first) / step < count;
        }
    } replay_depth;
    struct TestInlineResolve {
        uint32_t pass_index = UINT32_MAX;
        VkImageView resolve_view = VK_NULL_HANDLE;
        VkResolveModeFlagBits resolve_mode = VK_RESOLVE_MODE_NONE;
        VkAttachmentStoreOp store_op_override = VK_ATTACHMENT_STORE_OP_MAX_ENUM;
    } test_inline_resolve_;
    uint32_t last_frame_render_splits_ = 0u;
    uint32_t LastFrameRenderSplits() const { return last_frame_render_splits_; }
    void ResetReplayState(const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*), void* user);
    struct AliasingTortureInfo {
        uint64_t rt_alias_va = 0ull;
        uint64_t ssbo_alias_va = 0ull;
        bool injected_rt = false;
        bool injected_ssbo = false;
    };
    AliasingTortureInfo InjectReplayAliasingTorture(
        const struct MframeData& mf, const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*),
        void* user, uint64_t (*translate_span)(uint64_t, uint64_t*, void*));
#endif
    void Shutdown();

    DeviceBumpBuffer& UboRing() { return ubo_ring_; }
    DeviceBumpBuffer& VtxRing() { return vtx_ring_; }
    const DeviceBumpBuffer& VtxRing() const { return vtx_ring_; }
    size_t DescriptorStride() const { return desc_stride_; }
    uint32_t LastFrameClampedIndirectCount() const { return last_ind_clamped_count_; }
    void SetStaticVtxBankUsage(size_t bank_size, size_t used0, size_t used1) {
        static_vtx_bank_size_.store(bank_size, std::memory_order_relaxed);
        static_vtx_bank_used_[0].store(used0, std::memory_order_relaxed);
        static_vtx_bank_used_[1].store(used1, std::memory_order_relaxed);
    }

    // Records and executes one frame on a single primary CB (baseline comparison).
    FrameTimings RenderFrameSingleThread(const std::vector<PassBatch>& passes,
                                         const std::vector<DrawPacket>& draws);

    // Records and executes one frame across `worker_count` (1..4) CCX-1 workers
    // writing into parallel Secondary Command Buffers + shared VK_EXT_descriptor_buffer.
    // If `ctx_->has_swapchain` and `present_wsi` is true, renders ZERO-COPY directly into
    // VK_KHR_swapchain and calls vkQueuePresentKHR (zero CPU readback / zero CPU swizzle!).
    FrameTimings RenderFrameParallel(const std::vector<PassBatch>& passes,
                                     const std::vector<DrawPacket>& draws,
                                     uint32_t worker_count = kMaxWorkers,
                                     platform::VideoOut* present_out = nullptr,
                                     bool present_wsi = false,
                                     const std::vector<DrawResources>* draw_res = nullptr,
                                     const std::vector<ComputeDispatchPacket>* computes = nullptr,
                                     const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                                     const std::vector<uint8_t>* inline_copy_data = nullptr,
                                     const OccQueryFrame* occ_queries = nullptr);

    using TranslateSpanFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, void* user);
    using TranslateSpanWorkerFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id, void* user);
    using VbAssignRangeFn = void (*)(uint32_t begin, uint32_t end, void* user, VbPointChecks* points);
    void SetPendingVbAssign(VbAssignRangeFn fn, void* user) {
        pending_vb_assign_fn_ = fn;
        pending_vb_assign_user_ = user;
    }

    void SetCaptureReads(CaptureReads* reads) { capture_reads_ = reads; }
    using SafeReadGuestCpuFn = bool (*)(uint64_t cpu_va, void* dst, size_t bytes, void* user);
    void SetSafeReadGuestCpu(SafeReadGuestCpuFn fn, void* user) {
        safe_read_guest_cpu_ = fn;
        safe_read_guest_cpu_user_ = user;
    }
    void CollectCaptureInputs(struct MframeCaptureInput& input);
    void SetOpenSourceDriver(bool v) { open_source_driver_ = v; }
    bool OpenSourceDriver() const { return open_source_driver_; }
    enum class HistoryMode { Diagnostic, Checkpoint };
    bool CaptureImageHistory(ImageHistorySink sink, void* user,
                             size_t max_total_bytes = SIZE_MAX,
                             uint64_t priority_rt_va = 0ull,
                             HistoryMode mode = HistoryMode::Diagnostic);
    bool TransferTextureHistory(VkImage image, const ImageHistory& descriptor, TextureHistoryTransfer transfer,
                                void* user, bool upload, const uint8_t* resident);
    bool CaptureTextures(class MframeStream& stream, std::unordered_set<uint64_t>* seen_tex_keys = nullptr);
    bool RestoreTextures(const struct MframeData& frame, bool incremental = false);
    bool RestoreStorage(const struct MframeData& frame,
                        const uint8_t* fastmem_base = nullptr,
                        TranslateSpanWorkerFn translate_span_ts = nullptr,
                        void* translate_user = nullptr);
#ifdef MARIACHII_HOST_BUILD
    bool ApplyReplayImageInputs(const std::vector<ImageHistoryRecord>& records);
    void ApplyReplayStorageInputs(const struct MframeData& frame, const uint8_t* fastmem,
                                  TranslateSpanWorkerFn translate, void* user);
    uint32_t ApplyReplayCpuSsboPatches(const struct MframeData& frame);
#endif
    void CollectBindings(const std::vector<DrawPacket>& draws, const std::vector<ComputeDispatchPacket>& computes,
                         std::vector<struct MframeBinding>& bindings,
                         const std::vector<PassBatch>* passes = nullptr) const;
    void SetFrameProbes(std::vector<struct MframeProbe>* probes) { frame_probes_ = probes; }
    bool RestoreImageHistory(const std::vector<ImageHistoryRecord>& records);
    bool RestoreImageHistoryStream(ImageHistoryHeaderSource next_hdr,
                                   ImageHistoryBytesReader read_bytes,
                                   void* user,
                                   uint32_t* out_stripes = nullptr,
                                   uint64_t* out_bytes = nullptr);
    bool CaptureGpuWrittenSsbos(GpuSsboSink sink, void* user,
                                size_t max_total_bytes = SIZE_MAX,
                                uint32_t* out_count = nullptr,
                                uint64_t* out_bytes = nullptr,
                                const uint8_t* fastmem_base = nullptr,
                                TranslateSpanWorkerFn translate_span_ts = nullptr,
                                void* translate_user = nullptr);
    bool RestoreGpuWrittenSsbosStream(GpuSsboHeaderSource next_hdr,
                                      GpuSsboBytesReader read_bytes,
                                      void* user,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanWorkerFn translate_span_ts,
                                      void* translate_user,
                                      uint32_t* out_count = nullptr,
                                      uint64_t* out_bytes = nullptr);
    static constexpr size_t kGwBloomWords = 512;
    static constexpr size_t kRecGwBloomWords = 1024;
    static inline void GwBloomInsert(uint64_t bloom[kRecGwBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 65535u);
        const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 65535u;
        bloom[h1 >> 6] |= (1ull << (h1 & 63u));
        bloom[h2 >> 6] |= (1ull << (h2 & 63u));
    }
    static inline bool GwBloomMayContain(const uint64_t bloom[kRecGwBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 65535u);
        if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
        const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 65535u;
        return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
    }

    void CopyGpuWrittenFilter(uint64_t out_bloom[kGwBloomWords], bool* out_all,
                              uint64_t* out_min_g, uint64_t* out_max_e,
                              std::vector<std::pair<uint64_t, uint64_t>>& out_ranges, bool next_frame = false) {
        RefreshGpuWrittenRanges();
        for (size_t i = 0; i < kGwBloomWords; ++i) {
            out_bloom[i] = gpu_written_bloom_[i] | gpu_written_bloom_[i + kGwBloomWords];
        }
        if (out_all) *out_all = gpu_written_bloom_all_;
        if (out_min_g) *out_min_g = gpu_written_min_g_;
        if (out_max_e) *out_max_e = gpu_written_max_e_;
        out_ranges.clear();
        out_ranges.reserve(gpu_written_ranges_.size());
        for (const auto& r : gpu_written_ranges_) {
            if (next_frame && r.end - r.gva < 4096u &&
                ssbo_entries_[r.entry_idx].last_used_frame + 16u < static_cast<uint32_t>(gpu_submit_seq_ + 2u)) continue;
            out_ranges.emplace_back(r.gva, r.end);
        }
    }

    bool MayPointHitGpuWrittenFast(uint64_t gva) const noexcept {
        if (gpu_written_ranges_.empty() || gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) {
            return false;
        }
        return gpu_written_bloom_all_ || GwBloomMayContain(gpu_written_bloom_, gva & ~0xFFFFull);
    }

    bool IsActiveGpuWrittenVbRange(uint64_t gva, uint32_t bytes) const {
        if (bytes == 0u || gpu_written_ranges_.empty() ||
            gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) {
            return false;
        }
        if (!gpu_written_bloom_all_ && !GwBloomMayContain(gpu_written_bloom_, gva & ~0xFFFFull)) {
            return false;
        }
        const GpuSsboRange* r = FindCoveringGpuWrittenRange(gva, bytes);
        if (r == nullptr || r->xfb_only || r->hva < ssbo_pool_.GpuBase() ||
            r->entry_idx >= ssbo_entries_.size()) {
            return false;
        }
        const auto& e = ssbo_entries_[r->entry_idx];
        const uint32_t next_cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        return e.gpu_written && e.host_va[0] != 0ull && (e.last_used_frame + 8u >= next_cf);
    }
    void NoteSkippedGwVbThisFrame(size_t draw, uint32_t stream) noexcept {
        skipped_vbs_.Mark(draw, stream);
    }
    void ResetSkippedGwVbThisFrame(size_t count) { skipped_vbs_.Begin(count); }

    uint64_t WsiFramesPresented() const { return wsi_frames_presented_; }
    // Counts successful guest QueuePresent calls, excluding enqueued work, offscreen frames and menu flips.
    uint64_t AcceptedPresents() const { return accepted_presents_.load(std::memory_order_acquire); }
    void SetGpuTlbEpoch(uint64_t ep) { cur_tlb_epoch_ = ep; }
    void SetPresentSurface(uint64_t rt_va, uint32_t shown_w, uint32_t shown_h, bool flip_v) {
        present_rt_va_ = rt_va;
        present_crop_w_ = shown_w;
        present_crop_h_ = shown_h;
        present_flip_v_ = flip_v;
    }
    uint64_t PresentRtVa() const { return present_rt_va_; }
    uint32_t PresentCropW() const { return present_crop_w_; }
    uint32_t PresentCropH() const { return present_crop_h_; }
    bool PresentFlipV() const { return present_flip_v_; }
    void SetPresentCrop(uint32_t shown_w, uint32_t shown_h, bool flip_v) {
        SetPresentSurface(0ull, shown_w, shown_h, flip_v);
    }
    enum class SlotFenceWaitResult : uint8_t {
        Timeout = 0,
        Signaled = 1,
        StaleOrCompleted = 2,
    };
    static constexpr uint32_t kUboSlots = DeviceBumpBuffer::kMaxSlots;
    void BeginFrameSlot(uint32_t slot, uint32_t ubo_slot = UINT32_MAX);
    bool PollSlotFence(uint32_t slot);
    bool IsSlotFenceSubmitted(uint32_t s) const {
        return s < kFramesInFlight && __atomic_load_n(&fence_submitted_[s], __ATOMIC_ACQUIRE);
    }
    uint64_t SlotFenceGen(uint32_t s) const {
        if (s >= kFramesInFlight) return 0ull;
        const uint64_t g = fence_submit_gen_[s].load(std::memory_order_acquire);
        return ((g & 1ull) == 0ull) ? g : 0ull;
    }
    SlotFenceWaitResult WaitSlotFenceHandle(uint32_t s, uint64_t expected_gen, uint64_t timeout_ns);
    bool HasPendingOccQueries(uint32_t slot) const { return slot < kFramesInFlight && !pending_occ_queries_[slot].empty(); }
    bool HasSameFrameOccRead(uint32_t slot) const { return slot < kFramesInFlight && slot_has_same_frame_occ_[slot]; }
    bool HasPrevFrameOccRead(uint32_t slot) const { return slot < kFramesInFlight && slot_has_prev_frame_occ_[slot]; }
    bool HasPendingSsboReadbacks(uint32_t slot) const { return slot < kFramesInFlight && !pending_ssbo_readback_[slot].empty(); }
    bool HasCpuVisibleSsboReadbacks(uint32_t slot) const {
        if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
        return pending_ssbo_has_cpu_visible_[slot];
    }
    bool HasPendingDmaSsboReadbacks(uint32_t slot) const {
        if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
        return pending_ssbo_has_dma_rb_[slot];
    }
    bool HasPrevFrameSsboReadbacks(uint32_t slot) const {
        if (slot >= kFramesInFlight || pending_ssbo_readback_[slot].empty()) return false;
        return pending_ssbo_has_prev_frame_read_[slot];
    }
    void NoteFrameCpuProdMs(double cpu_prod_ms, double gpu_busy_ms = 0.0) {
        const double s = (cpu_prod_ms < 0.0) ? 0.0 : ((cpu_prod_ms > 25.0) ? 25.0 : cpu_prod_ms);
        const double g = (gpu_busy_ms < 0.0) ? 0.0 : ((gpu_busy_ms > 25.0) ? 25.0 : gpu_busy_ms);
        const double tot = (s + g > 35.0) ? 35.0 : (s + g);
        ema_cpu_prod_ms_ = (ema_cpu_prod_ms_ <= 0.0) ? s : (ema_cpu_prod_ms_ * 0.85 + s * 0.15);
        ema_serial_ms_ = (ema_serial_ms_ <= 0.0) ? tot : (ema_serial_ms_ * 0.85 + tot * 0.15);
        if (!passive_overlap_active_) {
            const bool over_budget = (s > 11.2) || (s >= 2.0 && tot > 14.8);
            if (over_budget) {
                high_cpu_prod_streak_ = (high_cpu_prod_streak_ + 2u <= 16u) ? (high_cpu_prod_streak_ + 2u) : 16u;
                if (high_cpu_prod_streak_ >= 8u &&
                    (ema_cpu_prod_ms_ > 9.5 || ema_serial_ms_ > 13.5 || s > 14.0)) {
                    passive_overlap_active_ = true;
                    low_cpu_prod_streak_ = 0u;
                    platform::Log("gpu_sync: passive_overlap=ON (ema_cpu_prod=%.2f ms, ema_serial=%.2f ms, sample=%.2f+%.2f ms)",
                                  ema_cpu_prod_ms_, ema_serial_ms_, s, g);
                }
            } else if (high_cpu_prod_streak_ > 0u) {
                --high_cpu_prod_streak_;
            }
        } else {
            if (ema_cpu_prod_ms_ < 7.0 && ema_serial_ms_ < 12.0) {
                if (++low_cpu_prod_streak_ >= 30u) {
                    passive_overlap_active_ = false;
                    flush_deferred_gpu_only_ = true;
                    high_cpu_prod_streak_ = 0u;
                    platform::Log("gpu_sync: passive_overlap=OFF (ema_cpu_prod=%.2f ms, ema_serial=%.2f ms)",
                                  ema_cpu_prod_ms_, ema_serial_ms_);
                }
            } else {
                low_cpu_prod_streak_ = 0u;
            }
        }
    }
    void ResetPassiveOverlapState() {
        ema_cpu_prod_ms_ = 0.0;
        ema_serial_ms_ = 0.0;
        high_cpu_prod_streak_ = 0u;
        low_cpu_prod_streak_ = 0u;
        if (passive_overlap_active_) flush_deferred_gpu_only_ = true;
        passive_overlap_active_ = false;
    }
    bool PassiveOverlapActive() const { return passive_overlap_active_; }
    void TestSetPassiveOverlap(bool on) { passive_overlap_active_ = on; }
    double EmaCpuProdMs() const { return ema_cpu_prod_ms_; }
    bool FrameCpuReadSsboComputeBound(uint32_t slot, uint32_t* out_first_cs, uint32_t* out_last_cs) const {
        if (slot >= kFramesInFlight || slot_cpu_rb_first_cs_[slot] == UINT32_MAX) return false;
        if (out_first_cs != nullptr) *out_first_cs = slot_cpu_rb_first_cs_[slot];
        if (out_last_cs != nullptr) *out_last_cs = slot_cpu_rb_last_cs_[slot];
        return true;
    }
    // Guest-visible writes can finish before the WSI tail. This does not
    // release a command buffer, an allocation, or a swapchain image.
    bool GuestWritesReady(uint32_t slot, uint64_t generation);
    bool CpuRbEventReady(uint32_t slot) const;
    // Waits for the mid-frame CPU-readback VkEvent (or full slot fence if already complete /
    // after max_event_wait_ns fallback) so on_guest_snap_done never blocks for the full-frame
    // GPU tail when an early mid-frame cut-point is armed.
    bool WaitMidFrameCpuRbOrFence(uint32_t slot, uint64_t max_event_wait_ns = 6'000'000ull);
    bool HasMidFrameCpuRb(uint32_t slot) const {
        return slot_has_mid_frame_cpu_rb_[slot & 1u].load(std::memory_order_acquire);
    }
    bool SlotOccReadyAtMidRb(uint32_t slot) const {
        return slot_occ_ready_at_mid_rb_[slot & 1u].load(std::memory_order_acquire);
    }
    void ClearCpuRbEventArmed(uint32_t slot) {
        cpu_rb_event_armed_[slot & 1u].store(false, std::memory_order_release);
    }
    uint64_t LastKnownGpuBusyNs() const {
        return last_known_gpu_busy_ns_.load(std::memory_order_relaxed);
    }
    uint64_t SlotGpuBusyNs(uint32_t slot) const {
        const uint64_t v = slot_gpu_busy_ns_[slot & 1u].load(std::memory_order_relaxed);
        return (v != 0ull) ? v : LastKnownGpuBusyNs();
    }
    uint64_t LastKnownGameGpuBusyNs() const {
        const uint64_t v = last_known_game_gpu_busy_ns_.load(std::memory_order_relaxed);
        return (v != 0ull) ? v : LastKnownGpuBusyNs();
    }
    uint64_t SlotGameGpuBusyNs(uint32_t slot) const {
        const uint64_t v = slot_game_gpu_busy_ns_[slot & 1u].load(std::memory_order_relaxed);
        return (v != 0ull) ? v : LastKnownGameGpuBusyNs();
    }
    bool PollSlotReadbacks(uint32_t slot);
    bool HasPendingCopyReadbacks(uint32_t slot) const {
        return slot < kFramesInFlight && !pending_copy_readback_[slot].empty();
    }
    bool HasExplicitCopyReadbacks(uint32_t slot) const {
        if (slot >= kFramesInFlight) return false;
        for (const auto& cr : pending_copy_readback_[slot]) {
            if (cr.gpu_rb_mark_only == 0u) return true;
        }
        return false;
    }
    bool HasGwDmaReadback(uint32_t slot) const {
        return slot < kFramesInFlight && slot_has_gw_dma_rb_[slot];
    }
    void TrimIdleUboChunks();
    void SetDeferPostSubmitMaintenance(bool defer) { defer_post_submit_maint_ = defer; }
    void RunPostSubmitMaintenance(bool allow_ubo_trim);
    using QueryMapMetaFn = bool (*)(uint64_t gpu_va, GpuMapMeta* out_meta, void* user);
    void SetQueryMapMetaCallback(QueryMapMetaFn fn, void* user) {
        query_map_meta_fn_ = fn;
        query_map_meta_user_ = user;
    }
    void SetReadWatcher(SsboReadWatcher* watcher) { read_watcher_ = watcher; }
    bool HasActiveReadWatcher() const { return read_watcher_ != nullptr && !read_watcher_->Overflowed(); }
    MemoryVersionTable& MemoryVersions() { return mem_versions_; }
    const MemoryVersionTable& MemoryVersions() const { return mem_versions_; }
    bool HasStagedSsboDeltas() const {
        if (!deferred_gw_growths_.empty()) return true;
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            if (worker_ssbo_scratch_[w].entry_count > 0u) return true;
        }
        return false;
    }
    void ReclaimCompletedSlotMemory(uint32_t slot) {
        if (slot >= kFramesInFlight || IsSlotFenceSubmitted(slot)) return;
        const uint64_t gen = slot_gen_[slot];
        if (gen == 0ull) return;
        mem_versions_.ReclaimCompletedSlot(slot, gen, [&](uint64_t off, uint32_t bytes) {
            if (bytes > 0u) ssbo_alloc_.Free(off, bytes);
        });
    }
    void CompleteSlotFence(uint32_t slot);
    void FlushDeferredPrevDrain();
    uint64_t LastResolveFenceWaitNs() const { return last_resolve_fence_wait_ns_; }
    void WaitAllInFlight() {
        FlushDeferredPrevDrain();
        if (!initialized_ || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE) return;
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            CompleteSlotFence(f);
        }
    }
    void DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                            const uint8_t* fastmem_base,
                                            uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                            void* user,
                                            TranslateSpanWorkerFn translate_span_ts = nullptr,
                                            bool prof_log = false,
                                            double fence_ms = 0.0,
                                            uint64_t guest_now_ns = 0ull,
                                            bool drain_ssbos = true,
                                            bool concurrent_guest = false,
                                            bool priority_only = false,
                                            bool allow_parallel = true);
    void DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                     uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                     void* user,
                                     TranslateSpanWorkerFn translate_span_ts = nullptr,
                                     bool prof_log = false,
                                     double fence_ms = 0.0,
                                     uint64_t guest_now_ns = 0ull);
    // Commits staged 4 KiB page deltas for single-buffered large RO SSBOs into ssbo_pool_.
    // Must be called after CompleteSlotFence(prev_slot) so in-flight GPU reads of Frame F-1 finish first.
    void CommitStagedSsboDeltas();
    size_t UboSliceSize() const {
        return DeviceBumpBuffer::SliceBytes(ubo_ring_.Capacity(), kUboSlots);
    }
    uint64_t DefaultUboVa() const {
        return ubo_ring_.GpuBase() + static_cast<uint64_t>(cur_ubo_slot_) * UboSliceSize();
    }
    uint32_t CurrentSlot() const { return cur_slot_; }
    uint32_t CurrentUboSlot() const { return cur_ubo_slot_; }
    void WaitIdle() {
        FlushPendingPresents();
        if (initialized_ && ctx_ != nullptr && ctx_->device != VK_NULL_HANDLE) {
            ctx_->LockQueue();
            ctx_->WaitDevice();
            ctx_->UnlockQueue();
        }
    }
    void PurgeForSceneTransition(const uint8_t* fastmem_base,
                                 uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                 void* user);

    // Resolves or compiles a real Switch 2 (VS, FS) pair into a RADV ACO VkPipeline ID (0 on fallback/async pending).
    uint32_t ResolveSwitch2Pipeline(const uint8_t* fastmem_base,
                                    uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                    void* user,
                                    const uint32_t* vtx_attrib_regs = nullptr,
                                    const uint32_t* vb_stride = nullptr,
                                    uint32_t topology = 4u,
                                    uint32_t draw_flags = 0u,
                                    bool is_swapchain = false,
                                    const DrawResources* dr = nullptr,
                                    uint32_t color_att_count = 1u,
                                    VkFormat color_fmt_override = VK_FORMAT_UNDEFINED,
                                    const VkFormat* color_fmts = nullptr,
                                    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                    bool allow_async = false,
                                    uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr,
                                    uint8_t msaa_samples = 1u,
                                    bool zeta_has_stencil = true);

    struct AsyncPublishedPipe {
        uint32_t pipe_id = 0;
        uint64_t vs_key = 0;
        uint64_t gs_key = 0;
        uint64_t fs_va = 0;
    };
    enum class AsyncDrainMode : uint8_t { PollOnly = 0, WaitSync = 1, WaitAll = 2 };
    size_t DrainCompletedAsyncPipelines(std::vector<AsyncPublishedPipe>* out_published = nullptr,
                                        AsyncDrainMode mode = AsyncDrainMode::WaitSync);
    void BeginPendingPipelineBuilds();
    void FinalizePendingPipelines(uint32_t frame_draws = 0u);
    void DrainCompletedBgAco();
    using TranslateVaFn = uint64_t (*)(uint64_t, void*);
    uint32_t InvalidateShaderByVa(uint64_t gpu_va, uint32_t* out_gfx_evicted = nullptr);
    void MarkShaderCacheInvalidated() { shader_cache_inval_requested_ = true; }
    void RecordShaderCodeStamp(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* fastmem_base,
                               TranslateVaFn translate_va = nullptr, void* user = nullptr,
                               bool is_compute = false, bool is_maxwell = false);
    uint32_t VerifyCachedShaders(const uint8_t* fastmem_base, TranslateVaFn translate_va, void* user,
                                 bool force_check = false, uint32_t* out_gfx_evicted = nullptr);
    void SetBgAsyncAcoEnabled(bool enabled);
    size_t BgAcoPendingCount() const;

    VkFormat ResolvePassRtFormat(const PassBatch& pass, uint32_t rt_idx, bool is_swapchain) const;
    VkFormat ResolvePassDepthFormat(const PassBatch& pass) const;

    const shader::CompiledPipeline* FindPipelineById(uint32_t pid) const {
        return pipe_cache_.FindById(pid);
    }
#ifdef MARIACHII_HOST_BUILD
    shader::PipelineCache& TestPipelineCache() { return pipe_cache_; }
    const TextureCache& TestTexCache() const { return tex_cache_; }
    uint32_t TestRtPoolActive() const { return rt_pool_active_; }
    bool TestBindlessHeapReady() const { return bindless_heap_ready_; }
    VkDescriptorSetLayout TestEmptySetDsl() const { return empty_set_dsl_; }
    VkDescriptorSetLayout TestBindlessHeapDsl() const { return bindless_heap_dsl_; }
    bool TestResolveBindlessCbufTableSpan(uint64_t tbl_gva, uint64_t tbl_sz_hint,
                                          const uint8_t* fastmem_base,
                                          TranslateSpanFn translate_span,
                                          uint64_t (*translate_va)(uint64_t, void*), void* user,
                                          uint64_t* out_base, uint32_t* out_size,
                                          uint32_t* out_tbl_size = nullptr) {
        return ResolveBindlessCbufTableSpan(tbl_gva, tbl_sz_hint, fastmem_base, translate_span,
                                            translate_va, nullptr, 0u, user, out_base, out_size,
                                            out_tbl_size);
    }
    void TestSyncBindlessTicTscHeap(uint64_t tic_pool_va, uint64_t tsc_pool_va,
                                    const uint8_t* fastmem_base, TranslateSpanFn translate_span,
                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                    VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*),
                                    void* cb_user, uint64_t cur_rt_frame,
                                    const BindlessDemand* demand = nullptr,
                                    bool is_maxwell_gob = false) {
        SyncBindlessTicTscHeap(tic_pool_va, tsc_pool_va, fastmem_base, translate_span,
                               translate_va, user, ensure_cb, flush_cb, cb_user, cur_rt_frame, demand,
                               is_maxwell_gob);
    }
    bool TestBindlessTicActive(uint32_t idx) const {
        return idx < bindless_tic_active_mask_.size() && (bindless_tic_active_mask_[idx] & 0x4Fu);
    }
    bool TestVolCubeMipSubrangeView(uint64_t gpu_va, uint32_t alloc_mips,
                                    uint32_t tic_base_mip, uint32_t tic_mip_count,
                                    VkImageView* out_full_view, VkImageView* out_sub_view);
#endif

    static inline void DecodeTicMipRange(const uint32_t tic[8], uint32_t tex_type,
                                         uint32_t& out_base_mip, uint32_t& out_mip_count) {
        if (tex_type == 7u) { // Texture2DNoMipmap
            out_base_mip = 0u;
            out_mip_count = 1u;
            return;
        }
        const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
        const uint32_t min_mip = tic[7] & 0xFu;
        const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
        const uint32_t eff_base = (min_mip <= max_mip) ? min_mip : 0u;
        const uint32_t eff_max =
            (res_max_mip >= eff_base && res_max_mip <= max_mip) ? res_max_mip : max_mip;
        out_base_mip = eff_base;
        out_mip_count = (eff_max >= eff_base) ? (eff_max - eff_base + 1u) : 1u;
    }

    using ParallelForFn = void (*)(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    void RunParallelFor(uint32_t count, ParallelForFn fn, void* user);
    void RunParallelExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user);
    bool TryRunParallelForExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user);
    // The caller may reserve vertex spans between these calls. Keep pipeline IDs,
    // the uniform ring and guest mappings stable until all readers have joined.
    void BeginConstantSnapshot(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources,
                               const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user);
    void FinishConstantSnapshot();

    void ClearPendingVtxCopies() { pending_vtx_copies_.clear(); }
    void QueuePendingVtxCopy(uint8_t* dst, const uint8_t* src, size_t sz) {
        constexpr size_t kChunk = 131072u; // split large dynamic VBs into 128 KiB parallel chunks
        size_t off = 0;
        while (off < sz) {
            const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
            pending_vtx_copies_.push_back({dst + off, src + off, static_cast<uint32_t>(take)});
            off += take;
        }
    }
    void QueuePendingVtxZero(uint8_t* dst, size_t sz) {
        constexpr size_t kChunk = 131072u;
        size_t off = 0;
        while (off < sz) {
            const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
            pending_vtx_copies_.push_back({dst + off, nullptr, static_cast<uint32_t>(take)});
            off += take;
        }
    }

    struct ResolveTiming {
        uint64_t constants, compute, parallel, serial, relocation, snapshot, moved;
        uint32_t serial_draws, view_draws, view_requests, view_fallbacks;
        uint64_t upload_compile_ns;
    };
    ResolveTiming LastResolveTiming() const { return resolve_timing_; }
    struct StorageTiming {
        uint64_t rebuilds{}, rebuild_ns{}, inserts{}, shifted_bytes{}, insert_ns{};
        uint64_t active_ns{}, hash_ns{}, growths{}, grows_ns{}, probes{}, probe_spans{};
        uint64_t allocated{}, persistent{}, active{}, presync_ns{}, copy_ns{};
        uint64_t versions_ns{}, version_writes{}, untracked_writes{};
    };
    StorageTiming LastStorageTiming() const { return storage_timing_; }
    uint64_t CollectCompileTime() { return pipe_cache_.CollectCompileTime(); }
    uint32_t PendingShaderCompileCount() const {
        return async_outstanding_atomic_.load(std::memory_order_relaxed) +
               bg_aco_outstanding_atomic_.load(std::memory_order_relaxed);
    }
    uint32_t CachedPipelineCount() const {
        return static_cast<uint32_t>(pipe_cache_.EntryCount());
    }
    const TextureCache::FrameUploadStats GetTexUploadStats() const { return tex_cache_.GetFrameUploadStats(); }
    void SetSteadyRendering(bool steady) { steady_rendering_ = steady; tex_cache_.SetSteadyRendering(steady); }
    void SetPerfOverlay(ui::PerfOverlay* ov) { perf_overlay_ = ov; }
#ifndef MARIACHII_HOST_BUILD
    void PresentIdleKeyboard(bool entering, uint64_t tick);
    ui::GameBackdrop GameSurface(uint64_t expected_seq = 0) const;
#endif
    void AcquireMenuDisplay();
    // Only read or reset at the display handoff, after the GPU owner drains.
    void SetMenuStep(bool active) {
        menu_step_ = active;
        menu_last_present_ = 0;
        menu_pictures_ = 0;
    }
    bool MenuStepping() const { return menu_step_; }
    bool MenuPictures(uint64_t last, unsigned count) const {
        return menu_step_ && count && menu_last_present_ == last && menu_pictures_ == count;
    }
    void SetFastForward(bool enabled, uint64_t display_period_ns) {
        accelerated_period_ns_ = enabled ? display_period_ns : 0;
        next_physical_flip_ns_ = 0;
    }
    void SetDebugState(DebugControlState* dbg) { dbg_state_ = dbg; }
    using PresentPaceFn = void (*)(uint64_t target_tick, void* user);
    using PresentDoneFn = void (*)(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user);
    void SetPresentPaceHook(PresentPaceFn fn, void* user) {
        present_pace_fn_ = fn;
        present_pace_user_ = user;
    }
    void SetPresentDoneHook(PresentDoneFn fn, void* user) {
        present_done_fn_ = fn;
        present_done_user_ = user;
    }
    void SetNextPresentPaceTick(uint64_t tick, uint64_t pres_seq = 0) {
        next_present_pace_tick_ = tick;
        next_present_seq_ = pres_seq;
    }
    void FlushPendingPresents();
    void SetForcePassDump(bool en) { force_pass_dump_ = en; }
    void SetForceReadback(bool en) { force_readback_ = en; }
    void SetForceSsboBlockHash(bool en) { force_ssbo_block_hash_ = en; }
    static constexpr uint32_t kLargeShadowFullRangeMaxBytes = 2097152u;

    inline bool IsValidSsboHostRange(uint64_t host_va, uint64_t bytes) const {
        const uint64_t sbase = ssbo_pool_.GpuBase();
        if (sbase == 0ull || host_va < sbase || bytes == 0ull) return false;
        const uint64_t off = host_va - sbase;
        if (off >= ssbo_pool_.Capacity() || bytes > ssbo_pool_.Capacity() - off) return false;
        return ssbo_pool_.IsRangeResident(static_cast<size_t>(off), static_cast<size_t>(bytes));
    }

    inline const uint8_t* TryMapCbufHostPtr(uint64_t host_va, uint32_t offset, uint32_t bytes) const {
        if (host_va == 0ull || bytes == 0u) return nullptr;
        const uint64_t ubase = ubo_ring_.GpuBase();
        const uint8_t* ucpu = ubo_ring_.MappedBase();
        if (ucpu != nullptr && ubase != 0ull && host_va >= ubase) {
            const uint64_t off = host_va - ubase;
            const uint64_t cap = ubo_ring_.Capacity();
            const uint64_t off_plus = off + static_cast<uint64_t>(offset);
            if (off_plus >= off && off_plus <= cap && static_cast<uint64_t>(bytes) <= cap - off_plus &&
                ubo_ring_.IsRangeResident(static_cast<size_t>(off_plus), bytes)) {
                return ucpu + off_plus;
            }
        }
        const uint64_t sbase = ssbo_pool_.GpuBase();
        const uint8_t* scpu = ssbo_pool_.MappedBase();
        if (scpu != nullptr && sbase != 0ull && host_va >= sbase) {
            const uint64_t off = host_va - sbase;
            const uint64_t cap = ssbo_pool_.Capacity();
            const uint64_t off_plus = off + static_cast<uint64_t>(offset);
            if (off_plus >= off && off_plus <= cap && static_cast<uint64_t>(bytes) <= cap - off_plus &&
                ssbo_pool_.IsRangeResident(static_cast<size_t>(off_plus), bytes)) {
                return scpu + off_plus;
            }
        }
        return nullptr;
    }

    uint64_t LastRbHashSkippedBlocks() const { return last_rb_hash_skipped_blocks_; }
    uint64_t LastRbHashCheckedBlocks() const { return last_rb_hash_checked_blocks_; }
#ifdef MARIACHII_HOST_BUILD
    uint64_t TestEnsureGwSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false) {
        return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, true,
                                     translate_va, user, nullptr, translate_span, false, exact_size);
    }
    uint64_t TestEnsureRoSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false) {
        return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, false,
                                     translate_va, user, nullptr, translate_span, false, exact_size);
    }
    uint32_t TestCountGwSsbosCovering(uint64_t gva) const {
        uint32_t cnt = 0;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
                ++cnt;
            }
        }
        return cnt;
    }
    uint32_t TestReadSsboPoolU32(uint64_t hva) const {
        if (!ssbo_pool_.MappedBase() || hva < ssbo_pool_.GpuBase()) return 0u;
        const uint64_t off = hva - ssbo_pool_.GpuBase();
        if (off + 4u > ssbo_pool_.Capacity()) return 0u;
        uint32_t v = 0u;
        std::memcpy(&v, ssbo_pool_.MappedBase() + off, 4u);
        return v;
    }
    bool TestShrinkReplaySsbo(uint64_t gva, uint32_t bytes) {
        for (auto& entry : ssbo_entries_) {
            if (!entry.gpu_written || entry.guest_va != gva || bytes >= entry.size || entry.UsesLargeShadow()) continue;
            entry.size = bytes;
            entry.shadow_words.resize(bytes / 4u);
            entry.gpu_words.resize(bytes / 4u);
            entry.shadow_flags.resize(bytes / 4u);
            ++entry.entry_gen;
            return true;
        }
        return false;
    }
    void TestSeedGwSsboGpuWord(uint64_t gva, uint32_t word_idx, uint32_t val) {
        if (!ssbo_pool_.MappedBase()) return;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (!e.gpu_written || e.host_va[0] == 0ull || e.guest_va != gva) continue;
            const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
            if (off + 4u > ssbo_pool_.Capacity()) return;
            std::memcpy(ssbo_pool_.MappedBase() + off, &val, 4u);
            if (!e.UsesLargeShadow()) {
                if (word_idx < e.shadow_words.size()) e.shadow_words[word_idx] = val;
                if (word_idx < e.gpu_words.size()) e.gpu_words[word_idx] = val;
                if (word_idx < e.shadow_flags.size()) e.shadow_flags[word_idx] = kSsboWordGpuWrote;
            }
            return;
        }
    }
    bool TestGetSsboWordShadow(uint64_t gva, uint32_t word_idx,
                               uint32_t* out_shadow, uint32_t* out_gpu, uint8_t* out_flags) const {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (!e.gpu_written || e.host_va[0] == 0ull || e.guest_va != gva || e.UsesLargeShadow()) continue;
            if (word_idx >= e.shadow_words.size() || word_idx >= e.gpu_words.size() ||
                word_idx >= e.shadow_flags.size()) return false;
            if (out_shadow) *out_shadow = e.shadow_words[word_idx];
            if (out_gpu) *out_gpu = e.gpu_words[word_idx];
            if (out_flags) *out_flags = e.shadow_flags[word_idx];
            return true;
        }
        return false;
    }
    size_t TestGetSsboHostOff(uint64_t gva) const {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) return e.host_off[0];
        }
        return SIZE_MAX;
    }
    bool TestPreSyncGuardedLargePage0(uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      TranslateSpanFn translate_span,
                                      TranslateSpanWorkerFn translate_span_ts,
                                      uint32_t* out_pool_val, bool* out_emitted_zero_patch,
                                      uint32_t* out_created_frame) {
        if (!ssbo_pool_.MappedBase()) return false;
        uint32_t target_idx = UINT32_MAX;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) {
                target_idx = idx;
                break;
            }
        }
        if (target_idx == UINT32_MAX) return false;
        auto& e = ssbo_entries_[target_idx];
        const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        e.last_gpu_write_frame = cur_frame;
        e.last_used_frame = cur_frame;
        e.last_presync_frame = 0u;
        e.large_shadow.reset();
        pending_cpu_ssbo_patches_.clear();
        PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
        bool emitted_zero = false;
        pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
            if (w.entry_idx == target_idx && w.word_idx == word_idx && w.value == 0u) {
                emitted_zero = true;
            }
        });
        pending_cpu_ssbo_patches_.clear();
        uint32_t pool_val = 0u;
        const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
        if (off + 4u <= ssbo_pool_.Capacity()) {
            std::memcpy(&pool_val, ssbo_pool_.MappedBase() + off, 4u);
        }
        uint32_t cf = 0u;
        if (e.large_shadow) {
            if (const auto* pg = e.large_shadow->FindPage(word_idx >> kSsboHashBlockShift)) {
                cf = pg->created_frame;
            }
        }
        if (out_pool_val) *out_pool_val = pool_val;
        if (out_emitted_zero_patch) *out_emitted_zero_patch = emitted_zero;
        if (out_created_frame) *out_created_frame = cf;
        return true;
    }
    bool TestPreSyncGuardedLargeCrossFramePage(uint64_t gva, uint32_t word_idx, const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t, void*), void* user,
                                               TranslateSpanFn translate_span,
                                               TranslateSpanWorkerFn translate_span_ts,
                                               uint32_t* out_pool_val, bool* out_emitted_zero_patch,
                                               uint8_t* out_shadow_flag) {
        if (!ssbo_pool_.MappedBase()) return false;
        uint32_t target_idx = UINT32_MAX;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0ull && e.guest_va == gva) {
                target_idx = idx;
                break;
            }
        }
        if (target_idx == UINT32_MAX) return false;
        auto& e = ssbo_entries_[target_idx];
        if (!e.UsesLargeShadow()) return false;
        const uint32_t page_idx = word_idx >> kSsboHashBlockShift;
        const uint32_t lw = word_idx & (kLargeSsboPageWords - 1u);
        const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        e.last_gpu_write_frame = cur_frame;
        e.last_used_frame = cur_frame;
        e.large_shadow.reset();
        const bool created = EnsureLargeShadowPageSafe(
            target_idx, page_idx, cur_frame, fastmem_base, translate_va, user, translate_span);
        if (!created) return false;
        const uint64_t saved_seq = gpu_submit_seq_;
        gpu_submit_seq_ = saved_seq + 1ull;
        e.last_presync_frame = cur_frame;
        e.last_used_frame = cur_frame + 1u;
        pending_cpu_ssbo_patches_.clear();
        PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
        gpu_submit_seq_ = saved_seq;
        bool emitted_zero = false;
        pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
            if (w.entry_idx == target_idx && w.word_idx == word_idx && w.value == 0u) {
                emitted_zero = true;
            }
        });
        pending_cpu_ssbo_patches_.clear();
        uint32_t pool_val = 0u;
        const size_t off = e.host_off[0] + static_cast<size_t>(word_idx) * 4u;
        if (off + 4u <= ssbo_pool_.Capacity()) {
            std::memcpy(&pool_val, ssbo_pool_.MappedBase() + off, 4u);
        }
        uint8_t sflag = 0u;
        if (e.large_shadow) {
            if (const auto* pg = e.large_shadow->FindPage(page_idx)) {
                sflag = pg->shadow_flags[lw];
            }
        }
        if (out_pool_val) *out_pool_val = pool_val;
        if (out_emitted_zero_patch) *out_emitted_zero_patch = emitted_zero;
        if (out_shadow_flag) *out_shadow_flag = sflag;
        return true;
    }
    uint32_t TestCountLiveRtSlotsForVa(uint64_t rva) const {
        uint32_t cnt = 0u;
        for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].image != VK_NULL_HANDLE && rt_pool_[s].rt_va == rva) ++cnt;
        }
        return cnt;
    }
    uint16_t TestGetSsboDrainCount(uint64_t gva) const {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
                return e.gw_drain_count;
            }
        }
        return 0xFFFFu;
    }
    void TestSetSsboDrainCount(uint64_t gva, uint16_t count) {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
                e.gw_drain_count = count;
                return;
            }
        }
    }
    void TestSetSsboDeferred(uint64_t gva, uint8_t deferred, uint32_t age_frames = 0u,
                             bool drop_pending_rb = false) {
        const uint32_t cur_f = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
                __atomic_store_n(&e.gpu_rb_deferred, deferred, __ATOMIC_RELAXED);
                if (drop_pending_rb) {
                    for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                        auto& rbl = pending_ssbo_readback_[sl];
                        rbl.erase(std::remove(rbl.begin(), rbl.end(), idx), rbl.end());
                        ssbo_hash_meta_[sl].clear();
                        ssbo_hash_job_count_[sl] = 0u;
                    }
                }
                if (age_frames > 0u) {
                    const uint32_t aged = (cur_f > age_frames) ? (cur_f - age_frames) : 1u;
                    e.last_gpu_write_frame = aged;
                    e.last_used_frame = aged;
                    e.last_rb_enqueued_frame = aged;
                    e.prev_rb_enqueued_frame = 0u;
                }
                return;
            }
        }
    }
    void TestEnqueueDeferredReadbacks(uint32_t slot) {
        EnqueueDeferredGpuOnlyReadbacks(slot);
    }
    void TestSetSsboCpuNoAccess(uint64_t gva, bool enabled) {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && e.guest_va == gva) {
                e.cpu_no_access = enabled;
                return;
            }
        }
    }
    bool TestIsSsboCpuNoAccess(uint64_t gva) const {
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && e.guest_va == gva) return e.cpu_no_access;
        }
        return false;
    }
    struct TestPreSyncPatch {
        uint64_t guest_va = 0ull;
        uint32_t word_idx = 0u;
        uint32_t value = 0u;
    };
    void TestRunPreSyncFrame(const uint8_t* fastmem_base,
                             uint64_t (*translate_va)(uint64_t, void*), void* user,
                             TranslateSpanFn translate_span,
                             TranslateSpanWorkerFn translate_span_ts,
                             std::vector<TestPreSyncPatch>* out_patches) {
        ++gpu_submit_seq_;
        const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx < ssbo_entries_.size() && ssbo_entries_[idx].gpu_written) {
                ssbo_entries_[idx].last_used_frame = cur_frame;
            }
        }
        pending_cpu_ssbo_patches_.clear();
        PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
        if (out_patches) out_patches->clear();
        pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& w) {
            if (w.host_off + 4u <= ssbo_pool_.Capacity() && ssbo_pool_.MappedBase()) {
                std::memcpy(ssbo_pool_.MappedBase() + w.host_off, &w.value, 4u);
            }
            if (out_patches && w.entry_idx < ssbo_entries_.size()) {
                out_patches->push_back({ssbo_entries_[w.entry_idx].guest_va, w.word_idx, w.value});
            }
        });
        pending_cpu_ssbo_patches_.clear();
    }
#endif
    // The presented pass renders into a pool target in its own format and is blitted to the output (the WSI
    // image, or the readback image when headless); otherwise it draws straight into the output image.
    // Largest pass target `pass_image` can return; the host tools also want 2560x1440 16-bit float targets.
#ifdef MARIACHII_HOST_BUILD
    static constexpr size_t kPassImageBytes = 1ull << 30; // room for every pass target of a frame (pass_image all)
#else
    static constexpr size_t kPassImageBytes = static_cast<size_t>(kRtWidth) * kRtHeight * 4u;
#endif
    // pass_image with VA = UINT64_MAX: every 2D colour target and compute-written 2D image of the frame, in
    // order, inside the readback buffer.
    struct PassImageEntry {
        uint32_t pass = 0, rt = 0, width = 0, height = 0; // compute: dispatch index and binding
        VkFormat format = VK_FORMAT_UNDEFINED;
        bool compute = false;
        uint64_t va = 0, offset = 0, bytes = 0;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t layer = 0, mip = 0;
#ifdef MARIACHII_HOST_BUILD
        uint32_t after_draws = 0;
#endif
    };
    const std::vector<PassImageEntry>& AllPassImages() const { return all_pass_images_; }
    const uint8_t* ReadbackBytes() const { return readback_buf_.MappedBase(); }
    bool BlitsPresent() const {
        return ctx_ != nullptr && ((ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst) || force_readback_);
    }
    bool HasRenderedSurface(uint64_t va) const;
    const uint32_t* ReadbackRgbaPtr() const {
        return reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase());
    }
    VkFormat ReadbackFormat() const { return rt_format_; }
    void SetTextureDetail(uint32_t mode) { tex_cache_.SetTextureDetail(mode); }
    void SetTextureVramBudgetMiB(uint32_t mib) { tex_cache_.SetSoftVramBudgetMiB(mib); }
    uint32_t TextureVramMiB() const { return static_cast<uint32_t>(tex_cache_.VramBytes() / (1024ull * 1024ull)); }
    bool HasVk13DynState() const { return ctx_ != nullptr && ctx_->has_vk13_dyn_state; }
    bool HasDynVertexInput() const { return ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state; }
    uint32_t Eds3DynMask() const { return ctx_ != nullptr ? ctx_->Eds3DynMask() : 0u; }

    void NotifySparseTextureMaps(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        tex_cache_.NotifySparseRangesMapped(ranges, count);
    }

    void MarkNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        if (!ranges || count == 0u) return;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t lo = ranges[i].first;
            const uint64_t sz = ranges[i].second;
            if (sz == 0u || lo > UINT64_MAX - sz) continue;
            uint64_t hi = lo + sz;
            uint64_t nlo = lo;
            auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                       std::pair<uint64_t, uint64_t>{nlo, 0ull});
            if (it != native_order_ranges_.begin() && std::prev(it)->second >= nlo) --it;
            auto first = it;
            while (it != native_order_ranges_.end() && it->first <= hi) {
                if (it->first < nlo) nlo = it->first;
                if (it->second > hi) hi = it->second;
                ++it;
            }
            if (first != it) {
                first->first = nlo;
                first->second = hi;
                native_order_ranges_.erase(std::next(first), it);
            } else {
                if (native_order_ranges_.size() >= 4096u) native_order_ranges_.clear();
                native_order_ranges_.insert(first, {nlo, hi});
            }
        }
    }

    void ClearNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        if (native_order_ranges_.empty() || !ranges || count == 0u) return;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t lo = ranges[i].first;
            const uint64_t sz = ranges[i].second;
            if (sz == 0u || lo > UINT64_MAX - sz) continue;
            const uint64_t hi = lo + sz;
            auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                       std::pair<uint64_t, uint64_t>{lo, 0ull});
            if (it != native_order_ranges_.begin() && std::prev(it)->second > lo) --it;
            while (it != native_order_ranges_.end() && it->first < hi) {
                if (it->first < lo && it->second > hi) {
                    const uint64_t tail_hi = it->second;
                    it->second = lo;
                    native_order_ranges_.insert(std::next(it), {hi, tail_hi});
                    break;
                }
                if (it->first < lo) {
                    it->second = lo;
                    ++it;
                } else if (it->second > hi) {
                    it->first = hi;
                    break;
                } else {
                    it = native_order_ranges_.erase(it);
                }
            }
        }
    }

    bool IsNativeOrderRange(uint64_t gva, uint64_t size = 1u) const {
        if (native_order_ranges_.empty() || size == 0u || gva > UINT64_MAX - size) return false;
        const uint64_t hi = gva + size;
        auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                   std::pair<uint64_t, uint64_t>{gva, 0ull});
        if (it != native_order_ranges_.begin() && std::prev(it)->second > gva) return true;
        return it != native_order_ranges_.end() && it->first < hi;
    }

    struct LazyGpuOnlyState {
        bool read_watcher_active = false;
        bool allow_passive_ovl = false;
        bool capture_active = false;
        uint32_t sync_mode = 0;
        uint32_t readback_preempt = 0;
        bool gpu_written = false;
        uint64_t host_va0 = 0;
        bool cpu_no_access = false;
        bool last_eff_vis_cpu_visible = false;
        bool feedback_osc_locked = false;
        uint8_t cpu_read_tier = 0;
        bool tex_alias_sync = false;
        uint32_t last_dma_copy_rb_frame = 0;
        uint32_t size = 0;
        uint16_t gw_drain_count = 0;
        uint32_t last_cpu_write_frame = 0;
        uint32_t cur_frame = 0;
    };
    static inline bool IsLazyGpuOnlyPageSkipEligible(const LazyGpuOnlyState& s) {
        if (!s.allow_passive_ovl || s.capture_active || s.sync_mode < 1u || s.readback_preempt == 0u) return false;
        if (!s.gpu_written || s.host_va0 == 0ull || s.cpu_no_access) return false;
        if (s.last_eff_vis_cpu_visible || s.feedback_osc_locked || s.cpu_read_tier != 0u || s.tex_alias_sync) {
            return false;
        }
        if (s.last_dma_copy_rb_frame != 0u && s.last_dma_copy_rb_frame + 1u >= s.cur_frame) return false;
        if (!s.read_watcher_active) {
            // Without A64Jit read-watch (PS5 live play), keep compact <= 4 KiB query/counter
            // headers (and any CPU-written <= 64 KiB buffer) 100% drained, while letting
            // steady-state pure GpuOnly SSBOs (> 4 KiB with zero CPU writes, or > 64 KiB)
            // skip per-frame drains and bus-locked CAS storms.
            const uint32_t min_lazy_sz = (s.last_cpu_write_frame == 0u) ? 4096u : 65536u;
            if (s.size <= min_lazy_sz || s.gw_drain_count < 8u) return false;
            if (s.last_cpu_write_frame != 0u && s.cur_frame <= s.last_cpu_write_frame + 30u) return false;
            return true;
        }
        if (s.size <= 16384u || s.gw_drain_count < 4u) return false;
        return true;
    }
    struct WarmupProbeState {
        bool horizon_gpu_only = false;
        bool allow_passive_ovl = false;
        bool use_read_watch = false;
        bool steady_rendering = false;
        bool has_compute_writer = false;
        bool feedback_osc_locked = false;
        bool tex_alias_sync = false;
        bool is_dma_copy_rb = false;
        uint8_t cpu_read_tier = 0;
        uint16_t gw_drain_count = 0;
        uint32_t size = 0;
        uint32_t rb_df = 0;
        bool valid_cpu_va = false;
    };
    static inline bool ShouldWarmupProbeWrite(const WarmupProbeState& s) {
        if (s.horizon_gpu_only || !s.valid_cpu_va) return false;
        const bool initial_warmup = (s.gw_drain_count <= 1u);
        const bool sporadic_compact =
            (!s.allow_passive_ovl && (s.gw_drain_count <= 2u || s.rb_df > 4u)) ||
            (s.allow_passive_ovl && ((s.gw_drain_count <= 2u && (s.size <= 65536u || s.cpu_read_tier != 0u)) ||
                                     (!s.steady_rendering && s.rb_df > 30u && s.size <= 65536u) ||
                                     (s.rb_df > 4u && s.cpu_read_tier != 0u)));
        if (!initial_warmup && !sporadic_compact) return false;
        // Under passive overlap without A64Jit read-watch:
        // - Graphics-only writes (no compute writer) never stall on warmup probes.
        // - During steady-state 3D rendering, newly streamed or returning GPU-only compute SSBOs
        //   with zero CPU-read/oscillation/DMA/tex-alias evidence still drain asynchronously for
        //   their first 8 frames (feeding SsboOscillationGuard) without stalling frame semaphores.
        // - Boot, loading screens, scene transitions (!steady_rendering), read-watched runs,
        //   DMA readbacks, tex_alias_sync, feedback_osc_locked, and observed CPU reads keep strict sync.
        const bool passive_no_watch_clean =
            s.allow_passive_ovl && !s.use_read_watch &&
            s.cpu_read_tier == 0u && !s.feedback_osc_locked &&
            !s.tex_alias_sync && !s.is_dma_copy_rb;
        if (passive_no_watch_clean && (!s.has_compute_writer || s.steady_rendering)) {
            return false;
        }
        return true;
    }
    static inline bool IsLazyGpuOnlyReadbackEligible(const LazyGpuOnlyState& s) {
        if (!IsLazyGpuOnlyPageSkipEligible(s)) return false;
        if (s.last_cpu_write_frame != 0u && s.cur_frame <= s.last_cpu_write_frame + 16u) return false;
        return true;
    }
    static inline bool TestLazyGpuOnlyEntryEligibility(bool read_watcher_active,
                                                       uint32_t size,
                                                       uint16_t gw_drain_count,
                                                       uint32_t last_cpu_write_frame,
                                                       uint32_t cur_frame,
                                                       bool tex_alias_sync = false) {
        PersistentSsboEntry e{};
        e.gpu_written = true;
        e.host_va[0] = 0x50000000ull;
        e.size = size;
        e.gw_drain_count = gw_drain_count;
        e.last_cpu_write_frame = last_cpu_write_frame;
        e.tex_alias_sync = tex_alias_sync;
        return IsLazyGpuOnlyReadbackEligible(read_watcher_active, /*allow_passive_ovl=*/true,
                                             /*capture_active=*/false, /*sync_mode=*/1u,
                                             /*readback_preempt=*/1u, e, cur_frame);
    }
    static inline void AddMergedShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                           uint64_t lo, uint64_t hi) {
        for (auto& sp : spans) {
            if (lo <= sp.second + 0x10000ull && hi + 0x10000ull >= sp.first) {
                if (lo < sp.first) sp.first = lo;
                if (hi > sp.second) sp.second = hi;
                return;
            }
        }
        spans.push_back({lo, hi});
    }

    static inline void AddExactShaderSpan(std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                          uint64_t lo, uint64_t hi) {
        if (hi <= lo) return;
        auto it = std::lower_bound(spans.begin(), spans.end(), lo,
                                   [](const std::pair<uint64_t, uint64_t>& a, uint64_t v) { return a.second < v; });
        if (it == spans.end() || hi < it->first) {
            spans.insert(it, {lo, hi});
            return;
        }
        if (lo < it->first) it->first = lo;
        if (hi > it->second) it->second = hi;
        auto next = it + 1;
        while (next != spans.end() && next->first <= it->second) {
            if (next->second > it->second) it->second = next->second;
            ++next;
        }
        if (next != it + 1) spans.erase(it + 1, next);
    }

    inline bool OverlapsExactShaderSpan(uint64_t lo, uint64_t hi) const {
        if (hi <= lo || shader_exact_gva_spans_.empty() || lo >= shader_gva_max_ || hi <= shader_gva_min_) {
            return false;
        }
        auto it = std::lower_bound(shader_exact_gva_spans_.begin(), shader_exact_gva_spans_.end(), lo,
                                   [](const std::pair<uint64_t, uint64_t>& a, uint64_t v) { return a.second <= v; });
        return it != shader_exact_gva_spans_.end() && it->first < hi;
    }

    static inline bool HasShaderSpanOverlap(const std::vector<std::pair<uint64_t, uint64_t>>& spans,
                                            uint64_t min_gva, uint64_t max_gva,
                                            const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        if (ranges == nullptr || count == 0u || spans.empty() || min_gva >= max_gva) return false;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t lo = ranges[i].first;
            const uint64_t sz = ranges[i].second;
            if (sz == 0ull || lo >= max_gva || lo + sz <= min_gva) continue;
            const uint64_t hi = lo + sz;
            for (const auto& sp : spans) {
                if (lo < sp.second && hi > sp.first) return true;
            }
        }
        return false;
    }

    void InvalidateTextureRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                                 bool unlink_stale_rts = false, bool evict_ssbos = false) {
        ClearNativeOrderRanges(ranges, count);
        if (!shader_code_stamps_.empty() &&
            HasShaderSpanOverlap(shader_gva_spans_, shader_gva_min_, shader_gva_max_, ranges, count)) {
            shader_range_dirty_ = true;
        }
        bool any = (tex_cache_.InvalidateRanges(ranges, count, !unlink_stale_rts && !evict_ssbos) > 0u);
        if (ranges != nullptr && count > 0u) {
            const uint64_t cur_frame = gpu_submit_seq_ + 1ull;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                const uint64_t rva = rt_pool_[s].rt_va;
                if (rva == 0ull || rt_pool_[s].image == VK_NULL_HANDLE) continue;
                const bool unlink_this = unlink_stale_rts && rt_pool_[s].last_used_frame < cur_frame;
                const bool mark_seed = rt_pool_[s].cpu_seeded_storage;
                if (!unlink_this && !mark_seed) continue;
                const uint64_t bytes = (rt_pool_[s].cpu_seed_bytes > 0ull)
                                           ? rt_pool_[s].cpu_seed_bytes
                                           : rt_pool_[s].PayloadBytes();
                for (size_t i = 0; i < count; ++i) {
                    const auto [lo, size] = ranges[i];
                    if (size && (rva >= lo ? rva - lo < size : lo - rva < bytes)) {
                        if (unlink_this) {
                            rt_pool_[s].rt_va = 0ull;
                            rt_pool_[s].rt_cpu_va = 0ull;
                            rt_pool_[s].cpu_seeded_storage = false;
                            rt_pool_[s].cpu_seed_dirty = false;
                            rt_pool_[s].tex.gpu_va = 0ull;
                            rt_pool_[s].tex_unorm.gpu_va = 0ull;
                            rt_pool_[s].tex_e5b9g9r9.gpu_va = 0ull;
                            rt_pool_[s].tex_r32_uint.gpu_va = 0ull;
                            rt_pool_[s].tex_rgba_storage.gpu_va = 0ull;
                            rt_pool_[s].tex_srgb.gpu_va = 0ull;
                            any = true;
                        } else if (mark_seed) {
                            rt_pool_[s].cpu_seed_dirty = true;
                        }
                        break;
                    }
                }
            }
            if (unlink_stale_rts) {
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    auto& vl = vol_pool_[vs];
                    if (vl.gpu_va == 0ull || vl.image == VK_NULL_HANDLE || vl.last_used_frame >= cur_frame) continue;
                    const uint64_t vva = vl.gpu_va;
                    uint64_t vbytes = 512ull;
                    if (vl.layer_stride > 0ull && vl.tex_type != 2u) {
                        const uint64_t nl = (vl.array_layers > 0u) ? static_cast<uint64_t>(vl.array_layers) : 1ull;
                        const uint64_t fb = (vl.face_bytes > 0ull && vl.face_bytes < vl.layer_stride)
                                                ? vl.face_bytes
                                                : vl.layer_stride;
                        vbytes = std::max<uint64_t>(512ull, (nl - 1ull) * vl.layer_stride + fb);
                    } else {
                        const uint32_t vd = (vl.tex_type == 2u && vl.depth > 0u) ? vl.depth : 1u;
                        const uint32_t vl_arr = (vl.tex_type == 2u) ? 1u : ((vl.array_layers > 0u) ? vl.array_layers : 1u);
                        const uint32_t vm = (vl.mip_levels > 0u) ? vl.mip_levels : 1u;
                        vbytes = std::max<uint64_t>(
                            512ull, ComputeBlockLinearSurfaceBytes(vl.width, vl.height, vd, vl_arr, vm,
                                                                   SurfaceFormatBpp(vl.format)));
                    }
                    for (size_t i = 0; i < count; ++i) {
                        const auto [lo, size] = ranges[i];
                        if (size && (vva >= lo ? vva - lo < size : lo - vva < vbytes)) {
                            vl.gpu_va = 0ull;
                            vl.tex.gpu_va = 0ull;
                            any = true;
                            break;
                        }
                    }
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    auto& dl = depth_pool_[ds];
                    if (dl.zeta_va == 0ull || dl.image == VK_NULL_HANDLE || dl.last_used_frame >= cur_frame) continue;
                    const uint64_t dva = dl.zeta_va;
                    const uint64_t dbytes = std::max<uint64_t>(
                        512ull, static_cast<uint64_t>(dl.width) * dl.height *
                                    (dl.layers > 0u ? dl.layers : 1u) *
                                    (dl.vk_fmt == VK_FORMAT_D16_UNORM ? 2ull : 4ull));
                    for (size_t i = 0; i < count; ++i) {
                        const auto [lo, size] = ranges[i];
                        if (size && (dva >= lo ? dva - lo < size : lo - dva < dbytes)) {
                            dl.zeta_va = 0ull;
                            dl.tex.gpu_va = 0ull;
                            dl.tex_array.gpu_va = 0ull;
                            any = true;
                            break;
                        }
                    }
                }
            }
            if (evict_ssbos) {
                if (EvictRemappedSsbos(ranges, count)) any = true;
            }
        }
        if (any) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
    }
    bool EvictRemappedSsbos(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void SetDirtyPageTable(uint8_t* dirty_pages) { guest_dirty_pages_ = dirty_pages; }
    void SetDirtyPageRing(uint8_t* const tables[4]) {
        for (int i = 0; i < 4; ++i) dirty_ring_[i] = tables[i];
        use_dirty_ring_ = (tables[0] != nullptr && tables[1] != nullptr &&
                           tables[2] != nullptr && tables[3] != nullptr);
        guest_dirty_pages_ = tables[0];
        for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
            slot_dirty_ring_idx_[s].store(UINT32_MAX, std::memory_order_release);
        }
    }
    void SetCurrentDirtyTableIndex(uint32_t idx, bool scrub_retired = true) {
        if (dp_scrub_ != nullptr) ScrubRetiredDirtyRingTable();
        cur_dirty_ring_idx_.store(idx & 3u, std::memory_order_release);
        scrub_retired_dirty_ = scrub_retired;
        dirty_snapshot_active_ = false;
    }
    void BeginDirtyPageSnapshot() {
        if (dirty_snapshot_active_) return;
        dirty_snapshot_active_ = true;
        SnapshotAndPromoteDirtyPages();
    }
    uint64_t ReadbackRevision() const { return readback_revision_.load(std::memory_order_acquire); }
    template<class Fn>
    bool TryReadGuestVersion(uint64_t revision, Fn fn) {
        std::unique_lock<std::mutex> lk(ssbo_drain_mtx_, std::try_to_lock);
        if (!lk || revision != ReadbackRevision()) return false;
        fn();
        return true;
    }
    inline bool HasDirtyPageTracking() const {
        return use_dirty_ring_ ? (dp_cur_ != nullptr && dp_prev_ != nullptr) : (guest_dirty_pages_ != nullptr);
    }
    static inline bool AnyNonZeroBytes(const uint8_t* p, uint32_t n) {
        uint32_t i = 0;
#ifdef __AVX2__
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            if (!_mm256_testz_si256(v, v)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8u);
            if (w != 0ull) return true;
        }
        for (; i < n; ++i) {
            if (__atomic_load_n(&p[i], __ATOMIC_RELAXED) != 0u) return true;
        }
        return false;
    }
    static inline bool AnyNonZeroBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
        uint32_t i = 0;
#ifdef __AVX2__
        for (; i + 32u <= n; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i vo = _mm256_or_si256(va, vb);
            if (!_mm256_testz_si256(vo, vo)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t wa = 0, wb = 0;
            std::memcpy(&wa, a + i, 8u);
            std::memcpy(&wb, b + i, 8u);
            if ((wa | wb) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if ((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) != 0u) return true;
        }
        return false;
    }
    // CPU-write-only dirty page scan (tests bits 0..1; ignores bit 2 = GPU SSBO readback).
    static inline bool AnyCpuDirtyBytes(const uint8_t* p, uint32_t n) {
        constexpr uint64_t kMask64 = 0x0303030303030303ull;
        uint32_t i = 0;
#ifdef __AVX2__
        const __m256i m256 = _mm256_set1_epi8(0x03);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            if (!_mm256_testz_si256(v, m256)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8u);
            if ((w & kMask64) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if ((__atomic_load_n(&p[i], __ATOMIC_RELAXED) & 3u) != 0u) return true;
        }
        return false;
    }
    static inline bool AnyCpuDirtyBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
        constexpr uint64_t kMask64 = 0x0303030303030303ull;
        uint32_t i = 0;
#ifdef __AVX2__
        const __m256i m256 = _mm256_set1_epi8(0x03);
        for (; i + 32u <= n; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i vo = _mm256_or_si256(va, vb);
            if (!_mm256_testz_si256(vo, m256)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t wa = 0, wb = 0;
            std::memcpy(&wa, a + i, 8u);
            std::memcpy(&wb, b + i, 8u);
            if (((wa | wb) & kMask64) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if (((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) & 3u) != 0u) return true;
        }
        return false;
    }
    inline bool IsCpuDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const {
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                if (use_dirty_ring_) return AnyCpuDirtyBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
                return AnyCpuDirtyBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
            }
            const uint32_t first_n = static_cast<uint32_t>(cpu::kDirtyPageEntries - idx0);
            const uint32_t second_n = static_cast<uint32_t>(cnt - first_n);
            if (use_dirty_ring_) {
                return AnyCpuDirtyBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, first_n) ||
                       AnyCpuDirtyBytesOr(dp_cur_, dp_prev_, second_n);
            }
            return AnyCpuDirtyBytes(guest_dirty_pages_ + idx0, first_n) ||
                   AnyCpuDirtyBytes(guest_dirty_pages_, second_n);
        }
        return use_dirty_ring_ ? AnyCpuDirtyBytesOr(dp_cur_, dp_prev_, cpu::kDirtyPageEntries)
                               : AnyCpuDirtyBytes(guest_dirty_pages_, cpu::kDirtyPageEntries);
    }
    inline bool IsDirtyPageRangeRaw(uint64_t cpu_va, uint64_t end_va) const {
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                if (use_dirty_ring_) return AnyNonZeroBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
                return AnyNonZeroBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
            }
            const uint32_t first_n = static_cast<uint32_t>(cpu::kDirtyPageEntries - idx0);
            const uint32_t second_n = static_cast<uint32_t>(cnt - first_n);
            if (use_dirty_ring_) {
                return AnyNonZeroBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, first_n) ||
                       AnyNonZeroBytesOr(dp_cur_, dp_prev_, second_n);
            }
            return AnyNonZeroBytes(guest_dirty_pages_ + idx0, first_n) ||
                   AnyNonZeroBytes(guest_dirty_pages_, second_n);
        }
        return use_dirty_ring_ ? AnyNonZeroBytesOr(dp_cur_, dp_prev_, cpu::kDirtyPageEntries)
                               : AnyNonZeroBytes(guest_dirty_pages_, cpu::kDirtyPageEntries);
    }
    inline bool IsCpuDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        if (IsCpuDirtyPageRangeRaw(cpu_va, end_va)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_,
                             0)) {
            const uint64_t rng_end = cpu_va + sz;
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va < al.dst + al.size && rng_end > al.dst) {
                    const uint64_t ov_lo = (cpu_va > al.dst) ? cpu_va : al.dst;
                    const uint64_t ov_hi = (rng_end < al.dst + al.size) ? rng_end : (al.dst + al.size);
                    const uint64_t p_lo = al.src + (ov_lo - al.dst);
                    if (IsCpuDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
                }
                if (cpu_va < al.src + al.size && rng_end > al.src) {
                    const uint64_t ov_lo = (cpu_va > al.src) ? cpu_va : al.src;
                    const uint64_t ov_hi = (rng_end < al.src + al.size) ? rng_end : (al.src + al.size);
                    const uint64_t p_lo = al.dst + (ov_lo - al.src);
                    if (IsCpuDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        if (IsDirtyPageRangeRaw(cpu_va, end_va)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_,
                             0)) {
            const uint64_t rng_end = cpu_va + sz;
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va < al.dst + al.size && rng_end > al.dst) {
                    const uint64_t ov_lo = (cpu_va > al.dst) ? cpu_va : al.dst;
                    const uint64_t ov_hi = (rng_end < al.dst + al.size) ? rng_end : (al.dst + al.size);
                    const uint64_t p_lo = al.src + (ov_lo - al.dst);
                    if (IsDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
                }
                if (cpu_va < al.src + al.size && rng_end > al.src) {
                    const uint64_t ov_lo = (cpu_va > al.src) ? cpu_va : al.src;
                    const uint64_t ov_hi = (rng_end < al.src + al.size) ? rng_end : (al.src + al.size);
                    const uint64_t p_lo = al.dst + (ov_lo - al.src);
                    if (IsDirtyPageRangeRaw(p_lo, p_lo + (ov_hi - ov_lo) - 1ull)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPageRangeCurFrame(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        const bool may_alias = !frame_hw_aliases_.empty() &&
                               cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_;
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(!may_alias && cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                const uint8_t* tab = use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_;
                return AnyNonZeroBytes(tab + idx0, static_cast<uint32_t>(cnt));
            }
        }
        constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
        uint64_t pg = cpu_va & ~kMask;
        const uint64_t end_pg = end_va & ~kMask;
        while (pg <= end_pg) {
            if (IsDirtyPageCurFrame(pg)) return true;
            pg += cpu::kDirtyPageSize;
        }
        return false;
    }
    void AddHwAliasRange(uint64_t dst, uint64_t src, uint64_t size) {
        if (size == 0u || dst == src) return;
        std::lock_guard<std::mutex> lk(hw_alias_mtx_);
        hw_aliases_.push_back({dst, src, size});
    }
    void RemoveHwAliasRange(uint64_t dst, uint64_t size) {
        if (size == 0u) return;
        std::lock_guard<std::mutex> lk(hw_alias_mtx_);
        const uint64_t end = dst + size;
        size_t w = 0;
        for (size_t i = 0; i < hw_aliases_.size(); ++i) {
            const auto& r = hw_aliases_[i];
            if (r.dst < end && r.dst + r.size > dst) continue;
            hw_aliases_[w++] = r;
        }
        hw_aliases_.resize(w);
    }

    // Decodes Switch 2 TIC entries for all draws in a frame, uploading any new textures to RADV.
    using GuestSnapDoneFn = void (*)(void* user);
    void ResolveDrawTextures(const uint8_t* fastmem_base,
                             std::vector<PassBatch>& passes,
                             const std::vector<DrawPacket>& draws,
                             std::vector<DrawResources>& draw_res,
                             uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                             void* user,
                             std::vector<ComputeDispatchPacket>* computes = nullptr,
                             TranslateSpanFn translate_span = nullptr,
                             TranslateSpanWorkerFn translate_span_ts = nullptr,
                             GuestSnapDoneFn on_guest_snap_done = nullptr,
                             const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                             const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals = nullptr,
                             void (*publish_geometry)(void*) = nullptr,
                             struct ConstantPlan* constants = nullptr,
                             GuestSnapDoneFn on_post_snap_drain = nullptr,
                             GuestSnapDoneFn on_post_drain_ready = nullptr,
                             const std::vector<OcclusionQueryOp>* occ_queries = nullptr);

    // Compiles and resolves resources (UBOs, SSBOs, SampledImages, StorageImages) for KeplerCompute dispatches.
    void ResolveComputeDispatches(const uint8_t* fastmem_base,
                                  std::vector<ComputeDispatchPacket>& computes,
                                  uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                  void* user,
                                  bool* io_cb_open = nullptr,
                                  TranslateSpanFn translate_span = nullptr,
                                  bool defer_gw_sync = false,
                                  TranslateSpanWorkerFn translate_span_ts = nullptr,
                                  const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                                  const std::vector<PassBatch>* passes = nullptr);

private:
    struct ResolveSurface;
    inline void EnsureTextureUpload(bool& cb_open);
    bool PromoteArrayTexture(const ResolveSurface& surface);
    bool PromoteMipTexture(const ResolveSurface& surface);
    bool PromoteCubeTexture(const ResolveSurface& surface);
    struct ResolveFrameState;
    inline void FlushTextureUpload(bool& cb_open);
    void PreSyncDrawResources(ResolveFrameState& frame);
    void ResolveSerialBindings(ResolveFrameState& frame);
    void RelocateDrawBindings(ResolveFrameState& frame);
    void ResolveDrawBuffers(ResolveFrameState& frame);
    void PrepareDrawReadbacks(ResolveFrameState& frame);
    void CompleteDrawSnapshot(ResolveFrameState& frame, uint64_t t_snap, uint64_t t_after_wake,
                              GuestSnapDoneFn on_post_snap_drain, GuestSnapDoneFn on_post_drain_ready);
    struct FrameCopyState;
    bool EmitFrameCopies(FrameCopyState& copies, uint32_t pass_limit, uint32_t compute_limit);
    void EmitFrameSplices(FrameCopyState& copies, uint32_t pass_limit, uint32_t compute_limit);
    bool EmitFrameFills(FrameCopyState& copies, uint32_t pass_limit, uint32_t cs_limit);
    bool EnqueueImageReadback(VkImage img, VkImageLayout& cur_layout,
                              VkImageSubresourceRange full_range, VkFormat vk_fmt,
                              uint32_t layer, bool is_3d,
                              int32_t sx0, int32_t sy0, uint32_t sw, uint32_t sh,
                              uint64_t dst_gva, int32_t dst_pitch, int32_t dx0, int32_t dy0,
                              bool already_transfer_src,
                              uint8_t bl_bh = 0u, bool bl_maxwell_gob = false,
                              bool gpu_rb_mark_only = false,
                              VkImageAspectFlags copy_aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                              bool d24_from_f32 = false);
    struct RtSlot;
    struct FrameRecordState;
    inline void InitializeFrameRt(RtSlot& rt, bool opaque);
    void EmitFrameMidReadback(FrameRecordState& frame);
    void EmitFrameComputes(FrameRecordState& frame, uint32_t pass_limit);
    void RecordMeshPass(FrameRecordState& frame, uint32_t p, const PassBatch& pass, bool& any_mesh_pass_emitted);
    void WriteFrameSsbo(FrameRecordState& frame, uint8_t* dst, uint64_t va, uint64_t range);
    void ScanFrameImage(FrameRecordState& frame, bool is_compute, uint32_t idx, uint32_t sub_idx,
                         uint64_t surface_va, uint64_t sh0, uint64_t sh1,
                         VkImage img, VkImageLayout cur_layout, VkFormat fmt,
                         uint32_t w, uint32_t h, uint32_t d,
                         uint32_t mip, uint32_t layer, uint32_t total_mips, uint32_t total_layers,
                         bool is_3d, int32_t pool_slot = -1);
    struct FramePassState;
    void RecordGraphicsPasses(FrameRecordState& frame, const FramePassState& graphics);
    struct PersistentSsboEntry;
    struct ComputeResolveState;
    struct ComputeWorkerBatch;
    struct ComputeBindingState;
    struct ComputeBindingPacket;
    inline void ApplyComputeWriter(ComputeResolveState& frame, PersistentSsboEntry& ge, uint32_t gidx, uint32_t cs_idx);
    inline int32_t MarkComputeWrite(ComputeResolveState& frame, uint64_t gva, uint32_t cs_idx, int32_t hint_idx);
    void ResolveComputeWorkers(ComputeResolveState& frame, ComputeWorkerBatch& batch);
    void ResolveComputeBindings(ComputeResolveState& frame, ComputeBindingState& bindings,
                                const ComputeBindingPacket& packet);
    void FlushPendingUpload();
    void RestoreUnsubmittedLayouts(const struct FrameLayoutSnapshot& snap);
    FrameTimings FinalizeAndSubmitFrame(struct FrameSubmitState& st);
    struct Worker {
        ParallelRecorder* owner = nullptr;
        uint32_t id = 0;
        pthread_t thread{};
        bool running = false;
        VkCommandPool pools[kFramesInFlight]{};
        VkCommandBuffer sec_cbs[kFramesInFlight][kMaxSecCbsPerWorker]{};
        uint32_t sec_cb_allocated[kFramesInFlight]{};
        static constexpr size_t kCisCacheSize = 1024;
        struct CisCacheEntry {
            VkImageView view = VK_NULL_HANDLE;
            VkSampler sampler = VK_NULL_HANDLE;
            uint32_t epoch = 0;
            uint8_t bytes[96]{};
        };
        static constexpr size_t kBufCacheSize = 512;
        struct BufCacheEntry {
            uint64_t va = 0;
            uint32_t range = 0;
            uint32_t type = 0; // 1=UBO, 2=SSBO
            uint8_t bytes[32]{};
        };
        static constexpr size_t kDescSetCacheSize = 256;
        struct DescSetCacheEntry {
            uint64_t hash = 0;
            uint32_t pipe_id = 0;
            uint32_t src_draw_idx = 0;
            uint32_t desc_off = 0;
            uint32_t epoch = 0;
        };
        CisCacheEntry cis_cache[kCisCacheSize]{};
        BufCacheEntry buf_cache[kBufCacheSize]{};
        DescSetCacheEntry desc_set_cache[kDescSetCacheSize]{};
    };
    Worker::BufCacheEntry primary_buf_cache_[Worker::kBufCacheSize]{};

    enum class WorkerJobKind : uint32_t {
        RecordPasses = 0,
        CopyCbufsAndRefreshSsbos = 1,
        ResolveTextures = 2,
        CustomFor = 3,
        SnapshotConstants = 4,
        BgRefreshSsbos = 5,
    };
    void DispatchWorkers(WorkerJobKind kind, uint32_t worker_count = kMaxWorkers);
    void DispatchCustomFor(uint32_t count, uint32_t worker_count, ParallelForFn fn, void* user);
    void BeginWorkerJob(WorkerJobKind kind, uint32_t worker_count);
    void JoinWorkerJob(uint32_t worker_count);
    void PrepareDeferredConstants(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources);
    void CopyDeferredConstants(uint32_t wid);
    void BeginBgSsboRefresh(const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user, uint32_t cur_frame,
                            const std::vector<DrawPacket>* chain_draws = nullptr,
                            std::vector<DrawResources>* chain_resources = nullptr,
                            struct ConstantPlan* chain_constants = nullptr);
    void JoinBgSsboRefresh();
    void RunWorkerBgRefreshSsbos(Worker& w);
    void CopyVertexTransfers();
    void RunWorkerCopyAndRefresh(Worker& w);
    void RunWorkerResolveTextures(Worker& w);

    bool CreateRenderTarget();
    bool EnsureRtSlotSize(uint32_t s, uint32_t w, uint32_t h,
                          VkFormat want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                          bool allow_pool_evict = true,
                          uint8_t want_samples = 1u);
    bool PrepareMipFeedback(const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws);
    size_t ReapCompletedSparse(bool include_ubo);
    bool EnsureDepthSlot(uint32_t s, uint32_t w, uint32_t h, uint32_t layers,
                         VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                         DepthReservation* reservation = nullptr,
                         uint8_t want_samples = 1u);
    struct VolumeTarget {
        int slot = -1;
        uint32_t layer = 0, mip = 0;
        bool layered = false;
    };
    VolumeTarget FindVolumeTarget(uint64_t va, const PassBatch& pass, uint32_t attachment) const;
    int FindOrAllocVolSlot(uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                           uint32_t tex_type, VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                           uint64_t stride = 0, uint32_t req_mips = 0u,
                           uint32_t z_block_depth = 0u);
    int CreateVolSlot(uint32_t s, uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                      uint32_t tex_type, VkFormat fmt, uint32_t req_mips = 0u,
                      uint32_t z_block_depth = 0u, uint64_t stride = 0ull);
    int CreateDepthArraySlot(uint32_t s, uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers,
                             uint32_t mips, uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    void DestroyVolSlot(uint32_t s);
    void DestroyDepthSlot(uint32_t s);
    void DestroyRtSlotImmediate(uint32_t s);
    void RetireRtSlot(uint32_t s, uint64_t retire_frame);
    void RetireDepthSlot(uint32_t s, uint64_t cur_frame);
    void RetireVolSlot(uint32_t s, uint64_t cur_frame);
    void SyncRtArenaMemoryAccount() const;
    bool AllocRtMemory(uint64_t size, uint64_t align, uint32_t mem_type,
                       VkDeviceMemory* out_mem, int32_t* out_arena_id,
                       uint64_t* out_arena_off, uint64_t* out_arena_sz,
                       bool persistent_hint = false);
    void FreeRtMemory(VkDeviceMemory mem, int32_t arena_id, uint64_t arena_off, uint64_t arena_sz);
    void ReapQuiescentRtArenaImages(uint64_t cur_rt_frame);
    uint64_t ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                                   bool is_written, uint64_t (*translate_va)(uint64_t, void*), void* user,
                                   uint32_t* out_sz, TranslateSpanFn translate_span = nullptr,
                                   bool defer_gw_sync = false, bool exact_size = false,
                                   bool is_xfb = false, bool explicit_nvn = false,
                                   bool mark_clamped_ro = false, uint32_t write_pass = 0u);
    void SyncLargeShadowSubRange(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                 const uint8_t* fastmem_base, uint64_t (*translate_va)(uint64_t, void*),
                                 void* user, TranslateSpanFn translate_span = nullptr,
                                 uint32_t cur_frame = 0u);
    bool EnsureLargeShadowRangeSafe(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                    uint32_t cur_frame, const uint8_t* fastmem_base,
                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                    TranslateSpanFn translate_span = nullptr);
    bool EnsureLargeShadowPageSafe(uint32_t eidx, uint32_t page_idx, uint32_t cur_frame,
                                   const uint8_t* fastmem_base,
                                   uint64_t (*translate_va)(uint64_t, void*), void* user,
                                   TranslateSpanFn translate_span = nullptr);
    bool EnsureMeshArena();
    bool CreateDepthTarget();
    bool EnsureDefaultDepthSize(uint32_t w, uint32_t h);
    bool CreatePipeline();
    struct ChunkOccSubSpan {
        uint32_t start_draw = 0;
        uint32_t end_draw = 0;
        uint32_t qslot = 0;
    };
    void RecordSecondaryChunk(Worker& w, uint32_t ci, uint32_t& local_cb, uint32_t fslot, bool pool_ok,
                              const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws,
                              const DrawResources* res_base);
    void RecordPassDraws(VkCommandBuffer cb, const PassBatch& pass,
                         const DrawPacket* draws, const DrawResources* draw_res,
                         uint32_t draw_count, bool is_secondary, Worker* worker = nullptr,
                         uint32_t global_first_draw = 0,
                         const ChunkOccSubSpan* occ_subspans = nullptr,
                         uint32_t occ_subspan_cnt = 0);
    void WorkerLoop(Worker& w);
    static void* WorkerEntry(void* arg);

    VkContext* ctx_ = nullptr;
    VkImage rt_image_ = VK_NULL_HANDLE;
    VkDeviceMemory rt_mem_ = VK_NULL_HANDLE;
    VkImageView rt_view_ = VK_NULL_HANDLE;
    bool rt_initialized_layout_ = false;
    VkImage depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    uint32_t depth_width_ = 0;
    uint32_t depth_height_ = 0;
    bool depth_initialized_layout_ = false;

    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline color_only_pipeline_ = VK_NULL_HANDLE;
    size_t desc_set_size_ = 0;
    size_t desc_binding0_off_ = 0;
    size_t desc_stride_ = 64;
    size_t desc_align_ = 64;
    // Per-draw packed byte offset inside the current frame's half of desc_buf_ (UINT32_MAX if full).
    std::vector<uint32_t> draw_desc_off_;
    size_t draw_desc_bytes_ = 0;
    // Work skipped because the frame's half of desc_buf_ was full.
    // Counted by the recording threads, reported and reset in BeginFrameSlot.
    std::atomic<uint32_t> desc_skip_draws_{0};
    std::atomic<uint32_t> desc_skip_computes_{0};
    std::atomic<uint32_t> desc_skip_mesh_{0};
    uint32_t desc_skip_frames_ = 0;

    DeviceBumpBuffer ubo_ring_{};
    DeviceBumpBuffer vtx_ring_{};
    DeviceBumpBuffer desc_buf_{};
    DeviceBumpBuffer readback_buf_{};
#if !defined(MARIACHII_PUBLIC_BUILD)
    uint32_t native_id_ = 0;
    uint32_t native_written_ = 0;
    std::unique_ptr<DeviceBumpBuffer> native_buf_;
    std::shared_ptr<DebugControlState::NativeBurst> native_burst_;
    void RetireNativeBurst();
    bool RecordNativeBurst(uint32_t request, VkImage image, bool valid);
    void FinishNativeBurst(bool ok, uint64_t frame_seq);
#endif
    DeviceBumpBuffer ssbo_pool_{};
    DeviceBumpBuffer mesh_arena_{};
    size_t task_arena_peak_bytes_ = 0;
    size_t task_arena_window_peak_bytes_ = 0;
    uint32_t task_arena_window_frames_ = 0;
    bool seen_any_mesh_draw_ = false;
    DeviceBumpBuffer mesh_counter_{};
    static constexpr size_t kMeshCountersPerSlot = 256;
    static constexpr size_t kMeshIndFeedbackMax = 2048;
    static constexpr size_t kMeshIndFeedbackBytes = kMeshIndFeedbackMax * sizeof(uint32_t);
    struct MeshIndFeedbackKey {
        uint64_t indirect_gpu_va = 0;
        bool is_task = false;
    };
    std::vector<MeshIndFeedbackKey> mesh_ind_fb_keys_[kFramesInFlight];
    size_t MeshCounterStride() const {
        // Each pass counter is a separate SSBO, including the four-byte atomic.
        const size_t alignment = ctx_->props.limits.minStorageBufferOffsetAlignment;
        return alignment > sizeof(uint32_t) ? alignment : sizeof(uint32_t);
    }
    size_t MeshCounterSlotBytes() const {
        return kMeshCountersPerSlot * MeshCounterStride() + kMeshIndFeedbackBytes;
    }
    std::atomic<size_t> static_vtx_bank_size_{0};
    std::atomic<size_t> static_vtx_bank_used_[2]{{0}, {0}};
    VkDescriptorSetLayout mesh_ind_prep_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_ind_prep_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_ind_prep_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_ind_prep_off_[2]{};
    VkDeviceSize mesh_ind_prep_desc_size_ = 64;
    VkDescriptorSetLayout mesh_dist_atomic_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_dist_atomic_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_dist_atomic_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_dist_atomic_off_[4]{};
    VkDeviceSize mesh_dist_atomic_desc_size_ = 128;

    struct MeshDrawAlloc {
        uint64_t out_off = UINT64_MAX;
        uint64_t out_sz = 0;
        uint64_t payload_off = UINT64_MAX;
        uint64_t payload_sz = 0;
        uint64_t offsets_off = UINT64_MAX;
        uint64_t offsets_sz = 0;
        uint64_t args_off = UINT64_MAX;
        uint32_t groups = 0;
        bool is_indirect = false;
    };
    std::vector<MeshDrawAlloc> mesh_allocs_;

    static constexpr uint32_t kMeshPrepJobsCap = 16384u;
    static constexpr uint32_t kMeshDistJobsCap = 16384u;
    struct MeshPrepJob {
        uint64_t in_va;
        uint64_t out_va;
        uint64_t fb_va;
        uint32_t max_groups;
        uint32_t verts_per_group;
    };
    struct MeshDistJob {
        uint64_t payload_va;
        uint64_t offsets_va;
        uint64_t args_va;
        uint64_t counter_va;
        uint32_t tasks_flags;
        uint32_t payload_words;
        uint32_t capacity_words;
        uint32_t block_words;
        uint32_t vertices_per_group;
        uint32_t max_groups;
        uint32_t pad0;
        uint32_t pad1;
    };
    struct MeshBatchPushConsts {
        uint64_t jobs_va;
        uint32_t count;
        uint32_t pad;
    };
    static_assert(sizeof(MeshPrepJob) == 32 && sizeof(MeshDistJob) == 64 && sizeof(MeshBatchPushConsts) == 16);
    static constexpr size_t kMeshPrepJobsBase = 0u;
    static constexpr size_t kMeshDistJobsBase = static_cast<size_t>(kMeshPrepJobsCap) * sizeof(MeshPrepJob);
    static constexpr size_t kMeshBatchSlotBytes =
        kMeshDistJobsBase + static_cast<size_t>(kMeshDistJobsCap) * sizeof(MeshDistJob);
    DeviceBumpBuffer mesh_batch_buf_{};
    VkPipelineLayout mesh_batch_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_ind_prep_batch_pipe_ = VK_NULL_HANDLE;
    VkPipeline mesh_dist_batch_pipe_ = VK_NULL_HANDLE;
    uint32_t mesh_prep_cursor_ = 0u;
    uint32_t mesh_dist_cursor_ = 0u;

    static constexpr size_t kMeshArenaBytes = 256ull * 1024 * 1024; // demand-sparse virtual cap (0 extra DM unless used)
    static constexpr size_t kIndClampSlotBytes = 2ull * 1024 * 1024;
    static constexpr size_t kIndClampJobsBase = 64u;
    static constexpr size_t kIndClampOutBase = 524288u;
    static constexpr uint32_t kMaxIndClampCmds = 32760u;
    struct IndClampJob {
        uint64_t src_va;
        uint32_t dst_word_off;
        uint32_t index_capacity;
    };
    struct IndClampPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint64_t state_va;
        uint32_t job_count;
        uint32_t limit_x, limit_y, limit_z;
    };
    static_assert(sizeof(IndClampJob) == 16 && sizeof(IndClampPushConsts) == 40);
    static_assert(kIndClampJobsBase + kMaxIndClampCmds * sizeof(IndClampJob) <= kIndClampOutBase);
    static_assert(kIndClampOutBase + kMaxIndClampCmds * 32u <= kIndClampSlotBytes);
    DeviceBumpBuffer ind_clamp_buf_{};
    VkPipelineLayout ind_clamp_layout_ = VK_NULL_HANDLE;
    VkPipeline ind_clamp_pipe_ = VK_NULL_HANDLE;
    struct PassScanFlags {
        uint32_t color_write_mask_or = 0u;
        bool tests_depth = false;
        bool any_draw_writes_depth = false;
        bool has_equal_depth_cmp = false;
        bool tests_stencil = false;
        bool writes_stencil = false;
        bool wrote_ssbo = false;
        bool wrote_xfb = false;
    };
    std::vector<PassScanFlags> pass_scan_flags_;
    std::vector<VkBufferCopy> ssbo_patch_copy_regions_;
    std::vector<uint32_t> ind_draw_off_;
    std::vector<uint32_t> pass_ind_job_first_;
    std::vector<uint32_t> pass_ind_job_count_;
    uint32_t ind_clamp_cursor_ = 0;
    uint32_t ind_clamp_frames_ = 0;
    uint32_t last_ind_clamped_count_ = 0;

    static constexpr uint32_t kSsboHashBlockShift = 10u; // 1024 u32 words = 4 KiB
    static constexpr uint32_t kSsboHashBlockWords = 1u << kSsboHashBlockShift;
    static constexpr uint32_t kMaxSsboHashBlocks = 32768u; // up to 128 MiB of readback SSBOs per frame
    static constexpr uint32_t kSsboHashMinWords = 16384u;  // 64 KiB threshold for GPU hash dispatch
    static constexpr size_t kSsboHashJobsBase = 0u;
    static constexpr size_t kSsboHashOutBase = static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    static constexpr size_t kSsboHashSlotBytes = kSsboHashOutBase + static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    struct SsboHashJob {
        uint64_t src_va;
        uint32_t word_count;
        uint32_t pad;
    };
    struct SsboHashPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint32_t job_count;
        uint32_t pad0;
    };
    struct SsboHashEntryMeta {
        uint32_t entry_idx;
        size_t host_off;
        uint32_t first_job;
        uint32_t block_count;
        uint32_t word_count;
    };
    struct SsboBlockDigest {
        uint32_t h[4]{};
        bool valid = false;
    };
    static_assert(sizeof(SsboHashJob) == 16 && sizeof(SsboHashPushConsts) == 24);
    DeviceBumpBuffer ssbo_hash_buf_{};
    VkPipelineLayout ssbo_hash_layout_ = VK_NULL_HANDLE;
    VkPipeline ssbo_hash_pipe_ = VK_NULL_HANDLE;
    std::vector<SsboHashEntryMeta> ssbo_hash_meta_[kFramesInFlight];
    uint32_t ssbo_hash_job_count_[kFramesInFlight]{};
    bool force_ssbo_block_hash_ = false;
    uint64_t last_rb_hash_skipped_blocks_ = 0;
    uint64_t last_rb_hash_checked_blocks_ = 0;

    static constexpr size_t kSsboCacheBuckets = 65536;
    static constexpr uint8_t kSsboWordGpuWrote = 1u << 0;
    static constexpr uint8_t kSsboWordCpuWrote = 1u << 1;
    static constexpr uint8_t kSsboWordCpuZeroReset = 1u << 2;
    static constexpr uint8_t kSsboWordForceDmaReadback = 1u << 3;
    static constexpr uint8_t kSsboWordDeferredCpuWrote = 1u << 4;
    // Pre-sync witnessed conflicting writers before the CPU patches erased
    // that evidence in the GPU shadow. This does not grow the per-word flags.
    static constexpr uint8_t kSsboWordDeferredReuse = 1u << 5;
    static constexpr uint8_t kSsboDeferredMask = kSsboWordDeferredCpuWrote | kSsboWordDeferredReuse;
    static constexpr uint32_t kLargeSsboPageShift = 12u; // 4 KiB pages (matches kSsboHashBlockShift == 10 words)
    static constexpr uint32_t kLargeSsboPageBytes = 1u << kLargeSsboPageShift;
    static constexpr uint32_t kLargeSsboPageWords = kLargeSsboPageBytes / 4u;
    static constexpr uint32_t kMaxLargeShadowPages = 4096u; // up to 16 MiB demand-tracked per >512 KiB GW SSBO
    static constexpr uint32_t kMaxFullHashLargePages = 16384u; // up to 64 MiB full-page GPU digest scan per entry
    static inline void MixSsboHashWordCpu(uint32_t& hx, uint32_t& hy, uint32_t& hz, uint32_t& hw,
                                          uint32_t w, uint32_t idx) {
        uint32_t a = hx ^ (w * 0x9E3779B1u + idx * 0x85EBCA77u + 0xC2B2AE3Du);
        a = (a << 13) | (a >> 19);
        a *= 0x85EBCA77u;

        uint32_t b = hy + (w ^ (idx * 0x27D4EB2Du)) * 0xC2B2AE3Du;
        b = (b << 17) | (b >> 15);
        b *= 0x165667B1u;

        uint32_t c = hz ^ (a + (w * 0x165667B1u));
        c = (c << 11) | (c >> 21);
        c *= 0x9E3779B1u;

        uint32_t d = hw + (b ^ (c >> 16) ^ w);
        d = (d << 15) | (d >> 17);
        d *= 0x27D4EB2Du;

        hx = a ^ (d >> 13);
        hy = b ^ (a >> 17);
        hz = c ^ (b >> 11);
        hw = d ^ (c >> 15);
    }
    static inline SsboBlockDigest ComputeSsboBlockDigestCpuRaw(const uint8_t* bytes, uint32_t cnt) {
        SsboBlockDigest out{};
        if (bytes == nullptr || cnt == 0u) return out;
        uint32_t ax[64], ay[64], az[64], aw[64];
        for (uint32_t tid = 0u; tid < 64u; ++tid) {
            uint32_t hx = 0x243F6A88u ^ (tid * 0x9E3779B1u) ^ cnt;
            uint32_t hy = 0x85A308D3u ^ (tid * 0x85EBCA77u);
            uint32_t hz = 0x13198A2Eu ^ (tid * 0xC2B2AE3Du) ^ (cnt * 0x165667B1u);
            uint32_t hw = 0x03707344u ^ (tid * 0x27D4EB2Du);
            for (uint32_t i = tid; i < cnt; i += 64u) {
                uint32_t w = 0u;
                std::memcpy(&w, bytes + static_cast<size_t>(i) * 4u, 4u);
                MixSsboHashWordCpu(hx, hy, hz, hw, w, i);
            }
            ax[tid] = hx;
            ay[tid] = hy;
            az[tid] = hz;
            aw[tid] = hw;
        }
        for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
            for (uint32_t tid = 0u; tid < stride; ++tid) {
                const uint32_t salt = stride * 17u + tid;
                const uint32_t o = tid + stride;
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], ax[o], salt);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], ay[o], salt + 1u);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], az[o], salt + 2u);
                MixSsboHashWordCpu(ax[tid], ay[tid], az[tid], aw[tid], aw[o], salt + 3u);
            }
        }
        MixSsboHashWordCpu(ax[0], ay[0], az[0], aw[0], cnt, 0x7F4A7C15u);
        out.h[0] = ax[0];
        out.h[1] = ay[0];
        out.h[2] = az[0];
        out.h[3] = aw[0];
        out.valid = true;
        return out;
    }
    static inline SsboBlockDigest ZeroPageSsboBlockDigest(uint32_t cnt = kLargeSsboPageWords) {
        static constexpr uint8_t kZeroPage[kLargeSsboPageBytes]{};
        if (cnt == kLargeSsboPageWords) {
            static const SsboBlockDigest kZeroFull = ComputeSsboBlockDigestCpuRaw(kZeroPage, kLargeSsboPageWords);
            return kZeroFull;
        }
        return ComputeSsboBlockDigestCpuRaw(kZeroPage, cnt);
    }
    static inline SsboBlockDigest ComputeSsboBlockDigestCpu(const uint8_t* bytes, uint32_t cnt) {
        if (bytes == nullptr || cnt == 0u) return SsboBlockDigest{};
        if (cnt == kLargeSsboPageWords) {
            uint64_t any = 0ull;
            for (uint32_t off = 0u; off < kLargeSsboPageBytes; off += 8u) {
                uint64_t q = 0ull;
                std::memcpy(&q, bytes + off, 8u);
                any |= q;
            }
            if (any == 0ull) return ZeroPageSsboBlockDigest(kLargeSsboPageWords);
        }
        return ComputeSsboBlockDigestCpuRaw(bytes, cnt);
    }
    struct LargeSsboPageShadow {
        uint32_t page_idx = 0;
        uint32_t word_count = 0;
        uint32_t created_frame = 0;
        bool needs_init_sync = false;
        uint32_t shadow_words[kLargeSsboPageWords]{};
        uint32_t gpu_words[kLargeSsboPageWords]{};
        uint8_t shadow_flags[kLargeSsboPageWords]{};
        SsboBlockDigest block_hash{};
    };
    static inline uint64_t HashLargeSsboPageBytes(const uint8_t* p, uint32_t byte_len) {
        uint64_t h0 = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(byte_len);
        uint64_t h1 = 0xbf58476d1ce4e5b9ull;
        uint32_t i = 0u;
        for (; i + 16u <= byte_len; i += 16u) {
            uint64_t a = 0, b = 0;
            std::memcpy(&a, p + i, 8);
            std::memcpy(&b, p + i + 8u, 8);
            h0 = (h0 ^ a) * 0x9e3779b97f4a7c15ull;
            h1 = (h1 ^ b) * 0x94d049bb133111ebull;
            h0 ^= h0 >> 27;
            h1 ^= h1 >> 31;
        }
        for (; i + 4u <= byte_len; i += 4u) {
            uint32_t w = 0;
            std::memcpy(&w, p + i, 4);
            h0 = (h0 ^ w) * 0x9e3779b97f4a7c15ull;
            h0 ^= h0 >> 29;
        }
        uint64_t h = h0 ^ (h1 * 0xbf58476d1ce4e5b9ull);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return h;
    }
    static inline uint64_t ZeroPageInitHash(uint32_t byte_len = kLargeSsboPageBytes) {
        static constexpr uint8_t kZeroPage[kLargeSsboPageBytes]{};
        if (byte_len == kLargeSsboPageBytes) {
            static const uint64_t kZeroFull = HashLargeSsboPageBytes(kZeroPage, kLargeSsboPageBytes);
            return kZeroFull;
        }
        return HashLargeSsboPageBytes(kZeroPage, byte_len);
    }
    template <typename ReadSpanFn>
    static uint64_t HashGuestLargeSsboPageImpl(uint64_t guest_va, uint32_t entry_size, uint32_t page_idx,
                                               const uint8_t* fastmem_base, ReadSpanFn&& read_span,
                                               uint8_t* out_page_bytes) {
        const uint64_t page_off_b = static_cast<uint64_t>(page_idx) << kLargeSsboPageShift;
        if (page_off_b >= entry_size) return 0ull;
        const uint32_t rem = entry_size - static_cast<uint32_t>(page_off_b);
        const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
        if (len_b == 0u) return 0ull;
        const uint64_t base_gva = guest_va + page_off_b;
        uint64_t contig = 0ull;
        const uint64_t cva0 = read_span(base_gva, &contig);
        if (cva0 >= 0x100000ull && cva0 < 0x4000000000ull && contig >= len_b) {
            const uint8_t* p = fastmem_base + cva0;
            if (out_page_bytes != nullptr) std::memcpy(out_page_bytes, p, len_b);
            return HashLargeSsboPageBytes(p, len_b);
        }
        alignas(16) uint8_t tmp[kLargeSsboPageBytes];
        uint32_t done = 0u;
        while (done < len_b) {
            uint64_t cg = 0ull;
            const uint64_t g = base_gva + done;
            const uint64_t c = read_span(g, &cg);
            const uint32_t need = len_b - done;
            if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) {
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
                const uint32_t step = (need < pg_rem) ? need : pg_rem;
                std::memset(tmp + done, 0, step);
                done += step;
                continue;
            }
            const uint32_t take = (need < cg) ? need : static_cast<uint32_t>(cg);
            std::memcpy(tmp + done, fastmem_base + c, take);
            done += take;
        }
        if (out_page_bytes != nullptr) std::memcpy(out_page_bytes, tmp, len_b);
        return HashLargeSsboPageBytes(tmp, len_b);
    }
    struct LargeSsboShadowTable {
        std::vector<std::unique_ptr<LargeSsboPageShadow>> pages; // sorted by page_idx
        std::vector<uint64_t> init_page_hashes; // 64-bit digest of initial guest RAM per 4 KiB page
        std::vector<SsboBlockDigest> page_gpu_hashes; // 128-bit GPU block digest per 4 KiB page (<=64 MiB)
        bool has_pending_init_sync = false;

        bool HasInitPageHash(uint32_t page_idx) const {
            return page_idx < init_page_hashes.size();
        }
        void InitPageHashes(const uint8_t* init_bytes, uint32_t entry_size) {
            if (!init_bytes || entry_size < 4u) {
                init_page_hashes.clear();
                page_gpu_hashes.clear();
                return;
            }
            const uint32_t num_pages = (entry_size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            init_page_hashes.resize(num_pages);
            const bool track_gpu = (num_pages <= kMaxFullHashLargePages);
            if (track_gpu) page_gpu_hashes.resize(num_pages);
            else page_gpu_hashes.clear();
            for (uint32_t p = 0u; p < num_pages; ++p) {
                const uint32_t off_b = p << kLargeSsboPageShift;
                const uint32_t rem = entry_size - off_b;
                const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                init_page_hashes[p] = HashLargeSsboPageBytes(init_bytes + off_b, len_b);
                if (track_gpu) {
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(init_bytes + off_b, len_b >> 2);
                }
            }
        }
        void ExtendInitPageHashes(uint32_t old_size, uint32_t new_size, const uint8_t* full_bytes) {
            if (!full_bytes || new_size < 4u) return;
            const uint32_t new_pages = (new_size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            if (init_page_hashes.empty()) {
                InitPageHashes(full_bytes, new_size);
                return;
            }
            const uint32_t prev_pages = static_cast<uint32_t>(init_page_hashes.size());
            if (new_pages > prev_pages) {
                init_page_hashes.resize(new_pages, 0ull);
            }
            const bool track_gpu = (new_pages <= kMaxFullHashLargePages);
            const bool fill_all_gpu = track_gpu && page_gpu_hashes.empty();
            if (track_gpu) {
                if (new_pages > page_gpu_hashes.size()) page_gpu_hashes.resize(new_pages);
            } else {
                page_gpu_hashes.clear();
            }
            const uint32_t start_p = (old_size > 0u && (old_size & (kLargeSsboPageBytes - 1u)) != 0u)
                                         ? ((old_size - 1u) >> kLargeSsboPageShift)
                                         : (old_size >> kLargeSsboPageShift);
            if (fill_all_gpu) {
                for (uint32_t p = 0u; p < start_p && p < new_pages; ++p) {
                    const uint32_t off_b = p << kLargeSsboPageShift;
                    const uint32_t rem = new_size - off_b;
                    const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(full_bytes + off_b, len_b >> 2);
                }
            }
            for (uint32_t p = start_p; p < new_pages; ++p) {
                const uint32_t off_b = p << kLargeSsboPageShift;
                const uint32_t rem = new_size - off_b;
                const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                init_page_hashes[p] = HashLargeSsboPageBytes(full_bytes + off_b, len_b);
                if (track_gpu) {
                    page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(full_bytes + off_b, len_b >> 2);
                }
            }
        }

        LargeSsboPageShadow* FindPage(uint32_t page_idx) const {
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            return (it != pages.end() && (*it)->page_idx == page_idx) ? it->get() : nullptr;
        }
        bool HasRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size) const {
            if (pages.size() >= kMaxLargeShadowPages) return true;
            if (byte_len == 0u || byte_off >= entry_size) return true;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return true;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            auto it = std::lower_bound(
                pages.begin(), pages.end(), p0,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            for (uint32_t p = p0; p <= p1; ++p, ++it) {
                if (it == pages.end() || (*it)->page_idx != p) return false;
            }
            return true;
        }
        LargeSsboPageShadow* EnsurePage(uint32_t page_idx, uint32_t entry_words,
                                        const uint8_t* pool_entry_base, bool* out_created = nullptr,
                                        uint32_t cur_frame = 0u,
                                        const uint8_t* guest_shadow_bytes = nullptr,
                                        bool mark_gpu_wrote = false) {
            if (out_created) *out_created = false;
            const uint32_t base_w = page_idx << (kLargeSsboPageShift - 2u);
            if (base_w >= entry_words) return nullptr;
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            if (it != pages.end() && (*it)->page_idx == page_idx) {
                return it->get();
            }
            if (pages.size() >= kMaxLargeShadowPages) return nullptr;
            auto pg = std::make_unique<LargeSsboPageShadow>();
            pg->page_idx = page_idx;
            pg->created_frame = cur_frame;
            const uint32_t rem = entry_words - base_w;
            pg->word_count = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
            const size_t nbytes = static_cast<size_t>(pg->word_count) * 4u;
            if (pool_entry_base != nullptr) {
                std::memcpy(pg->gpu_words, pool_entry_base + static_cast<size_t>(base_w) * 4u, nbytes);
                if (guest_shadow_bytes != nullptr) {
                    std::memcpy(pg->shadow_words, guest_shadow_bytes, nbytes);
                } else {
                    std::memcpy(pg->shadow_words, pg->gpu_words, nbytes);
                    if (mark_gpu_wrote) {
                        for (uint32_t lw = 0u; lw < pg->word_count; ++lw) {
                            if (pg->gpu_words[lw] != 0u) pg->shadow_flags[lw] = kSsboWordGpuWrote;
                        }
                    }
                }
            } else if (guest_shadow_bytes != nullptr) {
                std::memcpy(pg->shadow_words, guest_shadow_bytes, nbytes);
                std::memcpy(pg->gpu_words, guest_shadow_bytes, nbytes);
            }
            LargeSsboPageShadow* raw = pg.get();
            pages.insert(it, std::move(pg));
            if (out_created) *out_created = true;
            return raw;
        }
        bool EnsureRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size,
                         const uint8_t* pool_entry_base, uint32_t cur_frame = 0u) {
            if (byte_len == 0u || byte_off >= entry_size) return false;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return false;
            const uint32_t entry_words = entry_size / 4u;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            bool any_created = false;
            for (uint32_t p = p0; p <= p1; ++p) {
                bool cr = false;
                if (!EnsurePage(p, entry_words, pool_entry_base, &cr, cur_frame)) break;
                if (cr) any_created = true;
            }
            return any_created;
        }
    };
    // A GPU writer owns one backing across its in-flight slots. Pre-sync can
    // cache a newer CPU translation before the preceding slot has drained.
    // Keep the writer identity independent of that mutable translation.
    struct SsboWriterMap {
        uint32_t bytes = 0;
        uint32_t key[3]{};
        bool Linear() const { return key[2] == 0; }
        uint64_t Base() const { return key[0] | (static_cast<uint64_t>(key[1]) << 32u); }
        bool operator==(const SsboWriterMap&) const = default;
    };
    template<class Translate>
    static SsboWriterMap DescribeSsboWriter(uint64_t gva, uint32_t bytes, uint64_t cpu,
                                           uint64_t span, Translate next) {
        // The common contiguous case is exact, with no extra translations.
        SsboWriterMap map{bytes, {static_cast<uint32_t>(cpu), static_cast<uint32_t>(cpu >> 32u), 0u}};
        if (span >= bytes) return map;
        // Mix only physical discontinuities. TLB clipping, compaction and
        // page-by-page lookup must agree on an unchanged split mapping.
        uint32_t a = map.key[0], b = map.key[1], c = bytes, d = 0, i = 0;
        for (uint32_t off = 0u; span < bytes - off;) {
            if (!span) span = 4096u - ((gva + off) & 4095u);
            if (span >= bytes - off) break;
            off += static_cast<uint32_t>(span);
            const uint64_t expected = cpu ? cpu + span : 0u;
            span = 0u;
            cpu = next(gva + off, &span);
            if (cpu == expected) continue;
            MixSsboHashWordCpu(a, b, c, d, off, i++);
            MixSsboHashWordCpu(a, b, c, d, static_cast<uint32_t>(cpu), i++);
            MixSsboHashWordCpu(a, b, c, d, static_cast<uint32_t>(cpu >> 32u), i++);
        }
        if (i) {
            map.key[0] = a ^ d;
            map.key[1] = b;
            map.key[2] = c ? c : 1u;
        }
        return map;
    }
    struct PersistentSsboEntry {
        uint64_t guest_va = 0;
        uint64_t host_va[kFramesInFlight]{};
        size_t host_off[kFramesInFlight]{};
        uint32_t size = 0;
        uint32_t pool_sz = 0;
        uint32_t gw_active_size = 0; // 0 = full size; < size when shrunk to explicit descriptor end
        uint32_t frame_max_explicit_sz = 0;
        uint32_t frame_explicit_frame = 0;
        uint8_t frame_had_unbounded = 0;
        uint8_t shrink_streak = 0;
        uint8_t dma_rb_pending_slots = 0;
        uint8_t writer_slots = 0;
        uint32_t last_upload_frame[kFramesInFlight]{};
        uint32_t last_checked_frame = 0;
        uint32_t last_used_frame = 0;
        uint16_t clean_streak = 0;
        uint8_t active_slot = 0;
        bool gpu_written = false;
        bool xfb_only = false;
        bool in_active_ro = false;
        bool clamped_ro = false;
        bool in_gw_range = false;
        bool probed_compute_span = false;
        bool cpu_no_access = false;
        bool last_eff_vis_cpu_visible = false;
        bool tex_alias_sync = false;
        uint32_t tex_alias_last_frame = 0;
        uint32_t tex_alias_lo_off = UINT32_MAX;
        uint32_t tex_alias_hi_off = 0;
        uint8_t gpu_rb_deferred = 0; // 1 = latest GPU writes stay GPU-resident in ssbo_pool_ until flushed
        uint8_t rb_from_deferred = 0; // 1 = current pending readback was flushed from deferred/dormant state
        uint8_t cpu_read_tier = 0; // bitmask of SsboReadWatcher::kTier*
        bool feedback_osc_locked = false;
        uint32_t last_cpu_write_frame = 0;
        uint8_t osc_streak = 0;
        int8_t prev_drain_dir = 0;
        uint16_t gw_drain_count = 0;
        uint32_t last_dma_copy_rb_frame = 0;
        uint32_t gpu_dirty_min_off = UINT32_MAX;
        uint32_t gpu_dirty_max_off = 0;
        double prev_drain_sig = 0.0;
        double prev2_drain_sig = 0.0;
        uint32_t entry_gen = 0;
        uint32_t last_presync_frame = 0;
        uint32_t last_dormant_verify_frame = 0;
        void TouchFromWorker(uint32_t frame) {
            if (__atomic_load_n(&last_used_frame, __ATOMIC_RELAXED) != frame)
                __atomic_store_n(&last_used_frame, frame, __ATOMIC_RELAXED);
        }
        uint32_t last_gpu_write_frame = 0;
        uint32_t last_written_list_frame = 0;
        uint32_t last_prep_visit_frame = 0;
        uint32_t first_gpu_write_cs_idx = UINT32_MAX;
        uint32_t last_gpu_write_cs_idx = UINT32_MAX;
        uint32_t first_gpu_write_pass = UINT32_MAX;
        uint32_t cached_vidx = UINT32_MAX;
        uint64_t last_writer_cs_va = 0;
        uint32_t last_rb_enqueued_frame = 0;
        uint32_t prev_rb_enqueued_frame = 0;
        uint64_t cached_cpu_va = 0;
        uint64_t cached_contig = 0;
        uint64_t cached_tlb_epoch = 0;
        SsboWriterMap writer_map{};
        GpuMapMeta cached_map_meta{};
        uint64_t cached_meta_epoch = 0; // generation of writer_map as well as cached_map_meta
        void QueueDeferredMap(uint32_t slot) {
            writer_slots |= static_cast<uint8_t>(1u << slot);
        }
        std::vector<uint32_t> shadow_words;
        std::vector<uint32_t> gpu_words;   // exact ssbo_pool_ state before in-flight GPU frame shaders execute
        std::vector<uint8_t> shadow_flags; // bit0=GPU wrote, bit1=CPU non-zero wrote, bit2=CPU zero reset
        std::vector<SsboBlockDigest> block_hashes; // 128-bit digest of gpu_words per 4 KiB block
        std::vector<uint32_t> cpu_dirty_page_frame_16k; // last frame guest CPU wrote each 16 KiB page
        std::unique_ptr<LargeSsboShadowTable> large_shadow; // sparse 4 KiB shadows for >512 KiB GW SSBOs
        void EnsureCpuDirtyPageFrame16k() {
            const size_t n_pg = (static_cast<size_t>(size) + 16383u) >> 14u;
            if (cpu_dirty_page_frame_16k.size() < n_pg) {
                cpu_dirty_page_frame_16k.resize(n_pg, 0u);
            }
        }
        bool IsPage16kRecentlyCpuDirty(uint32_t pg16, uint32_t cur_frame) const {
            if (pg16 >= cpu_dirty_page_frame_16k.size()) return false;
            const uint32_t f = __atomic_load_n(&cpu_dirty_page_frame_16k[pg16], __ATOMIC_RELAXED);
            return f != 0u && cur_frame <= f + 16u;
        }
        void MarkPage16kCpuDirtyAtomic(uint32_t pg16, uint32_t cur_frame) {
            if (pg16 < cpu_dirty_page_frame_16k.size()) {
                __atomic_store_n(&cpu_dirty_page_frame_16k[pg16], cur_frame, __ATOMIC_RELAXED);
            }
        }
        bool UsesLargeShadow() const { return gpu_written && size > 524288u; }
        LargeSsboPageShadow* EnsureLargeShadowPage(uint32_t page_idx, const uint8_t* pool_entry_base,
                                                   bool* out_created = nullptr, uint32_t cur_frame = 0u,
                                                   bool mark_gpu_wrote = false) {
            if (!UsesLargeShadow()) return nullptr;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            return large_shadow->EnsurePage(page_idx, size / 4u, pool_entry_base, out_created, cur_frame,
                                            nullptr, mark_gpu_wrote);
        }
        bool EnsureLargeShadowRange(uint64_t byte_off, uint32_t byte_len, const uint8_t* pool_entry_base,
                                    uint32_t cur_frame = 0u) {
            if (!UsesLargeShadow()) return false;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            return large_shadow->EnsureRange(byte_off, byte_len, size, pool_entry_base, cur_frame);
        }
        void InvalidateBlockHash(uint32_t word_idx) {
            if (UsesLargeShadow()) {
                if (large_shadow) {
                    const uint32_t p = word_idx >> kSsboHashBlockShift;
                    if (auto* pg = large_shadow->FindPage(p)) {
                        pg->block_hash.valid = false;
                    }
                    if (p < large_shadow->page_gpu_hashes.size()) {
                        large_shadow->page_gpu_hashes[p].valid = false;
                    }
                }
                return;
            }
            const uint32_t b = word_idx >> kSsboHashBlockShift;
            if (b < block_hashes.size()) block_hashes[b].valid = false;
        }
    };
    static_assert(sizeof(PersistentSsboEntry) <= 400, "keep writer tracking in the existing entry budget");
    static void AbsorbSsboShadowInto(PersistentSsboEntry& dst, uint64_t rel_off,
                                     const PersistentSsboEntry& src, const uint8_t* dst_pool_base);
    inline void RetireSsboVersion(PersistentSsboEntry& e) {
        if (e.cached_vidx != UINT32_MAX) {
            mem_versions_.RemoveEntry(e.cached_vidx);
            e.cached_vidx = UINT32_MAX;
        }
    }
    void EvictContainedRoSsbos(uint64_t gw_gva, uint32_t gw_sz, uint64_t gw_hva,
                               uint32_t cur_frame, uint32_t exclude_idx);
    void EvictStaleXfbSsbos(uint32_t cur_frame, const uint64_t* new_va, const uint64_t* new_end, size_t new_cnt);
    std::vector<PersistentSsboEntry> ssbo_entries_;
    std::vector<uint32_t> ro_ssbo_indices_;
    std::vector<uint32_t> large_ro_ssbo_indices_;
    std::vector<uint32_t> gpu_written_ssbo_indices_;
    std::vector<int32_t> ssbo_hash_;
    FreeListAllocator ssbo_alloc_{};
    struct RetiredSsboSlice { uint64_t off = 0; uint64_t size = 0; uint32_t retire_frame = 0; };
    std::vector<RetiredSsboSlice> retired_ssbo_slices_;
    std::vector<uint32_t> free_ssbo_entry_slots_;
    struct SsboReloc { uint64_t old_hva = 0; uint32_t old_sz = 0; uint64_t new_hva = 0; uint32_t new_sz = 0; };
    std::vector<SsboReloc> ssbo_relocs_;
    void RebuildSsboHash();
    uint32_t ComputeGeometricGwGrowSize(uint32_t eidx, uint32_t min_need, bool exact_size,
                                        TranslateSpanFn translate_span, void* user);
    bool GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                            const uint8_t* fastmem_base,
                            uint64_t (*translate_va)(uint64_t, void*), void* user,
                            TranslateSpanFn translate_span = nullptr);
    struct DeferredGwGrowth {
        uint32_t entry_idx = 0;
        size_t old_off = 0;
        size_t new_off = 0;
        uint32_t old_bytes = 0;
        uint32_t old_words = 0;
        bool copy_old_prefix = false;
        bool is_absorbed_copy = false;
        std::vector<uint8_t> staged_tail;
        bool intermediate = false;
    };
    // Complete the child in its retired slice before overlaying the parent.
    // Its index can be reused immediately, but its slice lives past the drain.
    static inline void AdoptDeferredGwCopies(std::vector<DeferredGwGrowth>& growths,
                                             uint32_t child, uint32_t parent) {
        for (auto& g : growths) {
            if (g.entry_idx != child) continue;
            g.entry_idx = parent;
            g.is_absorbed_copy = true;
            g.intermediate = true;
        }
    }
    static inline bool ApplyDeferredGwGrowthCopies(uint8_t* pool_base, size_t cap,
                                                   const std::vector<DeferredGwGrowth>& growths,
                                                   void (*flush_range)(size_t off, size_t len, void* u) = nullptr,
                                                   void* user = nullptr) {
        if (pool_base == nullptr || growths.empty()) return false;
        bool flushed = false;
        for (const auto& g : growths) {
            if (g.copy_old_prefix && g.old_bytes > 0u && g.old_off != g.new_off &&
                g.old_off + g.old_bytes <= cap && g.new_off + g.old_bytes <= cap) {
                std::memcpy(pool_base + g.new_off, pool_base + g.old_off, g.old_bytes);
                if (flush_range) flush_range(g.new_off, g.old_bytes, user);
                flushed = true;
            }
            if (!g.staged_tail.empty() && g.new_off + g.old_bytes + g.staged_tail.size() <= cap) {
                std::memcpy(pool_base + g.new_off + g.old_bytes, g.staged_tail.data(), g.staged_tail.size());
                if (flush_range) flush_range(g.new_off + g.old_bytes, g.staged_tail.size(), user);
                flushed = true;
            }
        }
        return flushed;
    }
    static inline void ChainDeferredGwRelocation(std::vector<DeferredGwGrowth>& growths,
                                                 uint32_t entry_idx, size_t prev_off,
                                                 size_t next_off) {
        for (auto& g : growths) {
            if (g.entry_idx != entry_idx || g.intermediate) continue;
            if (g.is_absorbed_copy) {
                if (g.new_off >= prev_off) {
                    g.new_off = next_off + (g.new_off - prev_off);
                }
            } else {
                g.new_off = next_off;
                g.copy_old_prefix = true;
                g.staged_tail.clear();
            }
        }
    }
    std::vector<DeferredGwGrowth> deferred_gw_growths_;
    void CommitDeferredGwGrowths();
    std::vector<uint32_t> frame_written_gw_indices_;
    std::vector<uint32_t> worker_written_gw_[kMaxWorkers];
    std::vector<uint32_t> worker_write_candidates_[kMaxWorkers];
    std::vector<uint32_t> recent_written_gw_ring_[4];
    uint32_t gw_written_list_epoch_ = 1u;
    void AdvanceGwWrittenListEpoch() {
        frame_written_gw_indices_.clear();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) worker_written_gw_[w].clear();
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx < ssbo_entries_.size()) {
                ssbo_entries_[gidx].first_gpu_write_pass = UINT32_MAX;
            }
        }
        if (++gw_written_list_epoch_ == 0u) {
            for (auto& e : ssbo_entries_) e.last_written_list_frame = 0u;
            gw_written_list_epoch_ = 1u;
        }
    }
    void ResetGwWrittenTracking() {
        AdvanceGwWrittenListEpoch();
        for (uint32_t i = 0u; i < 4u; ++i) recent_written_gw_ring_[i].clear();
        for (uint32_t i = 0u; i < 4u; ++i) recent_lin_rts_[i].clear();
        for (uint32_t i = 0u; i < 4u; ++i) recent_occ_vas_[i].clear();
        slot_has_same_frame_occ_[0] = slot_has_same_frame_occ_[1] = false;
        slot_has_prev_frame_occ_[0] = slot_has_prev_frame_occ_[1] = false;
    }
    void MarkGwWrittenThisFrame(uint32_t gidx, uint32_t cur_frame, uint32_t write_pass = 0u) {
        if (gidx >= ssbo_entries_.size()) return;
        auto& e = ssbo_entries_[gidx];
        if (e.last_gpu_write_frame != cur_frame) {
            e.first_gpu_write_pass = write_pass;
            e.last_gpu_write_frame = cur_frame;
        } else if (write_pass < e.first_gpu_write_pass) {
            e.first_gpu_write_pass = write_pass;
        }
        const uint32_t ep = gw_written_list_epoch_;
        if (e.last_written_list_frame != ep) {
            e.last_written_list_frame = ep;
            frame_written_gw_indices_.push_back(gidx);
        }
    }
    void MarkGwWrittenFromWorker(uint32_t wid, uint32_t gidx, uint32_t cur_frame, uint32_t write_pass = 0u) {
        if (gidx >= ssbo_entries_.size() || wid >= kMaxWorkers) return;
        auto& e = ssbo_entries_[gidx];
        // AdvanceGwWrittenListEpoch() reset first_gpu_write_pass to UINT32_MAX before any worker
        // starts, so atomically minimizing before publishing last_gpu_write_frame is race-free.
        uint32_t prev_pass = __atomic_load_n(&e.first_gpu_write_pass, __ATOMIC_RELAXED);
        while (write_pass < prev_pass &&
               !__atomic_compare_exchange_n(&e.first_gpu_write_pass, &prev_pass, write_pass,
                                            true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
        if (__atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&e.last_gpu_write_frame, cur_frame, __ATOMIC_RELEASE);
        }
        const uint32_t ep = gw_written_list_epoch_;
        if (__atomic_load_n(&e.last_written_list_frame, __ATOMIC_RELAXED) != ep) {
            if (__atomic_exchange_n(&e.last_written_list_frame, ep, __ATOMIC_RELAXED) != ep) {
                worker_written_gw_[wid].push_back(gidx);
            }
        }
    }
    bool IsSsboWrittenAtOrBeforePass(uint32_t entry_idx, uint32_t cur_frame, uint32_t draw_pass) const {
        if (entry_idx >= ssbo_entries_.size()) return false;
        const auto& se = ssbo_entries_[entry_idx];
        if (__atomic_load_n(&se.last_gpu_write_frame, __ATOMIC_ACQUIRE) != cur_frame) return false;
        return __atomic_load_n(&se.first_gpu_write_pass, __ATOMIC_RELAXED) <= draw_pass;
    }
    void ReapRetiredSsboSlices(uint32_t cur_frame);
    uint32_t EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down = false,
                              uint32_t min_ro_age = 4u, bool allow_gw_evict = true,
                              uint32_t max_gw_age_override = 0u);
    bool AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                        uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                        bool top_down = false);
    uint32_t AllocSsboEntrySlot(PersistentSsboEntry&& ne);
    std::vector<uint32_t> pending_ssbo_readback_[kFramesInFlight];
    bool pending_ssbo_has_cpu_visible_[kFramesInFlight]{};
    bool pending_ssbo_has_prev_frame_read_[kFramesInFlight]{};
    bool pending_ssbo_has_dma_rb_[kFramesInFlight]{};
    bool slot_has_gw_dma_rb_[kFramesInFlight]{};
    bool slot_has_same_frame_occ_[kFramesInFlight]{false, false};
    bool slot_has_prev_frame_occ_[kFramesInFlight]{false, false};
    bool deferred_ubo_trim_pending_ = false;
    uint64_t deferred_ubo_trim_idle_ms_ = 3000ull;
    double ema_cpu_prod_ms_ = 0.0;
    double ema_serial_ms_ = 0.0;
    uint32_t high_cpu_prod_streak_ = 0u;
    uint32_t low_cpu_prod_streak_ = 0u;
    bool passive_overlap_active_ = false;
    bool steady_rendering_ = false;
    bool flush_deferred_gpu_only_ = false;
    uint32_t slot_cpu_rb_first_cs_[kFramesInFlight]{UINT32_MAX, UINT32_MAX};
    uint32_t slot_cpu_rb_last_cs_[kFramesInFlight]{0u, 0u};
    uint32_t slot_mid_rb_max_cs_[kFramesInFlight]{UINT32_MAX, UINT32_MAX};
    uint32_t pending_rb_map_epoch_[kFramesInFlight]{};
    VkEvent guest_writes_event_[kFramesInFlight]{};
    bool guest_writes_armed_[kFramesInFlight]{};
    VkEvent cpu_rb_event_[kFramesInFlight]{};
    std::atomic<bool> cpu_rb_event_armed_[kFramesInFlight]{};
    std::atomic<bool> slot_has_mid_frame_cpu_rb_[kFramesInFlight]{};
    std::atomic<bool> slot_occ_ready_at_mid_rb_[kFramesInFlight]{};
    bool slot_occ_direct_pool_[kFramesInFlight]{false, false};
    void FinalizeOccQuerySlots();
    bool EmitOccQueryResultsCopy();
    uint64_t slot_gen_[kFramesInFlight]{};
    uint64_t next_slot_gen_ = 1ull;
    QueryMapMetaFn query_map_meta_fn_ = nullptr;
    void* query_map_meta_user_ = nullptr;
    SsboReadWatcher* read_watcher_ = nullptr;
    std::vector<SsboReadWatcher::WatchedRange> watched_ssbo_scratch_;
    struct RecentLinearRt {
        uint64_t rt_va = 0;
        uint32_t bytes = 0;
        uint32_t write_frame = 0;
    };
    std::vector<RecentLinearRt> recent_lin_rts_[4];
    struct RecentOccWatch {
        uint64_t query_va = 0;
        uint32_t write_frame = 0;
    };
    std::vector<RecentOccWatch> recent_occ_vas_[4];
    MemoryVersionTable mem_versions_{};
    std::mutex ssbo_drain_mtx_;
    std::atomic<uint64_t> readback_revision_{0};
    // Texels of GPU copies and direct-readback RTs, written back to guest RAM once the frame's fence completes.
    struct CopyReadback {
        uint64_t guest_va = 0;
        int32_t pitch = 0;
        uint32_t row_bytes = 0, rows = 0, buf_off = 0;
        uint16_t width = 0;
        uint8_t bpp = 0;
        uint8_t block_height = 0;     // 0 = pitch-linear; >0 = Tegra block-linear height in GOBs (1..16)
        uint8_t maxwell_gob = 0;      // 0 = Switch 2 native GOB; 1 = Maxwell GOB
        uint8_t gpu_rb_mark_only = 0; // 1 = MarkGuestGpuReadbackPages (don't mark pages CPU-dirty)
        uint8_t d24_from_f32 = 0;     // 1 = quantize D32_SFLOAT readback words into 24-bit D24_UNORM in low bits
    };
    static constexpr uint32_t kCopyReadbackSlotBytes = 8u * 1024u * 1024u;
    DeviceBumpBuffer copy_readback_{};
    std::vector<CopyReadback> pending_copy_readback_[kFramesInFlight];
    uint32_t copy_readback_cursor_ = 0;
    static constexpr uint32_t kMaxOccQueries = 4096u;
    static constexpr uint32_t kOccReadbackSlotBytes = kMaxOccQueries * 16u; // {u64 count, u64 avail}
    struct PendingOccQuery {
        uint64_t guest_va = 0;
        uint32_t first_slot = 0;
        uint32_t slot_count = 0;
        uint32_t span_count = 0;
        bool long_report = true;
        bool overflow = false;
    };
    VkQueryPool occ_query_pools_[kFramesInFlight]{};
    VkQueryPool occ_query_pool_ = VK_NULL_HANDLE;
    DeviceBumpBuffer occ_readback_buf_{};
    std::vector<PendingOccQuery> pending_occ_queries_[kFramesInFlight];
    std::vector<ChunkOccSubSpan> chunk_occ_spans_;
    uint32_t chunk_occ_first_[kMaxSecChunksPerFrame]{};
    uint16_t chunk_occ_cnt_[kMaxSecChunksPerFrame]{};
    uint8_t chunk_submitted_[kMaxSecChunksPerFrame]{};
    std::atomic<uint8_t> occ_qslot_state_[kMaxOccQueries]{};
    uint8_t occ_qslot_valid_[kFramesInFlight][kMaxOccQueries]{};
    uint32_t slot_occ_qslots_[kFramesInFlight]{};
    uint64_t occ_host_results_[kMaxOccQueries * 2u]{};
    uint32_t total_occ_qslots_ = 0;
    StorageWrites pending_cpu_ssbo_patches_;
    uint32_t patch_batch_[16384];
    void CommitPendingStorageWrites();
    struct PendingCpuDmaCopy {
        uint32_t copy_idx = 0;
        uint32_t dst_sei = 0;
        size_t src_vtx_off = 0;
        size_t dst_ssbo_off = 0;
        uint32_t copy_bytes = 0;
    };
    std::vector<PendingCpuDmaCopy> pending_cpu_dma_copies_;
    bool replay_restored_storage_ = false;
#ifdef MARIACHII_HOST_BUILD
    // Stable while the original allocation grows or shrinks. Recycling a slot
    // ends that snapshot's ownership even when the next guest address is equal.
    std::vector<uint8_t> replay_input_live_;
#endif
    struct CbSplicePiece {
        uint32_t entry_idx = 0;
        uint32_t src_in_entry_off = 0;
        uint32_t dst_rel_off = 0;
        uint32_t copy_bytes = 0;
    };
    struct PendingCbSplice {
        uint32_t before_pass_index = 0;
        uint32_t before_compute_index = UINT32_MAX; // UINT32_MAX for graphics pass splice
        uint64_t base_ubo_off = 0;
        uint64_t splice_ubo_off = 0;
        uint32_t cb_size = 0;
        uint32_t first_piece = 0;
        uint32_t piece_count = 0;
    };
    std::vector<PendingCbSplice> pending_cb_splices_;
    std::vector<CbSplicePiece> pending_cb_splice_pieces_;
    struct PreSyncChunk { uint32_t gidx; uint32_t w_begin; uint32_t w_end; uint8_t is_large; uint8_t use_dp; };
    std::vector<PreSyncChunk> psync_chunks_;
    std::vector<uint32_t> psync_need_idx_[kMaxWorkers];
    StorageWrites psync_patches_[kMaxWorkers];
    struct GpuSsboRange { uint64_t gva; uint64_t end; uint64_t hva; uint32_t entry_idx; uint64_t prefix_max_end; bool xfb_only; };
    std::vector<GpuSsboRange> gpu_written_ranges_;
    std::vector<GpuSsboRange> gpu_written_disjoint_;
    std::vector<GpuSsboRange> gpu_written_overlap_ranges_;
    bool gpu_written_has_overlaps_ = false;
    uint64_t gpu_written_min_g_ = 0;
    SkippedVertexStreams skipped_vbs_;
    SafeReadGuestCpuFn safe_read_guest_cpu_ = nullptr;
    void* safe_read_guest_cpu_user_ = nullptr;
    uint64_t gpu_written_max_e_ = 0;
    uint64_t gpu_written_bloom_[kRecGwBloomWords]{};
    bool gpu_written_bloom_all_ = false;
    uint32_t gpu_written_frame_ = 0;
    uint32_t gpu_written_valid_until_ = 0;
    uint64_t gpu_written_ranges_gen_ = 1ull;
    bool gpu_written_dirty_ = true;
    std::atomic<bool> gw_small_reactivated_{false};
    // Complete sorted range index over ALL live gpu_written_ssbo_indices_ (rebuilt only on mutation),
    // fronted by an 8 KiB L1-resident 64 KiB-page bloom filter so transient RO SSBO misses skip binary search.
    std::vector<GpuSsboRange> all_gw_ranges_;
    uint64_t all_gw_min_g_ = 0;
    uint64_t all_gw_max_e_ = 0;
    uint64_t all_gw_bloom_[kRecGwBloomWords]{};
    bool all_gw_bloom_all_ = false;
    uint32_t all_gw_bloom_pages_ = 0u;
    bool all_gw_ranges_dirty_ = true;
    // Mirror range index + L1 bloom over live read-only SSBOs for O(1) InlineBufferWrite overlap checks.
    std::vector<GpuSsboRange> all_ro_ranges_;
    uint64_t all_ro_min_g_ = 0;
    uint64_t all_ro_max_e_ = 0;
    uint64_t all_ro_bloom_[kRecGwBloomWords]{};
    bool all_ro_bloom_all_ = false;
    uint32_t all_ro_bloom_pages_ = 0u;
    bool all_ro_ranges_dirty_ = true;
    void MarkRoSsboRangesDirty() { all_ro_ranges_dirty_ = true; }
    void RefreshAllRoRanges();
    void AddRoBloomPages(uint64_t first_page, uint64_t end);
    bool AllRoBloomMayOverlap(uint64_t gva, uint32_t sz) const {
        if (all_ro_bloom_all_) return true;
        if (sz == 0u) return false;
        const uint64_t p0 = gva & ~0xFFFFull;
        const uint64_t p1 = (gva + static_cast<uint64_t>(sz) - 1ull) & ~0xFFFFull;
        if (p0 == p1) return GwBloomMayContain(all_ro_bloom_, p0);
        if (p1 - p0 > (64ull << 16)) return true;
        for (uint64_t pg = p0; pg <= p1; pg += 0x10000ull) {
            if (GwBloomMayContain(all_ro_bloom_, pg)) return true;
        }
        return false;
    }
    bool any_xfb_ssbo_ = false;
    struct ActiveXfbRange {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t guest_hash = 0;
        uint32_t last_write_frame = 0;
        uint32_t write_draw_idx = UINT32_MAX;
        uint64_t prefix_max_end = 0;
    };
    std::vector<ActiveXfbRange> active_xfb_ranges_;
    bool IsActiveXfbRangeCovered(uint64_t gva, uint32_t need_bytes, uint32_t reader_draw_idx) const;
    uint32_t deferred_prev_drain_slot_ = UINT32_MAX;
    void (*deferred_prev_drain_cb_)(void*) = nullptr;
    void* deferred_prev_drain_user_ = nullptr;
    uint64_t deferred_prev_fence_wait_ns_ = 0ull;
    uint64_t deferred_prev_drain_rb_ns_ = 0ull;
    uint64_t last_resolve_fence_wait_ns_ = 0ull;
    bool defer_patch_shadow_commit_ = false;
    void MarkGpuWrittenDirty() {
        gpu_written_dirty_ = true;
        all_gw_ranges_dirty_ = true;
        all_ro_ranges_dirty_ = true;
        bda_gw_base_dirty_ = true;
        gpu_written_valid_until_ = 0u;
    }
    void RefreshAllGwRanges();
    void ReplaceGwOwners(uint32_t owner, size_t removed, bool growing);
    void MarkComputeTexAliasRange(uint64_t gva, uint64_t sz,
                                  const uint8_t* fastmem_base = nullptr,
                                  uint64_t (*translate_va)(uint64_t, void*) = nullptr,
                                  void* user = nullptr);
    void EnqueueDeferredGpuOnlyReadbacks(uint32_t slot);
    static inline bool IsLazyGpuOnlyReadbackEligible(bool read_watcher_active,
                                                     bool allow_passive_ovl,
                                                     bool capture_active,
                                                     uint32_t sync_mode,
                                                     uint32_t readback_preempt,
                                                     const PersistentSsboEntry& e,
                                                     uint32_t cur_frame) {
        return IsLazyGpuOnlyReadbackEligible(LazyGpuOnlyState{
            .read_watcher_active = read_watcher_active,
            .allow_passive_ovl = allow_passive_ovl,
            .capture_active = capture_active,
            .sync_mode = sync_mode,
            .readback_preempt = readback_preempt,
            .gpu_written = e.gpu_written,
            .host_va0 = e.host_va[0],
            .cpu_no_access = e.cpu_no_access,
            .last_eff_vis_cpu_visible = e.last_eff_vis_cpu_visible,
            .feedback_osc_locked = e.feedback_osc_locked,
            .cpu_read_tier = e.cpu_read_tier,
            .tex_alias_sync = e.tex_alias_sync,
            .last_dma_copy_rb_frame = e.last_dma_copy_rb_frame,
            .size = e.size,
            .gw_drain_count = e.gw_drain_count,
            .last_cpu_write_frame = e.last_cpu_write_frame,
            .cur_frame = cur_frame,
        });
    }
    void AddGwBloomPages(uint64_t first_page, uint64_t end);
    void InsertGwRangeIncremental(uint32_t gidx);
    bool ExpandStorageSpanFast(StorageSpan& span) const;
    bool AllGwBloomMayContainPoint(uint64_t gva) const {
        return all_gw_bloom_all_ || GwBloomMayContain(all_gw_bloom_, gva & ~0xFFFFull);
    }
    bool AllGwBloomMayOverlap(uint64_t gva, uint32_t sz) const {
        if (all_gw_bloom_all_) return true;
        if (sz == 0u) return false;
        const uint64_t p0 = gva & ~0xFFFFull;
        const uint64_t p1 = (gva + static_cast<uint64_t>(sz) - 1ull) & ~0xFFFFull;
        if (p0 == p1) return GwBloomMayContain(all_gw_bloom_, p0);
        if (p1 - p0 > (64ull << 16)) return true;
        for (uint64_t pg = p0; pg <= p1; pg += 0x10000ull) {
            if (GwBloomMayContain(all_gw_bloom_, pg)) return true;
        }
        return false;
    }
    bool OverlapsAllGwRanges(uint64_t gva, uint32_t sz) const {
        if (all_gw_ranges_.empty() || sz == 0u) return false;
        const uint64_t end = gva + sz;
        if (end <= all_gw_min_g_ || gva >= all_gw_max_e_) return false;
        if (!AllGwBloomMayOverlap(gva, sz)) return false;
        size_t lo = 0, hi = all_gw_ranges_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (all_gw_ranges_[mid].prefix_max_end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        for (size_t i = lo; i < all_gw_ranges_.size(); ++i) {
            const auto& r = all_gw_ranges_[i];
            if (r.gva >= end) break;
            if (gva < r.end) return true;
        }
        return false;
    }
    // Lock-free O(log N) exact sub-mip RT matcher mirroring ResolveDrawTextures's match_2d_mip:
    // avoids false-positive serial fallback when an unrelated transient RT lies within [sub_start, sub_end).
    bool HasMatchingSubMipRt(uint64_t tex_gva, uint32_t width, uint32_t height,
                             uint32_t nmip, uint32_t bpp, const TegraMipLevelInfo* tmi,
                             VkFormat want_fmt, uint32_t tic_fmt) const {
        if (nmip < 2u || nmip > 8u || bpp == 0u || tmi == nullptr) return false;
        const auto& entries = image_registry_.Entries();
        if (entries.empty()) return false;
        const uint64_t sub_start = tex_gva + tmi[1].src_offset;
        const uint64_t sub_end = tex_gva + tmi[nmip - 1u].src_offset + tmi[nmip - 1u].src_bytes;
        if (sub_end <= sub_start) return false;
        size_t lo = 0u, hi = entries.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (entries[mid].gpu_va < sub_start) lo = mid + 1u;
            else hi = mid;
        }
        for (size_t idx = lo; idx < entries.size(); ++idx) {
            const auto& e = entries[idx];
            if (e.gpu_va >= sub_end) break;
            if (e.kind != SurfaceKind::Rt) continue;
            if (want_fmt != VK_FORMAT_UNDEFINED &&
                !SurfaceFmtCompatible(e.vk_fmt, (e.flags & ImageRegistry::kFlagIsSrgb) != 0u,
                                      want_fmt, tic_fmt, false,
                                      (e.flags & ImageRegistry::kFlagHasR32Uint) != 0u,
                                      (e.flags & ImageRegistry::kFlagHasE5B9G9R9) != 0u)) {
                continue;
            }
            const uint64_t rel = e.gpu_va - tex_gva;
            for (uint32_t m = 1u; m < nmip; ++m) {
                if (rel != static_cast<uint64_t>(tmi[m].src_offset)) continue;
                const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                if (GobPaddedDimScore(e.width, e.height, mw, mh, bpp) < 256u) {
                    return true;
                }
            }
        }
        return false;
    }
    struct GpuCopyDstRange {
        uint64_t gva;
        uint64_t end;
    };
    std::vector<GpuCopyDstRange> gpu_copy_dst_ranges_;
    std::vector<GpuCopyDstRange> presync_gpu_exec_dsts_;
    std::vector<uint64_t> gpu_copy_src_cva_;
    std::vector<uint64_t> gpu_copy_dst_cva_;
    uint64_t gpu_copy_dst_min_g_ = 0;
    uint64_t gpu_copy_dst_max_e_ = 0;
    uint64_t gpu_copy_dst_built_seq_ = UINT64_MAX;
    const std::vector<GpuCopyPacket>* gpu_copy_dst_built_ptr_ = nullptr;
    void BuildGpuCopyDstRanges(const std::vector<GpuCopyPacket>* copies, uint64_t seq) {
        if (gpu_copy_dst_built_seq_ == seq && gpu_copy_dst_built_ptr_ == copies) return;
        gpu_copy_dst_built_seq_ = seq;
        gpu_copy_dst_built_ptr_ = copies;
        gpu_copy_dst_ranges_.clear();
        gpu_copy_dst_min_g_ = 0;
        gpu_copy_dst_max_e_ = 0;
        if (copies == nullptr || copies->empty()) return;
        gpu_copy_dst_ranges_.reserve(copies->size());
        for (const auto& gp : *copies) {
            if (gp.kind == GpuCopyKind::Fermi2DBlit || gp.kind == GpuCopyKind::DmaImageCopy) continue;
            if (gp.copy_bytes == 0u) continue;
            gpu_copy_dst_ranges_.push_back({gp.dst_va, gp.dst_va + gp.copy_bytes});
        }
        if (gpu_copy_dst_ranges_.empty()) return;
        std::sort(gpu_copy_dst_ranges_.begin(), gpu_copy_dst_ranges_.end(),
                  [](const GpuCopyDstRange& a, const GpuCopyDstRange& b) { return a.gva < b.gva; });
        size_t w = 0u;
        for (size_t i = 0u; i < gpu_copy_dst_ranges_.size(); ++i) {
            const auto& r = gpu_copy_dst_ranges_[i];
            if (w > 0u && r.gva <= gpu_copy_dst_ranges_[w - 1u].end) {
                if (r.end > gpu_copy_dst_ranges_[w - 1u].end) gpu_copy_dst_ranges_[w - 1u].end = r.end;
            } else {
                gpu_copy_dst_ranges_[w++] = r;
            }
        }
        gpu_copy_dst_ranges_.resize(w);
        gpu_copy_dst_min_g_ = gpu_copy_dst_ranges_.front().gva;
        gpu_copy_dst_max_e_ = gpu_copy_dst_ranges_.back().end;
    }
    bool OverlapsGpuCopyDstFast(uint64_t gva, uint32_t sz) const {
        if (gpu_copy_dst_ranges_.empty() || sz == 0u) return false;
        const uint64_t end = gva + sz;
        if (end <= gpu_copy_dst_min_g_ || gva >= gpu_copy_dst_max_e_) return false;
        size_t lo = 0u, hi = gpu_copy_dst_ranges_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (gpu_copy_dst_ranges_[mid].end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        return lo < gpu_copy_dst_ranges_.size() && gpu_copy_dst_ranges_[lo].gva < end;
    }
    uint32_t prof_presync_cnt_ = 0;
    uint32_t prof_presync_kb_ = 0;
    uint32_t prof_presync_dirty_ = 0;
    void SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                             uint64_t (*translate_va)(uint64_t, void*), void* user,
                             TranslateSpanFn translate_span = nullptr);
    void PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      TranslateSpanFn translate_span = nullptr,
                                      TranslateSpanWorkerFn translate_span_ts = nullptr);
    void RefreshGpuWrittenRanges();
    const GpuSsboRange* FindCoveringGpuWrittenRange(uint64_t gva, uint32_t min_bytes = 1u) const {
        const auto& gss = gpu_written_ranges_;
        if (gss.empty() || gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) return nullptr;
        if (!gpu_written_has_overlaps_) {
            size_t lo = 0u, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].gva <= gva) lo = mid + 1u;
                else hi = mid;
            }
            if (lo == 0u) return nullptr;
            const auto& r = gss[lo - 1u];
            return (gva + min_bytes <= r.end) ? &r : nullptr;
        }
        const GpuSsboRange* best = nullptr;
        auto is_better_gw = [&](const GpuSsboRange* cand, const GpuSsboRange* cur) -> bool {
            if (cur == nullptr) return true;
            const uint64_t cand_span = cand->end - cand->gva;
            const uint64_t cur_span = cur->end - cur->gva;
            if (cand_span != cur_span) return cand_span < cur_span;
            const bool cand_exact = (cand->gva == gva);
            const bool cur_exact = (cur->gva == gva);
            if (cand_exact != cur_exact) return cand_exact;
            const uint32_t cand_wf = (cand->entry_idx < ssbo_entries_.size())
                ? __atomic_load_n(&ssbo_entries_[cand->entry_idx].last_gpu_write_frame, __ATOMIC_RELAXED)
                : 0u;
            const uint32_t cur_wf = (cur->entry_idx < ssbo_entries_.size())
                ? __atomic_load_n(&ssbo_entries_[cur->entry_idx].last_gpu_write_frame, __ATOMIC_RELAXED)
                : 0u;
            if (cand_wf != cur_wf) return cand_wf > cur_wf;
            return cand->entry_idx > cur->entry_idx;
        };
        const auto& disj = gpu_written_disjoint_;
        if (!disj.empty()) {
            size_t lo = 0u, hi = disj.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (disj[mid].gva <= gva) lo = mid + 1u;
                else hi = mid;
            }
            if (lo > 0u) {
                const auto& r = disj[lo - 1u];
                if (gva + min_bytes <= r.end && is_better_gw(&r, best)) best = &r;
            }
        }
        const auto& ovl = gpu_written_overlap_ranges_;
        if (!ovl.empty()) {
            size_t lo = 0u, hi = ovl.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (ovl[mid].prefix_max_end <= gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < ovl.size(); ++idx) {
                const auto& r = ovl[idx];
                if (r.gva > gva) break;
                if (gva + min_bytes <= r.end && is_better_gw(&r, best)) {
                    best = &r;
                }
            }
        }
        return best;
    }
    void CollectOverlappingGpuWrittenRanges(uint64_t gva, uint32_t min_bytes,
                                            std::vector<const GpuSsboRange*>& out) const {
        CollectOverlappingSortedRanges(gpu_written_ranges_, gpu_written_min_g_, gpu_written_max_e_,
                                       gva, min_bytes, out);
    }
public:
    template <typename RangeT>
    static void CollectOverlappingSortedRanges(const std::vector<RangeT>& ranges,
                                               uint64_t min_g, uint64_t max_e,
                                               uint64_t gva, uint32_t min_bytes,
                                               std::vector<const RangeT*>& out) {
        out.clear();
        if (ranges.empty() || min_bytes == 0u) return;
        const uint64_t end = gva + min_bytes;
        if (end <= min_g || gva >= max_e) return;
        size_t lo = 0u, hi = ranges.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (ranges[mid].prefix_max_end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        for (size_t idx = lo; idx < ranges.size(); ++idx) {
            const auto& r = ranges[idx];
            if (r.gva >= end) break;
            if (r.end > gva && !r.xfb_only) {
                out.push_back(&r);
            }
        }
    }
private:
    struct WorkerTicSlot { uint32_t tic_idx; uint32_t epoch_live; const CachedTexture* tex; };
    struct SharedTicSlot { std::atomic<uint32_t> state{0}; uint32_t tic_idx_live = 0; uint64_t pool_va = 0; const CachedTexture* tex = nullptr; };
    struct WorkerTscSlot { uint64_t pool_va; uint32_t tsc_idx; uint32_t epoch; uint64_t sampler; };
    struct WorkerSsboSlot { uint64_t gva; uint64_t hva; uint32_t hsz; uint32_t epoch; uint8_t wr; };
    struct WorkerBindSetSlot { uint64_t hash; uint32_t draw_idx; uint32_t epoch_flags; };
    static constexpr uint32_t kWorkerTicSlots = 2048u;
    static constexpr uint32_t kSharedTicSlots = 8192u;
    static constexpr uint32_t kWorkerBindSetSlots = 1024u;
    static constexpr uint32_t kWorkerSsboSlots = 2048u;
    std::vector<WorkerTicSlot> worker_tic_[kMaxWorkers];
    std::unique_ptr<SharedTicSlot[]> shared_tic_;
    std::vector<WorkerTscSlot> worker_tsc_[kMaxWorkers];
    std::vector<WorkerSsboSlot> worker_ssbo_[kMaxWorkers];
    WorkerBindSetSlot worker_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_ssbo_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_tex_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    VbAssignRangeFn pending_vb_assign_fn_ = nullptr;
    void* pending_vb_assign_user_ = nullptr;
    uint32_t worker_tex_epoch_ = 0;
    uint32_t worker_desc_epoch_ = 1u;
    uint64_t cur_tlb_epoch_ = 0;
    uint32_t desc_cache_epoch_ = 1;
    uint32_t ssbo_pool_epoch_ = 1;
    uint32_t ssbo_pool_reset_count_ = 0;
    bool ssbo_reset_retry_active_ = false;
    uint32_t ssbo_ro_evict_epoch_ = 1;
    uint32_t ssbo_gw_add_epoch_ = 1;
    static constexpr uint32_t kRecentGwAddedCap = 16u;
    struct RecentGwSpan { uint64_t gva = 0; uint64_t end = 0; };
    RecentGwSpan recent_gw_added_[kRecentGwAddedCap]{};
    void BumpSsboGwAddEpoch(uint64_t gva, uint64_t end) {
        if (++ssbo_gw_add_epoch_ == 0u) ssbo_gw_add_epoch_ = 1u;
        recent_gw_added_[ssbo_gw_add_epoch_ & (kRecentGwAddedCap - 1u)] = {gva, end};
    }
    bool OverlapsRecentGwOrAll(uint32_t prev_ep, uint64_t gva, uint32_t sz) {
        const uint32_t diff = ssbo_gw_add_epoch_ - prev_ep;
        if (diff == 0u) return false;
        if (prev_ep != 0u && diff <= kRecentGwAddedCap && ssbo_gw_add_epoch_ > prev_ep) {
            const uint64_t end = gva + sz;
            for (uint32_t e = prev_ep + 1u; e <= ssbo_gw_add_epoch_; ++e) {
                const auto& r = recent_gw_added_[e & (kRecentGwAddedCap - 1u)];
                if (gva < r.end && end > r.gva) return true;
            }
            return false;
        }
        RefreshAllGwRanges();
        return OverlapsAllGwRanges(gva, sz);
    }
    uint32_t next_ssbo_entry_gen_ = 1;
    TranslateSpanWorkerFn cur_frame_translate_span_ts_ = nullptr;
    uint32_t prof_ssbo_fence_waits_[4]{};
    uint32_t prof_ssbo_fence_reasons_[6]{}; // 0=non_iso, 1=already_def, 2=large, 3=no_shadow, 4=unaligned, 5=dbl_buf
    uint32_t NextSsboEntryGen() {
        if (++next_ssbo_entry_gen_ == 0u) next_ssbo_entry_gen_ = 1u;
        return next_ssbo_entry_gen_;
    }
    uint64_t oom_sweep_frame_ = 0;
    uint64_t rt_oom_hard_frame_ = 0;
    PresentPaceFn present_pace_fn_ = nullptr;
    void* present_pace_user_ = nullptr;
    PresentDoneFn present_done_fn_ = nullptr;
    void* present_done_user_ = nullptr;
    uint32_t session_gen_ = 0;
    uint64_t next_present_pace_tick_ = 0;
    uint64_t accelerated_period_ns_ = 0, next_physical_flip_ns_ = 0;
    uint64_t menu_last_present_ = 0;
    unsigned menu_pictures_ = 0;
    bool menu_step_ = false;
    uint64_t next_present_seq_ = 0;
    struct PendingPresent {
        uint32_t swap_idx = 0;
        VkSemaphore wait_sem = VK_NULL_HANDLE;
        uint64_t pace_tick = 0;
        uint64_t pres_seq = 0;
        bool guest_picture = false;
    };
    static constexpr size_t kMaxPendingPresents = 4;
    pthread_t present_thread_{};
    bool present_thread_running_ = false;
    bool present_stop_ = false;
    bool present_active_ = false;
    pthread_mutex_t present_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t present_work_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t present_space_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<PendingPresent> present_queue_;
    void EnsurePresentThreadStarted();
    void StopPresentThread();
    bool EnqueueAsyncPresent(uint32_t swap_idx, VkSemaphore wait_sem, uint64_t pace_tick,
                             uint64_t pres_seq, bool guest_picture);
    static void* PresentThreadEntry(void* arg);
    void PresentThreadLoop();
    static constexpr uint32_t kRtArenaBudget = 16;
    static constexpr uint32_t kMaxRtArenas = 2 * kRtArenaBudget; // Smaller overflow arenas under fragmentation.
#ifdef MARIACHII_HOST_BUILD
    static constexpr uint64_t kRtArenaBytes = 64ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 320ull * 1024 * 1024;
#else
    static constexpr uint64_t kRtArenaBytes = 128ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 576ull * 1024 * 1024;
#endif
    struct RtMemArena {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t mem_type = UINT32_MAX;
        FreeListAllocator alloc{};
        uint32_t large_count = 0;
        uint64_t empty_since_frame = 0;
    };
    RtMemArena rt_arenas_[kMaxRtArenas]{};
    uint32_t rt_arena_count_ = 0;
    void ResetSsboPoolSafe(const uint8_t* fastmem_base,
                           uint64_t (*translate_va)(uint64_t, void*), void* user);
    void PurgeSsboPoolForSceneTransition(const uint8_t* fastmem_base,
                                         uint64_t (*translate_va)(uint64_t, void*), void* user);
    ResolveTiming resolve_timing_{};
    StorageTiming storage_timing_{};
    uint64_t ssbo_copy_bytes_ = 0;
    uint64_t ssbo_skip_bytes_ = 0;

    static constexpr uint32_t kMaxSwizzledViews = 16u;
    struct SwizzledViewEntry {
        uint64_t key = 0;
        VkImageView view = VK_NULL_HANDLE;
        CachedTexture tex{};
    };
    struct SwizzledViewTable {
        SwizzledViewEntry entries[kMaxSwizzledViews]{};
        uint32_t count = 0;
    };
    void DestroySwizzledViewTable(SwizzledViewTable*& tbl);

    struct VolSubSliceTable {
        std::deque<SwizzledViewEntry> entries;
    };
    void DestroyVolSubSliceTable(VolSubSliceTable*& tbl);

    struct CubeFaceMipTable {
        CachedTexture tex[24][8]{};
    };

    static constexpr uint32_t kMaxVolSlots = 384;
    struct VolSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        // One-level cube views for a single cube, or upper six faces for two cubes.
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        CubeFaceMipTable* cube_face_mip_table = nullptr;
        CachedTexture tex{};
        CachedTexture cube_tex{};
        CachedTexture cube_array_tex{};
        CachedTexture mip_tex[8]{};
        CachedTexture mip_tex_hi[8]{};
        SwizzledViewTable* swiz_table = nullptr;
        VolSubSliceTable* sub_slice_table = nullptr;
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t layer_stride = 0;
        uint64_t z_slab_stride = 0;
        uint32_t z_block_depth = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 1;
        uint32_t array_layers = 1;
        uint32_t mip_levels = 1;
        uint32_t tex_type = 2; // 2=3D, 3=Cube, 5=2D-Array, 8=Cube-Array
        VkImageSubresourceRange FullRange() const {
            // A 2D-array-compatible 3D image has one array layer but many Z slices.
            return {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, VK_REMAINING_ARRAY_LAYERS};
        }
        uint32_t cube_offsets[8]{};
        uint64_t face_bytes = 0; // block-linear bytes of one cube face's mip chain (0 = unknown)
        // True if va lies in a face's mip data. Faces are layer_stride apart but only face_bytes long,
        // so unrelated small targets packed after the last mip must not alias this cube.
        bool CubeCovers(uint64_t va) const {
            if (layer_stride == 0 || va < gpu_va) return false;
            const uint64_t rel = va - gpu_va;
            return rel / layer_stride < array_layers && (face_bytes == 0 || rel % layer_stride < face_bytes);
        }
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        bool is_4bpp_mutable = false;
        bool supports_storage = false;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t last_write_frame = 0;
        static constexpr uint32_t kMaxVolLayerMasks = 64u;
        uint16_t layer_used_mask = 0;
        uint8_t mip_written_mask = 0;
        uint16_t ever_layer_mip_written_mask[kMaxVolLayerMasks]{};
        void ClearEverMipWritten() {
            std::memset(ever_layer_mip_written_mask, 0, sizeof(ever_layer_mip_written_mask));
        }
        void MarkLayerMipWritten(uint32_t layer, uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            if (layer < kMaxVolLayerMasks) {
                ever_layer_mip_written_mask[layer] |= static_cast<uint16_t>(1u << mip);
            }
        }
        void MarkAllLayersMipWritten(uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            const uint32_t nl = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            for (uint32_t l = 0u; l < nl; ++l) {
                ever_layer_mip_written_mask[l] |= static_cast<uint16_t>(1u << mip);
            }
        }
        void MarkLayerRangeMipWritten(uint32_t first_layer, uint32_t layer_count, uint32_t mip) {
            if (mip >= 8u || mip >= mip_levels) return;
            mip_written_mask |= static_cast<uint8_t>(1u << mip);
            const uint32_t max_l = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            const uint32_t end = (first_layer < max_l)
                                     ? std::min(first_layer + layer_count, max_l)
                                     : first_layer;
            for (uint32_t l = first_layer; l < end; ++l) {
                ever_layer_mip_written_mask[l] |= static_cast<uint16_t>(1u << mip);
            }
        }
        bool IsEverLayerMipWritten(uint32_t layer, uint32_t mip) const {
            if (mip >= 8u || mip >= mip_levels || layer >= kMaxVolLayerMasks) return false;
            return ((ever_layer_mip_written_mask[layer] >> mip) & 1u) != 0u;
        }
        bool AnyEverMipWritten() const {
            const uint32_t nl = (array_layers < kMaxVolLayerMasks) ? array_layers : kMaxVolLayerMasks;
            for (uint32_t l = 0u; l < nl; ++l) {
                if (ever_layer_mip_written_mask[l] != 0u) return true;
            }
            return false;
        }
        // True only for large single-mip transient volumes (e.g. DRS screen arrays or 3D froxel
        // grids >= 384K texels) safe to retire when orphaned; never true for pre-baked persistent
        // LUTs, reflection cubemaps, or mipmapped contact-shadow/decal arrays.
        bool IsTransientLarge() const {
            if (image == VK_NULL_HANDLE || mip_levels > 1u || tex_type == 3u || tex_type == 8u) return false;
            const uint64_t slices = (tex_type == 2u) ? (depth > 0u ? depth : 1u)
                                                     : (array_layers > 0u ? array_layers : 1u);
            return static_cast<uint64_t>(width) * height * slices >= 393216ull;
        }
    };
    VolSlot vol_pool_[kMaxVolSlots]{};
    uint32_t vol_pool_active_ = 0;

    struct RetiredRtImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        VkImageView extra_view1 = VK_NULL_HANDLE;
        VkImageView extra_view2 = VK_NULL_HANDLE;
        VkImageView extra_view3 = VK_NULL_HANDLE;
        VkImageView extra_view4 = VK_NULL_HANDLE;
        VkImageView extra_view5 = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        uint8_t samples = 1;
        bool is_srgb = false;
        bool has_storage = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredDepthImg {
        VkImageView att_view = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_array = VK_NULL_HANDLE;
        VkImageView layer_views[8]{};
        std::vector<VkImageView> layer_mip_views;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        uint8_t samples = 1;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredVolImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        SwizzledViewTable* swiz_table = nullptr;
        VolSubSliceTable* sub_slice_table = nullptr;
        CubeFaceMipTable* cube_face_mip_table = nullptr;
    };
    const CachedTexture* GetOrCreateVolSubSliceView(VolSlot& vl, uint32_t layer,
                                                    uint32_t base_mip, uint32_t mip_count,
                                                    bool as_2d_array);
    std::vector<RetiredRtImg> retired_rts_;
    std::vector<RetiredDepthImg> retired_depths_;
    std::vector<RetiredVolImg> retired_vols_;
    void DestroyRetiredRt(RetiredRtImg& rr);
    void DestroyRetiredDepth(RetiredDepthImg& rd);
    void DestroyRetiredVol(RetiredVolImg& rv);
    void ReapAllRetiredDepths();
    void ReapAllRetiredVols();

    static constexpr uint32_t kMaxSwapImages = 8;
    VkCommandPool primary_pools_[kFramesInFlight]{};
    VkCommandBuffer primary_cbs_[kFramesInFlight]{};
    VkCommandPool upload_pools_[kFramesInFlight]{};
    VkCommandBuffer upload_cbs_[kFramesInFlight]{};
    VkQueryPool query_pools_[kFramesInFlight]{};
    VkFence fences_[kFramesInFlight]{};
    bool fence_submitted_[kFramesInFlight]{};
    std::atomic<uint64_t> fence_submit_gen_[kFramesInFlight]{};
    mutable std::mutex fence_wait_mtx_[kFramesInFlight];
    uint64_t fence_seq_[kFramesInFlight]{};
    // Submission serials include offscreen work and differ from display/timeline IDs.
    uint64_t fence_submit_serial_[kFramesInFlight]{};
    uint64_t completed_submit_serial_ = 0;
    bool sparse_trim_pressure_ = false;
#ifndef MARIACHII_PUBLIC_BUILD
    uint8_t sparse_pressure_band_ = 0;
#endif
    VkSemaphore img_avail_sems_[kFramesInFlight]{};
    VkSemaphore render_done_sems_[kMaxSwapImages]{};
    uint32_t cur_slot_ = 0;
    uint32_t cur_ubo_slot_ = 0;
    double last_gpu_busy_ms_ = 0.0;
    std::atomic<uint64_t> last_known_gpu_busy_ns_{0ull};
    std::atomic<uint64_t> slot_gpu_busy_ns_[kFramesInFlight]{};
    std::atomic<uint64_t> last_known_game_gpu_busy_ns_{0ull};
    std::atomic<uint64_t> slot_game_gpu_busy_ns_[kFramesInFlight]{};
    uint64_t feedback_osc_cs_vas_[16]{};
    uint32_t feedback_osc_cs_sz_[16]{};
    uint32_t feedback_osc_cs_cnt_ = 0u;
    bool IsFeedbackOscCsVa(uint64_t cs_va, uint32_t sz = 0u) const {
        if (cs_va == 0ull) return false;
        for (uint32_t i = 0u; i < feedback_osc_cs_cnt_; ++i) {
            if (feedback_osc_cs_vas_[i] == cs_va && (sz == 0u || feedback_osc_cs_sz_[i] == sz)) return true;
        }
        return false;
    }
    bool RevokeFeedbackOscCsVa(uint64_t cs_va, uint32_t sz = 0u) {
        if (cs_va == 0ull) return false;
        for (uint32_t i = 0u; i < feedback_osc_cs_cnt_; ++i) {
            if (feedback_osc_cs_vas_[i] == cs_va && (sz == 0u || feedback_osc_cs_sz_[i] == sz)) {
                --feedback_osc_cs_cnt_;
                feedback_osc_cs_vas_[i] = feedback_osc_cs_vas_[feedback_osc_cs_cnt_];
                feedback_osc_cs_sz_[i] = feedback_osc_cs_sz_[feedback_osc_cs_cnt_];
                return true;
            }
        }
        return false;
    }
    VkCommandPool primary_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer primary_cb_ = VK_NULL_HANDLE;
    VkCommandPool upload_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb_ = VK_NULL_HANDLE;
    bool has_pending_upload_cb_ = false;
    static constexpr uint32_t kGpuProfileQueries = 2048;
#ifndef MARIACHII_PUBLIC_BUILD
    static constexpr uint32_t kGpuProfileQueryCap = kGpuProfileQueries - 5u;
    static constexpr uint32_t kSimGpuTsCut = kGpuProfileQueries - 5u;
    static constexpr uint32_t kSimGpuTsPreBegin = kGpuProfileQueries - 4u;
    static constexpr uint32_t kSimGpuTsPreEnd = kGpuProfileQueries - 3u;
    static constexpr uint32_t kSimGpuTsBegin = kGpuProfileQueries - 2u;
    static constexpr uint32_t kSimGpuTsEnd = kGpuProfileQueries - 1u;
    static constexpr VkDeviceSize kSimGpuBufBytes = 16ull << 20;
    static constexpr VkDeviceSize kSimGpuChunkBytes = 4ull << 20;
    VkBuffer sim_gpu_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory sim_gpu_mem_ = VK_NULL_HANDLE;
    uint32_t slot_sim_gpu_copies_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_pre_copies_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_post_copies_[kFramesInFlight]{};
    bool slot_sim_gpu_cut_ts_written_[kFramesInFlight]{};
    uint8_t slot_sim_gpu_cut_kind_[kFramesInFlight]{};
    uint32_t slot_sim_gpu_scale_pct_[kFramesInFlight]{};
    double sim_gpu_ns_per_copy_ = 25'000.0;
    double sim_ballast_cut_frac_ = 0.50;
    double sim_ballast_cut_frac_cs_ = 0.35;
    double sim_ballast_cut_frac_pass_ = 0.60;
    uint32_t sim_gpu_next_copies_ = 0u;
    uint32_t sim_gpu_idle_frames_ = 0u;
    bool EnsureSimGpuBuffer();
    void DestroySimGpuBuffer();
    void RecordSimGpuBallastCopies(VkCommandBuffer cb, uint32_t copies, uint32_t copy_offset,
                                   uint32_t q_beg, uint32_t q_end, uint32_t slot);
    uint32_t RecordSimGpuBallastFraction(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                         double cut_frac, bool is_pre_cut, uint32_t* out_total_copies,
                                         uint8_t cut_kind = 0u);
    void RecordSimGpuBallastRemainder(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct,
                                      uint32_t total_copies, uint32_t post_copies);
    void RecordSimGpuBallast(VkCommandBuffer cb, uint32_t slot, uint32_t scale_pct);
    void UpdateSimGpuBallastFromSlot(uint32_t slot, uint64_t ts_frame_start);
#else
    static constexpr uint32_t kGpuProfileQueryCap = kGpuProfileQueries;
#endif
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore img_avail_sem_ = VK_NULL_HANDLE;
    VkSemaphore render_done_sem_ = VK_NULL_HANDLE;
    VkFormat rt_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    uint64_t wsi_frames_presented_ = 0;
    std::atomic<uint64_t> accepted_presents_{0};
    uint64_t gpu_submit_seq_ = 0;
    shader::PipelineCache pipe_cache_{};
    TextureCache tex_cache_{};
    const CachedTexture* fallback_tex_ = nullptr;
    const CachedTexture* neutral_fog_tex_ = nullptr;
    const CachedTexture* neutral_chroma_tex_ = nullptr;
    inline bool IsFallbackTexturePtr(const CachedTexture* t) const noexcept {
        return t == nullptr || t == fallback_tex_ || t == neutral_fog_tex_ || t == neutral_chroma_tex_ ||
               t->view == VK_NULL_HANDLE;
    }
    inline VkImageView FallbackViewForTexType(uint8_t tex_type, const CachedTexture* tex) const noexcept {
        const CachedTexture* base = (tex != nullptr && tex->view != VK_NULL_HANDLE) ? tex : fallback_tex_;
        switch (tex_type) {
        case 0u: return (dummy_1d_view_ != VK_NULL_HANDLE) ? dummy_1d_view_ : (base ? base->view : VK_NULL_HANDLE);
        case 1u: return (dummy_1d_array_view_ != VK_NULL_HANDLE) ? dummy_1d_array_view_ : (base ? base->view : VK_NULL_HANDLE);
        case 3u: return (base && base->view_2d_array != VK_NULL_HANDLE) ? base->view_2d_array : (base ? base->view : VK_NULL_HANDLE);
        case 4u: return (bindless_dummy_3d_view_ != VK_NULL_HANDLE) ? bindless_dummy_3d_view_ : (base ? base->view : VK_NULL_HANDLE);
        case 5u: return (bindless_dummy_cube_view_ != VK_NULL_HANDLE) ? bindless_dummy_cube_view_ : (base ? base->view : VK_NULL_HANDLE);
        case 6u: return (bindless_dummy_cube_array_view_ != VK_NULL_HANDLE) ? bindless_dummy_cube_array_view_ : (base ? base->view : VK_NULL_HANDLE);
        default: return base ? base->view : VK_NULL_HANDLE;
        }
    }
    static constexpr uint32_t kMaxRtSlots = 4096;
    // Private attachments have no guest VA and never participate in the image registry or capture history.
    static constexpr uint32_t kMipTargets = 32;
    static constexpr uint32_t kAllocatedRtSlots = kMaxRtSlots + kMipTargets;
    uint8_t mip_targets_[kMaxPassesPerFrame][8]{}; // one-based scratch index, zero for direct rendering
    struct RtSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImageView view_e5b9g9r9 = VK_NULL_HANDLE;
        VkImageView view_r32_uint = VK_NULL_HANDLE;
        VkImageView view_r64_uint = VK_NULL_HANDLE;
        VkImageView view_rgba_storage = VK_NULL_HANDLE;
        VkImageView view_srgb = VK_NULL_HANDLE;
        CachedTexture tex{};
        CachedTexture tex_unorm{};
        CachedTexture tex_e5b9g9r9{};
        CachedTexture tex_r32_uint{};
        CachedTexture tex_r64_uint{};
        CachedTexture tex_rgba_storage{};
        CachedTexture tex_srgb{};
        SwizzledViewTable* swiz_table = nullptr;
        uint64_t rt_va = 0;
        uint64_t rt_cpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkFormat vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        uint8_t samples = 1;
        bool is_srgb = false;
        bool used_this_frame = false;
        bool ever_rendered = false;
        ColorFirstUse first_use{};
        bool linear_dirty = false;     // pitch-linear RT / StorageImage written this frame; needs GPU->CPU readback
        bool bl_dirty = false;         // compact/offscreen block-linear RT written this frame; needs swizzled readback
        uint8_t bl_bh_gobs = 1;        // effective Tegra block_height_gobs (1..16) for bl_dirty readback
        bool bl_maxwell_gob = false;   // true = Maxwell GOB layout, false = Switch 2 native GOB
        bool cpu_seeded_storage = false; // storage image seeded from CPU guest RAM (not GPU-written)
        bool cpu_seed_dirty = false;     // invalidated by DMA/remapping; needs re-upload before compute read
        uint32_t linear_pitch = 0;     // pitch in bytes when backed by a pitch-linear guest CPU surface
        uint64_t cpu_seed_frame = 0;
        uint64_t cpu_seed_bytes = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        uint64_t last_sampled_frame = 0;
        uint64_t created_frame = 0;
        uint32_t render_frame_count = 0;
        uint64_t scheduled_render_frame = 0;
        uint64_t promo_no_promote_rev = 0;
        uint16_t promo_no_promote_depth = 0;
        uint8_t promo_no_promote_tex_type = 0;
        uint8_t promo_fallback_kind = 0; // 1=single-layer 2D-Array RT fallback, 2=tex_cache fallback
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;

        void MarkRendered(uint64_t frame) {
            if (!ever_rendered || created_frame == 0ull) created_frame = frame;
            if (last_render_frame != frame) {
                if (render_frame_count < UINT32_MAX) ++render_frame_count;
                last_render_frame = frame;
            }
            ever_rendered = true;
        }
        uint64_t PayloadBytes() const {
            return uint64_t{width} * height * SurfaceFormatBpp(vk_fmt);
        }
        // Compact generated images, 1D-packed GPU lookup/lighting strips (e.g. 4096xH),
        // and single-channel (R8) GPU-rendered atlases (e.g. glyph/SDF/font sheets) often
        // have no copy in guest RAM. Only protect sparsely-baked or long-lived read-after-write
        // results; dynamic per-frame RTs (re-rendered every frame) are always safely reclaimable.
        static bool IsCompactShape(uint32_t w, uint32_t h, VkFormat fmt) {
            constexpr uint64_t kMaxPayload = 256ull << 10;
            constexpr uint64_t kMaxStripPayload = 4ull << 20;
            constexpr uint64_t kMaxR8AtlasPayload = 64ull << 20;
            const uint64_t payload = uint64_t{w} * h * SurfaceFormatBpp(fmt);
            const bool packed_strip = (w > 0u && h > 0u) && (w >= 8u * h || h >= 8u * w);
            return payload <= kMaxPayload ||
                   (packed_strip && payload <= kMaxStripPayload) ||
                   (fmt == VK_FORMAT_R8_UNORM && payload <= kMaxR8AtlasPayload);
        }
        bool CompactGpuResult(uint64_t cur_frame = 0ull) const {
            if (!rt_va || !ever_rendered) return false;
            if (!IsCompactShape(width, height, vk_fmt)) return false;
            // Protect one-shot/twice-baked LUTs & font atlases (render_frame_count <= 2,
            // including restored ImageHistory entries), sampled sparsely-baked RTs, and
            // RTs with low render density over their active lifetime [created_frame, last_render_frame].
            // Never use cur_frame - created_frame (which monotonically grows and falsely
            // immortalized abandoned dynamic compact RTs after retirement).
            const uint64_t active_span =
                (last_render_frame > created_frame) ? (last_render_frame - created_frame) : 0ull;
            return (render_frame_count <= 2u) ||
                   (render_frame_count <= 16u &&
                    (last_sampled_frame > 0ull || cur_frame <= last_render_frame + 300ull)) ||
                   (last_sampled_frame > last_render_frame + 30ull) ||
                   (active_span > 120ull &&
                    static_cast<uint64_t>(render_frame_count) * 10ull < active_span);
        }
        bool CanReclaim(uint64_t frame, uint64_t grace) const {
            return last_used_frame + grace < frame && !CompactGpuResult(frame);
        }
    };
    RtSlot rt_pool_[kAllocatedRtSlots]{};
    uint64_t last_scene_transition_frame_ = 0;
    void CopyFeedbackMip(VolSlot& chain, uint32_t mip, RtSlot& temp, bool publish, uint32_t layer = 0u);
    uint32_t rt_pool_active_ = 0;
    uint16_t rt_live_slots_[kMaxRtSlots]{};
    uint32_t rt_live_count_ = 0;
    static constexpr size_t kSurfBloomWords = 512u; // 32,768 bits (4 KiB L1-resident; <3% FP even at 3,054 RTs)
    uint64_t rt_va_bloom_[kSurfBloomWords]{};
    uint64_t vol_va_bloom_[kSurfBloomWords]{};
    uint64_t depth_va_bloom_[kSurfBloomWords]{};
    uint64_t frame_mrt_promote_bloom_[kSurfBloomWords]{};
    std::vector<uint8_t> pass_self_sample_depth_;
    std::vector<uint8_t> pass_has_depth_sample_;
    std::vector<uint8_t> pass_self_sample_rt_;
    std::vector<uint16_t> pass_self_scratch_slots_;
    std::vector<uint32_t> pass_first_self_sample_draw_;
    struct PassSampledSlots {
        static constexpr uint32_t kMaxRts = 32u;
        static constexpr uint32_t kMaxVols = 16u;
        static constexpr uint32_t kMaxDepths = 8u;
        static constexpr uint8_t kOvRt = 1u;
        static constexpr uint8_t kOvVol = 2u;
        static constexpr uint8_t kOvDepth = 4u;
        static constexpr uint8_t kOvAll = 7u;
        uint16_t rts[kMaxRts]{};
        uint16_t vols[kMaxVols]{};
        uint16_t depths[kMaxDepths]{};
        uint8_t rt_cnt = 0u;
        uint8_t vol_cnt = 0u;
        uint8_t depth_cnt = 0u;
        uint8_t overflow_mask = 0u;
        void Clear() { rt_cnt = vol_cnt = depth_cnt = overflow_mask = 0u; }
        void AddRt(uint16_t s) {
            if (overflow_mask & kOvRt) return;
            for (uint8_t i = 0u; i < rt_cnt; ++i) if (rts[i] == s) return;
            if (rt_cnt < kMaxRts) rts[rt_cnt++] = s;
            else overflow_mask |= kOvRt;
        }
        void AddVol(uint16_t s) {
            if (overflow_mask & kOvVol) return;
            for (uint8_t i = 0u; i < vol_cnt; ++i) if (vols[i] == s) return;
            if (vol_cnt < kMaxVols) vols[vol_cnt++] = s;
            else overflow_mask |= kOvVol;
        }
        void AddDepth(uint16_t s) {
            if (overflow_mask & kOvDepth) return;
            for (uint8_t i = 0u; i < depth_cnt; ++i) if (depths[i] == s) return;
            if (depth_cnt < kMaxDepths) depths[depth_cnt++] = s;
            else overflow_mask |= kOvDepth;
        }
        bool HasRt(uint16_t s) const {
            if (overflow_mask & kOvRt) return true;
            for (uint8_t i = 0u; i < rt_cnt; ++i) if (rts[i] == s) return true;
            return false;
        }
        bool HasVol(uint16_t s) const {
            if (overflow_mask & kOvVol) return true;
            for (uint8_t i = 0u; i < vol_cnt; ++i) if (vols[i] == s) return true;
            return false;
        }
        bool HasDepth(uint16_t s) const {
            if (overflow_mask & kOvDepth) return true;
            for (uint8_t i = 0u; i < depth_cnt; ++i) if (depths[i] == s) return true;
            return false;
        }
        void MergeFrom(const PassSampledSlots& o) {
            overflow_mask |= o.overflow_mask;
            if (!(overflow_mask & kOvRt)) {
                for (uint8_t i = 0u; i < o.rt_cnt; ++i) AddRt(o.rts[i]);
            }
            if (!(overflow_mask & kOvVol)) {
                for (uint8_t i = 0u; i < o.vol_cnt; ++i) AddVol(o.vols[i]);
            }
            if (!(overflow_mask & kOvDepth)) {
                for (uint8_t i = 0u; i < o.depth_cnt; ++i) AddDepth(o.depths[i]);
            }
        }
    };
    std::vector<PassSampledSlots> pass_sampled_;
    std::vector<PassSampledSlots> worker_pass_sampled_[kMaxWorkers];
    static inline void BloomInsert(uint64_t bloom[kSurfBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 32767u);
        const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 17) & 32767u;
        bloom[h1 >> 6] |= (1ull << (h1 & 63u));
        bloom[h2 >> 6] |= (1ull << (h2 & 63u));
    }
    static inline bool BloomMayContain(const uint64_t bloom[kSurfBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 32767u);
        if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
        const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 17) & 32767u;
        return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
    }
    static constexpr uint32_t kMaxDepthSlots = kDepthPoolSlots;
    static_assert(kMaxDepthSlots <= UINT16_MAX && kMaxDepthSlots > kMaxPassesPerFrame + 2048u);
    struct DepthSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;       // DEPTH_BIT only: 2D (layers==1) or 2D_ARRAY (layers>1) for sampling
        VkImageView view_array = VK_NULL_HANDLE; // DEPTH_BIT only: always 2D_ARRAY for sampler2DArray/Shadow
        VkImageView att_view = VK_NULL_HANDLE;   // DEPTH_BIT | STENCIL_BIT layered attachment view
        VkImageView layer_views[8]{};            // DEPTH_BIT | STENCIL_BIT per-layer 2D attachment views
        std::vector<VkImageView> layer_mip_views; // [layer * mip_levels + mip] on-demand 2D attachment views
        CachedTexture tex{};
        CachedTexture tex_array{};
        SwizzledViewTable* swiz_table = nullptr;
        uint64_t zeta_va = 0;
        uint64_t layer_stride = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        uint64_t scheduled_render_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        uint32_t mip_offsets[8]{};
        VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool layout_init = false;
        uint8_t layer_used_mask = 0;
        uint8_t ever_layer_used_mask = 0;
        uint8_t guest_zeta_fmt = 0;
        uint8_t samples = 1;
        bool copied_base_depth = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
    };
    int EnsureGpuDepthArraySlot(uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers, uint32_t mips,
                                uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    VkImageView GetDepthLayerMipView(DepthSlot& dl, uint32_t layer, uint32_t mip);
    uint32_t AcquireDepthSlot();
    // Descriptor references point into this storage. Never move it after Init.
    std::unique_ptr<DepthSlot[]> depth_pool_ = std::make_unique<DepthSlot[]>(kMaxDepthSlots);
    uint32_t depth_pool_active_ = 0;
    int16_t dp_ht_head_[256]{};
    std::vector<int16_t> dp_ht_next_;
    // GPU-baked block-compressed texture reinterpretation cache (e.g. R16G16B16A16_UINT / R32G32_UINT /
    // R32G32B32A32_UINT render targets written on GPU and subsequently sampled as BC1..BC7).
    static constexpr uint32_t kMaxBcReinterpSlots = 64;
    struct BcReinterpSlot {
        uint64_t gpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_levels = 1;
        uint32_t swizzle_norm = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t mip_src_render_frame[12]{};
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        CachedTexture tex{};
    };
    BcReinterpSlot bc_reinterp_pool_[kMaxBcReinterpSlots]{};
    struct PendingBcCopy {
        uint16_t bc_slot = 0;
        uint16_t rt_slot = 0;
        uint8_t mip = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t before_pass_index = 0;
        bool flushed = false;
    };
    std::vector<PendingBcCopy> pending_bc_copies_;
    static constexpr uint32_t kMaxRtCropSlots = 16u;
    struct RtSubCropSlot {
        uint64_t gpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t swizzle_norm = 0;
        VkFormat src_vk_fmt = VK_FORMAT_UNDEFINED;
        VkFormat view_vk_fmt = VK_FORMAT_UNDEFINED;
        bool view_is_array = false;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t copied_frame = 0;
        uint32_t copied_write_pass = UINT32_MAX;
        uint64_t copied_rt_render_frame = 0;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        CachedTexture tex{};
    };
    RtSubCropSlot rt_crop_pool_[kMaxRtCropSlots]{};
    struct PendingRtCropCopy {
        uint16_t crop_slot = 0;
        uint16_t rt_slot = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t before_pass_index = 0;
        bool flushed = false;
    };
    std::vector<PendingRtCropCopy> pending_rt_crop_copies_;
    void DestroyRtCropSlot(uint32_t s);
    const CachedTexture* TryResolveRtSubCropTexture(uint32_t rt_slot, uint32_t tic_w, uint32_t tic_h,
                                                    SurfaceViewVariant view_var, uint32_t swizzle_bits,
                                                    uint32_t tic_fmt, bool want_array_view,
                                                    uint64_t cur_frame, uint32_t cur_pass_idx,
                                                    const std::vector<PassBatch>* passes);
    void FlushPendingRtCropCopies(VkCommandBuffer cb, uint32_t pass_limit);
    void DestroyBcReinterpSlot(uint32_t s);
    bool HasGpuBakedBcCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                uint32_t tic_fmt, uint32_t tex_type) const;
    const CachedTexture* TryResolveGpuBakedBcTexture(uint64_t tex_gva, uint32_t width, uint32_t height,
                                                     uint32_t tic_fmt, uint32_t comp_type, bool srgb,
                                                     uint32_t swizzle_bits, uint32_t tex_type,
                                                     uint32_t bh_gobs, uint32_t tws, uint32_t max_mip,
                                                     uint64_t cur_frame, uint32_t cur_pass_idx);
    void FlushPendingBcCopies(VkCommandBuffer cb, uint32_t pass_limit);
    ImageRegistry image_registry_{};
    uint64_t image_registry_revision_ = 0;
    uint64_t rt_struct_epoch_ = 1;
    bool has_6rt_mrt_pass_ = false;
    bool Has2DArrayPromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height, uint32_t depth,
                                  const uint32_t tic[8], VkFormat want_vk_fmt, uint32_t tic_fmt, bool srgb) const;
    bool HasCubePromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height, uint32_t depth,
                               uint32_t tex_type, const uint32_t tic[8], VkFormat want_vk_fmt,
                               uint32_t tic_fmt) const;
    VkImage ViewOwner(const SurfaceMatch& m) const {
        if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) return rt_pool_[m.slot].image;
        if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) return depth_pool_[m.slot].image;
        if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) return vol_pool_[m.slot].image;
        return VK_NULL_HANDLE;
    }
    void RebuildImageRegistry() {
        ++image_registry_revision_;
        image_registry_.Clear();
        image_registry_.Reserve(rt_live_count_ + depth_pool_active_ + vol_pool_active_);
        for (uint32_t li = 0u; li < rt_live_count_; ++li) {
            const uint32_t s = rt_live_slots_[li];
            const auto& r = rt_pool_[s];
            if (r.rt_va != 0 && r.view != VK_NULL_HANDLE) {
                const uint64_t eff_rf = (r.scheduled_render_frame > r.last_render_frame)
                                            ? r.scheduled_render_frame : r.last_render_frame;
                image_registry_.AddRt(static_cast<uint16_t>(s), r.rt_va, r.width, r.height,
                                      r.vk_fmt, r.is_srgb, r.last_used_frame,
                                      r.view_unorm != VK_NULL_HANDLE,
                                      r.view_e5b9g9r9 != VK_NULL_HANDLE,
                                      r.view_r32_uint != VK_NULL_HANDLE,
                                      tegra::RtVkFormatSupportsStorage(
                                          (r.is_srgb && r.view_unorm != VK_NULL_HANDLE)
                                              ? tegra::SrgbToUnormAlias(r.vk_fmt)
                                              : r.vk_fmt) ||
                                          (r.view_rgba_storage != VK_NULL_HANDLE),
                                      eff_rf, r.rt_cpu_va,
                                      r.view_rgba_storage != VK_NULL_HANDLE,
                                      r.view_srgb != VK_NULL_HANDLE,
                                      r.view_r64_uint != VK_NULL_HANDLE);
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& d = depth_pool_[ds];
            if (d.zeta_va != 0 && d.view != VK_NULL_HANDLE) {
                const uint64_t eff_df = (d.scheduled_render_frame > d.last_render_frame)
                                            ? d.scheduled_render_frame : d.last_render_frame;
                image_registry_.AddDepth(static_cast<uint16_t>(ds), d.zeta_va, d.width, d.height,
                                         d.layers, d.mip_levels, d.layer_stride, d.mip_offsets,
                                         d.vk_fmt, d.last_used_frame, d.view_array != VK_NULL_HANDLE, eff_df);
            }
        }
        vol_cube_slots_.clear();
        for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
            const auto& v = vol_pool_[vs];
            if (v.gpu_va != 0 && v.image != VK_NULL_HANDLE) {
                if (v.cube_face_mip_table != nullptr && (v.tex_type == 3u || v.tex_type == 8u)) {
                    vol_cube_slots_.push_back(vs);
                }
                uint8_t mmask = 0u;
                for (uint32_t m = 0u; m < 8u && m < v.mip_levels; ++m) {
                    if (v.mip_views[m] != VK_NULL_HANDLE) mmask |= static_cast<uint8_t>(1u << m);
                }
                image_registry_.AddVol(static_cast<uint16_t>(vs), v.gpu_va, v.width, v.height,
                                       v.depth, v.array_layers, v.mip_levels, v.tex_type,
                                       v.layer_stride, v.face_bytes, v.format, v.last_used_frame,
                                       v.cube_view != VK_NULL_HANDLE,
                                       v.cube_array_view != VK_NULL_HANDLE, mmask,
                                       (v.mip_levels > 1u && v.cube_offsets[1] != 0u) ? v.cube_offsets : nullptr,
                                       v.cpu_va, v.is_4bpp_mutable, v.last_write_frame);
            }
        }
        image_registry_.Finalize();
    }
    const CachedTexture* ResolveSingleCubeMip(const uint32_t* tic, uint64_t frame, int16_t* out_slot = nullptr,
                                              bool allow_create = true, bool* out_need_serial = nullptr,
                                              uint64_t cpu_va_hint = 0ull);
    const CachedTexture* GetRtSwizzledView(RtSlot& r, SurfaceViewVariant variant, uint32_t swizzle_bits,
                                           uint32_t tic_fmt, bool allow_create, uint64_t override_gpu_va = 0ull,
                                           bool want_2d_array = false);
    const CachedTexture* GetDepthSwizzledView(DepthSlot& d, bool want_array, uint32_t swizzle_bits,
                                              uint32_t tic_fmt, uint32_t comp_type, bool allow_create,
                                              uint64_t override_gpu_va = 0ull);
    const CachedTexture* GetVolSwizzledView(VolSlot& v, SurfaceViewVariant variant, uint32_t sub_mip,
                                            bool mip_hi, uint32_t swizzle_bits, uint32_t tic_fmt,
                                            bool allow_create, VkFormat alias_fmt = VK_FORMAT_UNDEFINED,
                                            uint32_t tic_base_mip = 0u, uint32_t tic_mip_count = 0u,
                                            bool for_storage = false);
    const CachedTexture* ResolveRegistryMatchSwizzled(const SurfaceMatch& m, uint32_t swizzle_bits,
                                                      uint32_t tic_fmt, uint32_t comp_type,
                                                      uint64_t cur_frame, bool allow_create,
                                                      bool want_2d_array = false, uint32_t draw_pass = UINT32_MAX,
                                                      VkFormat want_vk_fmt = VK_FORMAT_UNDEFINED,
                                                      uint32_t tic_base_mip = 0u, uint32_t tic_mip_count = 0u);
    inline const CachedTexture* ResolveRegistryMatch(const SurfaceMatch& m, uint64_t cur_frame) {
        if (!m.matched) return nullptr;
        if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) {
            auto& v = vol_pool_[m.slot];
            if (v.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&v.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&v.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::CubeArray && v.cube_array_view != VK_NULL_HANDLE) return &v.cube_array_tex;
            if (m.view == SurfaceViewVariant::Cube && v.cube_view != VK_NULL_HANDLE) return &v.cube_tex;
            if (m.view == SurfaceViewVariant::VolMip && m.sub_mip < 8u && v.mip_views[m.sub_mip] != VK_NULL_HANDLE) {
                return &v.mip_tex[m.sub_mip];
            }
            return &v.tex;
        }
        if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) {
            auto& r = rt_pool_[m.slot];
            if (r.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&r.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&r.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (__atomic_load_n(&r.last_sampled_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&r.last_sampled_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::R32Uint && r.view_r32_uint != VK_NULL_HANDLE) return &r.tex_r32_uint;
            if (m.view == SurfaceViewVariant::R64Uint && r.view_r64_uint != VK_NULL_HANDLE) return &r.tex_r64_uint;
            if (m.view == SurfaceViewVariant::Rgba8Storage && r.view_rgba_storage != VK_NULL_HANDLE) return &r.tex_rgba_storage;
            if (m.view == SurfaceViewVariant::Srgb && r.view_srgb != VK_NULL_HANDLE) return &r.tex_srgb;
            if (m.view == SurfaceViewVariant::E5B9G9R9 && r.view_e5b9g9r9 != VK_NULL_HANDLE) return &r.tex_e5b9g9r9;
            if (m.view == SurfaceViewVariant::Unorm && r.view_unorm != VK_NULL_HANDLE) return &r.tex_unorm;
            return &r.tex;
        }
        if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) {
            auto& d = depth_pool_[m.slot];
            if (d.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&d.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&d.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::DepthArray && d.view_array != VK_NULL_HANDLE) return &d.tex_array;
            return &d.tex;
        }
        return nullptr;
    }
    uint64_t swapchain_rt_va_ = 0;
    uint64_t present_rt_va_ = 0;
    uint32_t present_crop_w_ = 0;
    uint32_t present_crop_h_ = 0;
    bool present_flip_v_ = false;
    uint32_t swapchain_drawn_w_ = 0;
    uint32_t swapchain_drawn_h_ = 0;
    uint64_t last_logged_present_layout_ = 0;
    CachedTexture rt_tex_{};
    bool last_any_matched_rt_ = false;
    PipelineIndex sw2_pipes_;

    // Up to 6 Stage-A SASS->SPIR-V compilers plus submitter assist (throttled dynamically by DM headroom).
    static constexpr uint32_t kMaxAsyncCompileThreads = 6;
    struct AsyncCompileJob {
        uint32_t sw2_idx = 0;
        bool is_mesh = false;
        bool is_swapchain = false;
        bool sync_required = true;
        const uint8_t* fastmem_base = nullptr;
        uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr;
        void* user = nullptr;
        uint64_t vs_gpu_va = 0;
        uint64_t tcs_gpu_va = 0;
        uint64_t tes_gpu_va = 0;
        uint64_t gs_gpu_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t vs_cpu_va = 0;
        uint64_t tcs_cpu_va = 0;
        uint64_t tes_cpu_va = 0;
        uint64_t gs_cpu_va = 0;
        uint64_t fs_cpu_va = 0;
        uint32_t tess_params = 0;
        uint32_t patch_vertices = 0;
        uint64_t task_gpu_va = 0;
        uint64_t mesh_gpu_va = 0;
        uint64_t task_cpu_va = 0;
        uint64_t mesh_cpu_va = 0;
        bool mesh_has_task = false;
        uint32_t mesh_regs[3]{};
        bool has_mesh_prim_hdr = false;
        uint8_t mesh_prim_hdr[256]{};
        const uint8_t* tic_pool_ptr = nullptr;
        uint64_t tic_pool_gpu_va = 0;
        bool has_vtx_attribs = false;
        uint32_t vtx_attrib_regs[kMaxVtxAttribs]{};
        bool has_vb_stride = false;
        uint32_t vb_stride[kMaxVbStreams]{};
        uint32_t topology = 4u;
        uint32_t draw_flags = 0u;
        float point_size = 1.0f;
        bool has_hle_draw_params = false;
        uint32_t hle_cb_bank = 0u;
        uint32_t hle_bv_off = UINT32_MAX;
        uint32_t hle_bi_off = UINT32_MAX;
        VkFormat target_fmt = VK_FORMAT_UNDEFINED;
        uint32_t att_cnt = 1u;
        VkFormat att_fmts[8]{};
        bool has_rt_blend = false;
        uint32_t rt_blend[8]{};
        uint16_t inst_mask = 0u;
        uint8_t tex_cb_slot = 2u;
        bool f2i_nan_indefinite = false;
        bool vp_transform_enabled = true;
        bool is_maxwell_sass = false;
        bool has_xfb = false;
        bool xfb_raster_discard = false;
        uint64_t xfb_layout_hash = 0;
        uint32_t xfb_stream[4]{};
        uint32_t xfb_varying_count[4]{};
        uint32_t xfb_stride[4]{};
        uint32_t xfb_layout[4][32]{};
        uint32_t cmask_packed = 0xFFFFFFFFu;
        uint32_t stencil_st = 0u;
        VkFormat eff_depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        uint8_t msaa_samples = 1u;
        struct FreeDeleter { void operator()(uint8_t* p) const { std::free(p); } };
        std::unique_ptr<uint8_t, FreeDeleter> cbuf_blob;
        uint32_t cbuf_off[5][18]{};
        uint32_t cbuf_sz[5][18]{};
    };
    struct AsyncCompileResult {
        uint32_t sw2_idx = 0;
        bool ok = false;
        bool retry_transient = false;
        uint64_t log_vs_va = 0;
        uint64_t tcs_gpu_va = 0;
        uint64_t tes_gpu_va = 0;
        uint64_t log_gs_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t hint_vs_key = 0;
        uint64_t hint_gs_key = 0;
        shader::CompiledPipeline cp{};
        shader::PipelineCache::PendingAcoJob pending_aco{};
        bool has_pending_aco = false;
    };
    struct AsyncWorkerCtx {
        ParallelRecorder* owner = nullptr;
        uint32_t id = 0;
    };
    static void* AsyncCompileWorkerEntry(void* arg);
    void AsyncCompileWorkerLoop(uint32_t worker_id);
    void CompileQueuedPipeline(const AsyncCompileJob& job, shader::WorkerIrScratch* ir_scratch = nullptr);
    shader::WorkerIrScratchPtr sync_ir_scratch_;
    AsyncWorkerCtx async_worker_ctx_[kMaxAsyncCompileThreads]{};
    pthread_t async_threads_[kMaxAsyncCompileThreads]{};
    bool async_thread_running_[kMaxAsyncCompileThreads]{};
    bool async_workers_running_ = false;
    std::atomic<bool> async_stop_{false};
    std::atomic<bool> async_has_completed_{false};
    uint32_t async_sync_outstanding_ = 0; // queued and compiling sync/critical Stage-A jobs, under async_mtx_
    uint32_t async_bg_outstanding_ = 0;   // queued and compiling non-blocking gameplay Stage-A jobs, under async_mtx_
    uint32_t async_waiting_all_ = 0;      // protected by async_mtx_
    std::atomic<uint32_t> async_outstanding_atomic_{0};
    uint32_t async_active_compilers_ = 0; // active CompileQueuedPipeline count, under async_mtx_
    pthread_cond_t async_idle_ = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t async_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t async_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<AsyncCompileJob> async_jobs_;
    std::deque<AsyncCompileJob> async_bg_jobs_;
    std::vector<AsyncCompileResult> async_completed_;

    // Workers own immutable compiler inputs. Required builds overlap resource
    // preparation and always join on the render owner before recording.
    static constexpr uint32_t kMaxBgAcoThreads = 4;
    struct BgAcoCompleted {
        shader::PipelineCache::PendingAcoJob job{};
        shader::CompiledPipeline built{};
        bool ok = false;
        bool transient_oom = false;
    };
    static void* BgAcoWorkerEntry(void* arg);
    void BgAcoWorkerLoop(uint32_t worker_id);
    void EnsureBgAcoWorkersStarted();
    void StopBgAcoWorkers();
    void EnqueueTier1Upgrade(shader::PipelineCache::PendingAcoJob&& job);
    AsyncWorkerCtx bg_aco_ctx_[kMaxBgAcoThreads]{};
    pthread_t bg_aco_threads_[kMaxBgAcoThreads]{};
    bool bg_aco_thread_running_[kMaxBgAcoThreads]{};
    bool bg_aco_workers_running_ = false;
    bool bg_aco_enabled_ = false;
    uint64_t SeparateColdBuildsFromUploads();
    void FinishRequiredBuilds();
    bool early_aco_required_ = false;
    uint32_t steady_3d_frames_ = 0;
    uint64_t pso_retire_epoch_ = 0;
    std::atomic<bool> bg_aco_stop_{false};
    uint32_t bg_aco_outstanding_ = 0;
    std::atomic<uint32_t> bg_aco_outstanding_atomic_{0};
    uint32_t bg_aco_active_ = 0;
    uint32_t bg_aco_tier1_outstanding_ = 0;
    uint32_t bg_aco_tier1_active_ = 0;
    mutable pthread_mutex_t bg_aco_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t bg_aco_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<shader::PipelineCache::PendingAcoJob> bg_aco_jobs_;
    std::deque<shader::PipelineCache::PendingAcoJob> bg_aco_tier1_jobs_;
    std::vector<BgAcoCompleted> bg_aco_completed_;
    struct Sw2ComputePipeVariant {
        uint64_t active_sig = 0;
        uint32_t pipe_id = 0;
        std::vector<uint64_t> covered_keys; // sorted mapped SSBO probe keys covered by this variant
    };
    struct Sw2ComputePipeEntry {
        uint32_t shared_mem = 0;
        uint64_t cs_va = 0;
        uint64_t wg_key = 0;
        uint32_t pipe_id = 0; // 0 = failed
        bool per_dispatch_variants = false;
        std::vector<shader::UnboundSsboSlot> unbound_slots;
        std::vector<shader::UnboundSsboSlot> mapped_slots;
        std::vector<uint64_t> keep_ssbo_keys;
        std::vector<shader::UnboundSsboSlot> probe_slots;
        std::vector<Sw2ComputePipeVariant> variants;
    };
    static inline uint64_t HashComputePipeKey(uint64_t cs_va, uint64_t wg_key, uint32_t shared_mem) {
        uint64_t ch = (cs_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ shared_mem;
        ch ^= ch >> 33;
        ch *= 0xff51afd7ed558ccdull;
        ch ^= ch >> 33;
        return ch;
    }
    static constexpr size_t kSw2ComputePipeHashBuckets = 4096;
    std::vector<Sw2ComputePipeEntry> sw2_compute_pipes_;
    std::vector<int32_t> sw2_compute_pipe_hash_;
    struct ShaderCodeStamp {
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t hash = 0;
        uint32_t bytes = 0;
        bool cpu_contiguous = true;
    };
    std::unordered_map<uint64_t, ShaderCodeStamp> shader_code_stamps_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_cpu_spans_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_gva_spans_;
    std::vector<std::pair<uint64_t, uint64_t>> shader_exact_gva_spans_;
    uint64_t shader_gva_min_ = UINT64_MAX;
    uint64_t shader_gva_max_ = 0ull;
    uint64_t last_verified_shader_tlb_epoch_ = UINT64_MAX;
    bool shader_range_dirty_ = false;
    bool shader_cache_inval_requested_ = false;
    bool has_any_batch_transfer_cs_ = false;
    static inline uint64_t ComputeIndexedVbBytesFromRing(const DrawPacket& d, const DrawResources& dr,
                                                         const DrawRenderState& /*st*/, uint32_t stride,
                                                         uint64_t vb_bias_b, const uint8_t* ib_base,
                                                         uint64_t ib_cap, bool* out_exact = nullptr) {
        if (out_exact) *out_exact = false;
        if (!dr.indexed || dr.ib_in_ssbo || dr.indirect_gpu_va != 0u || d.vertex_count == 0u ||
            stride == 0u || dr.host_ib_off == UINT64_MAX) {
            return stride;
        }
        if (dr.indexed_mv > 0u) {
            if (out_exact) *out_exact = true;
            const uint64_t bias_v = vb_bias_b / stride;
            const uint64_t span_v = (dr.indexed_mv > bias_v) ? (static_cast<uint64_t>(dr.indexed_mv) - bias_v) : 1ull;
            return span_v * static_cast<uint64_t>(stride);
        }
        if (ib_base == nullptr || ib_cap == 0ull) return stride;
        const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
        const uint64_t ib_bytes = static_cast<uint64_t>(d.vertex_count) * isz;
        if (dr.host_ib_off > ib_cap || ib_bytes > ib_cap - dr.host_ib_off) return stride;
        const uint8_t* p = ib_base + dr.host_ib_off;
        uint32_t max_idx = 0u;
        bool any = false;
        if (isz == 2u) {
            for (uint32_t i = 0u; i < d.vertex_count; ++i) {
                uint16_t v = 0u;
                std::memcpy(&v, p + static_cast<size_t>(i) * 2u, 2u);
                if (v == 0xFFFFu) continue;
                if (!any || v > max_idx) { max_idx = v; any = true; }
            }
        } else if (isz == 4u) {
            for (uint32_t i = 0u; i < d.vertex_count; ++i) {
                uint32_t v = 0u;
                std::memcpy(&v, p + static_cast<size_t>(i) * 4u, 4u);
                if (v == 0xFFFFFFFFu) continue;
                if (!any || v > max_idx) { max_idx = v; any = true; }
            }
        } else {
            for (uint32_t i = 0u; i < d.vertex_count; ++i) {
                const uint8_t v = p[i];
                if (!any || v > max_idx) { max_idx = v; any = true; }
            }
        }
        if (!any) return stride;
        if (out_exact) *out_exact = true;
        const int64_t top_v = static_cast<int64_t>(max_idx) + static_cast<int64_t>(dr.base_vertex) + 1ll;
        const int64_t bias_v = static_cast<int64_t>(vb_bias_b / stride);
        const int64_t span_v = top_v - bias_v;
        if (span_v <= 1ll) return stride;
        return static_cast<uint64_t>(span_v) * static_cast<uint64_t>(stride);
    }
    inline uint64_t ComputeIndexedVbBytes(const DrawPacket& d, const DrawResources& dr,
                                          const DrawRenderState& st, uint32_t stride,
                                          uint64_t vb_bias_b, bool* out_exact = nullptr) const {
        return ComputeIndexedVbBytesFromRing(d, dr, st, stride, vb_bias_b,
                                             vtx_ring_.MappedBase(), vtx_ring_.Capacity(), out_exact);
    }

    struct CsParSlot {
        uint64_t resolved_lo = 0;
        uint64_t resolved_hi = 0;
        uint32_t pipe_id = 0;
        uint8_t mode = 0;        // 0 = full serial, 1 = partial serial (pipe+inits done), 2 = completely done
        uint8_t has_par_img = 0; // 1 if any b.type == 2u/3u binding was resolved in parallel
    };
    struct CsParSsboTouch {
        uint32_t entry_idx = 0;
        uint32_t ci = 0;
        uint32_t first_ci = UINT32_MAX;
        uint32_t explicit_end = 0;
        uint8_t is_written = 0;
        uint8_t is_gw = 0;
        uint8_t has_unbounded = 0;
    };
    struct CsParImgTouch {
        uint16_t slot = 0;
        uint8_t kind = 0;     // 0=Rt, 1=VolAllMip, 2=VolCubeFace, 3=VolHi6
        uint8_t is_write = 0; // b.type == 3u && (b.is_written || !b.is_read)
        uint8_t mip = 0;
        uint8_t face = 0;
    };
    struct CsParEphemCheck {
        uint32_t ci = 0;
        uint16_t bi = 0;
        uint32_t alloc_sz = 0;
        uint32_t explicit_sz = 0;
        uint64_t gva = 0;
    };
    std::vector<CsParSlot> cs_par_slots_;
    std::vector<CsParSsboTouch> cs_par_touches_[kMaxWorkers];
    std::vector<CsParImgTouch> cs_par_img_touches_[kMaxWorkers];
    std::vector<CsParEphemCheck> cs_par_ephem_[kMaxWorkers];

    Worker workers_[kMaxWorkers]{};

    // Per-frame parallel job state (lock-free work stealing over passes, cbufs, VBs, SSBOs, and textures)
    struct PendingVtxCopy {
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        uint32_t sz = 0;
    };
    std::vector<PendingVtxCopy> pending_vtx_copies_;
    struct DeferredCbufCopy {
        uint64_t gva = 0;
        uint32_t sz = 0;
        uint8_t* dst = nullptr;
        uint64_t host_va = 0;
    };
    std::vector<DeferredCbufCopy> deferred_cbufs_;
    std::vector<uint32_t> ssbo_refresh_indices_;
    struct PtrListFillBatch {
        uint32_t pass_index = 0;
        uint32_t before_cs_index = UINT32_MAX;
        uint32_t first_region = 0;
        uint32_t region_count = 0;
        bool src_in_ssbo = false;
    };
    std::vector<PtrListFillBatch> ptr_list_fills_;
    std::vector<VkBufferCopy> ptr_list_copy_regions_;

    static constexpr uint32_t kMaxLargeSsbos = 32;
    uint32_t large_ssbo_indices_[kMaxLargeSsbos]{};
    uint32_t large_ssbo_count_ = 0;
    std::atomic<uint32_t> large_ssbo_changed_[kMaxLargeSsbos]{};
    struct LargeSsboSlice {
        uint32_t li = 0;
        uint32_t q0 = 0;
        uint32_t q1 = 0;
    };
    std::vector<LargeSsboSlice> large_ssbo_slices_;
    std::atomic<uint32_t> next_large_ssbo_slice_{0};
    bool bg_prev_slot_idle_ = false;
    std::vector<uint32_t> dma_rb_guest_tmp_;
    std::atomic<uint32_t> large_copy_done_{0};
    struct HwAliasRange {
        uint64_t dst = 0;
        uint64_t src = 0;
        uint64_t size = 0;
    };
    uint8_t* guest_dirty_pages_ = nullptr;
    uint8_t* dirty_ring_[4]{};
    bool use_dirty_ring_ = false;
    bool scrub_retired_dirty_ = true;
    bool dirty_snapshot_active_ = false;
    std::atomic<uint32_t> cur_dirty_ring_idx_{0u};
    std::atomic<uint32_t> slot_dirty_ring_idx_[kFramesInFlight]{{UINT32_MAX}, {UINT32_MAX}};
    const uint8_t* dp_cur_ = nullptr;
    const uint8_t* dp_prev_ = nullptr;
    uint8_t* dp_scrub_ = nullptr;
    static constexpr size_t kUnitDirtyFrameEntries = cpu::kDirtyPageEntries >> 2; // 524,288 x 64 KiB = 2 MiB
    std::vector<uint32_t> unit_dirty_frame_;
    inline bool WasCpuRangeDirtySince(uint64_t cpu_va, uint64_t sz, uint32_t since_frame) const {
        if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
            unit_dirty_frame_.size() != kUnitDirtyFrameEntries) {
            return true;
        }
        const uint64_t end_va = cpu_va + sz - 1ull;
        if (!frame_hw_aliases_.empty() &&
            cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_) {
            return true;
        }
        if (IsDirtyPageRange(cpu_va, sz)) return true;
        const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u;
        const uint8_t* dp_next = dirty_ring_[(cur_didx + 1u) & 3u];
        if (dp_next != nullptr && cpu::IsGuestDirtyPageRange(dp_next, cpu_va, sz)) return true;
        const uint64_t u0 = cpu_va >> (cpu::kDirtyPageShift + 2u);
        const uint64_t u1 = end_va >> (cpu::kDirtyPageShift + 2u);
        if ((u1 - u0) + 1ull >= kUnitDirtyFrameEntries) return true;
        constexpr uint64_t kUdfMask = kUnitDirtyFrameEntries - 1ull;
        const uint32_t* udf = unit_dirty_frame_.data();
        for (uint64_t u = u0; u <= u1; ++u) {
            if (udf[u & kUdfMask] >= since_frame) return true;
        }
        return false;
    }
    inline bool WasGvaRangeDirtySince(
        uint64_t gva, uint64_t sz, uint32_t since_frame,
        uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
        uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user) const {
        if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
            unit_dirty_frame_.size() != kUnitDirtyFrameEntries ||
            (!translate_span && !translate_va)) {
            return true;
        }
        uint64_t done = 0ull;
        while (done < sz) {
            uint64_t contig = 0ull;
            uint64_t cpu = 0ull;
            const uint64_t cur_gva = gva + done;
            if (translate_span) {
                cpu = translate_span(cur_gva, &contig, user);
            } else {
                cpu = translate_va(cur_gva, user);
                contig = 0x1000u - static_cast<uint32_t>(cur_gva & 0xFFFu);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t page_rem = 4096ull - (cur_gva & 0xFFFull);
                done += (sz - done < page_rem) ? (sz - done) : page_rem;
                continue;
            }
            const uint64_t take = (sz - done < contig) ? (sz - done) : contig;
            if (WasCpuRangeDirtySince(cpu, take, since_frame)) return true;
            done += take;
        }
        return false;
    }
    inline bool WasGvaRangeDirtySinceWorker(
        uint64_t gva, uint64_t sz, uint32_t since_frame,
        TranslateSpanWorkerFn translate_span_ts, uint32_t wid, void* user) const {
        if (!use_dirty_ring_ || !HasDirtyPageTracking() || sz == 0ull ||
            unit_dirty_frame_.size() != kUnitDirtyFrameEntries || translate_span_ts == nullptr) {
            return true;
        }
        uint64_t done = 0ull;
        while (done < sz) {
            uint64_t contig = 0ull;
            const uint64_t cur_gva = gva + done;
            const uint64_t cpu = translate_span_ts(cur_gva, &contig, wid, user);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                const uint64_t page_rem = 4096ull - (cur_gva & 0xFFFull);
                done += (sz - done < page_rem) ? (sz - done) : page_rem;
                continue;
            }
            const uint64_t take = (sz - done < contig) ? (sz - done) : contig;
            if (WasCpuRangeDirtySince(cpu, take, since_frame)) return true;
            done += take;
        }
        return false;
    }
    std::mutex hw_alias_mtx_;
    std::vector<HwAliasRange> hw_aliases_;
    std::vector<HwAliasRange> frame_hw_aliases_;
    uint64_t frame_hw_alias_min_ = UINT64_MAX;
    uint64_t frame_hw_alias_max_ = 0;
    std::vector<uint32_t> worker_promoted_pages_[kMaxWorkers];
    void SnapshotAndPromoteDirtyPages() {
        {
            std::lock_guard<std::mutex> lk(hw_alias_mtx_);
            frame_hw_aliases_ = hw_aliases_;
            frame_hw_alias_min_ = UINT64_MAX;
            frame_hw_alias_max_ = 0;
            for (const auto& al : frame_hw_aliases_) {
                if (al.dst < frame_hw_alias_min_) frame_hw_alias_min_ = al.dst;
                if (al.src < frame_hw_alias_min_) frame_hw_alias_min_ = al.src;
                if (al.dst + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.dst + al.size;
                if (al.src + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.src + al.size;
            }
        }
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            worker_promoted_pages_[w].clear();
        }
        if (use_dirty_ring_) {
            // Zero-CAS 4-table ring: read Frame F (cur) | Frame F-1 (prev), scrub Frame F-2 at Finish
            // (skip scrubbing on offscreen flushes so Frame F-1 Bank-B zero-resets stay visible to Present).
            const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_relaxed) & 3u;
            dp_cur_ = dirty_ring_[cur_didx];
            dp_prev_ = dirty_ring_[(cur_didx + 3u) & 3u];
            dp_scrub_ = scrub_retired_dirty_ ? dirty_ring_[(cur_didx + 2u) & 3u] : nullptr;
            return;
        }
        if (guest_dirty_pages_ == nullptr) return;
        dp_cur_ = guest_dirty_pages_;
        dp_prev_ = guest_dirty_pages_;
        dp_scrub_ = nullptr;
        constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
        RunParallelFor(
            kLines,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* self = static_cast<ParallelRecorder*>(u);
                uint8_t* dp = self->guest_dirty_pages_;
                auto& out = self->worker_promoted_pages_[wid & (kMaxWorkers - 1u)];
                for (uint32_t ln = begin; ln < end; ++ln) {
                    const uint64_t* w = reinterpret_cast<const uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                    if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0ull) continue;
                    const uint32_t base = ln << 6;
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const uint32_t slot = base + j;
                        auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&dp[slot]);
                        uint8_t cur = cell->load(std::memory_order_relaxed);
                        if (cur == 0u) continue;
                        if ((cur & 1u) != 0u) {
                            const uint8_t next = static_cast<uint8_t>((cur & ~1u) | 2u);
                            if (cell->compare_exchange_strong(cur, next, std::memory_order_acq_rel,
                                                              std::memory_order_relaxed)) {
                                out.push_back(slot);
                            }
                        } else if ((cur & 4u) != 0u) {
                            out.push_back(slot);
                        }
                    }
                }
            },
            this);
    }
    inline bool IsDirtySlotRaw(uint32_t slot) const {
        if (use_dirty_ring_) {
            return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                    __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) != 0u;
        }
        return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
    }
    inline bool IsDirtySlotCurOnly(uint32_t slot) const {
        if (use_dirty_ring_) {
            return __atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) != 0u;
        }
        return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
    }
    inline bool IsCpuDirtySlotRaw(uint32_t slot) const {
        if (use_dirty_ring_) {
            return ((__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                     __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) & 3u) != 0u;
        }
        return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
    }
    inline bool IsCpuDirtySlotCurOnly(uint32_t slot) const {
        if (use_dirty_ring_) {
            return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
        }
        return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
    }
    inline bool IsCpuDirtyPageCurFrame(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsCpuDirtySlotCurOnly(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotCurOnly(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotCurOnly(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsCpuDirtyPage(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsCpuDirtySlotRaw(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotRaw(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotRaw(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPageCurFrame(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsDirtySlotCurOnly(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotCurOnly(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotCurOnly(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPage(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsDirtySlotRaw(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotRaw(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotRaw(pslot)) return true;
                }
            }
        }
        return false;
    }
    void FinishDirtyPageSnapshot() {
        dirty_snapshot_active_ = false;
        if (use_dirty_ring_) {
            // In 4-table ring mode, dp_scrub_ (Frame F-2) is idle during Frame F+1 and scrubbed
            // via ScrubRetiredDirtyRingTable() right after Guest CPU wakes.
            return;
        }
        if (guest_dirty_pages_ == nullptr) return;
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            for (const uint32_t slot : worker_promoted_pages_[w]) {
                auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&guest_dirty_pages_[slot]);
                uint8_t exp = cell->load(std::memory_order_relaxed);
                if (exp == 2u || exp == 4u || exp == 6u) {
                    (void)cell->compare_exchange_strong(exp, 0u, std::memory_order_acq_rel, std::memory_order_relaxed);
                }
            }
            worker_promoted_pages_[w].clear();
        }
    }
    void ScrubRetiredDirtyRingTable() {
        if (!use_dirty_ring_ || dp_scrub_ == nullptr) return;
        if (unit_dirty_frame_.size() != kUnitDirtyFrameEntries) {
            unit_dirty_frame_.assign(kUnitDirtyFrameEntries, 0u);
        }
        // Scrub table from 2 frames ago (guaranteed idle): non-zero-only skip touches only ~2 KiB,
        // and records exact 64 KiB dirty-unit frame history before zeroing so off-screen textures
        // returning on-screen never fault swapped cold_swap.bin guest RAM to verify unchanged hashes.
        constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
        struct ScrubCtx {
            uint8_t* dp;
            uint32_t* udf;
            uint32_t frame;
        } sctx{dp_scrub_, unit_dirty_frame_.data(), static_cast<uint32_t>(gpu_submit_seq_ + 1ull)};
        RunParallelFor(
            kLines,
            [](uint32_t begin, uint32_t end, uint32_t /*wid*/, void* u) {
                auto* c = static_cast<ScrubCtx*>(u);
                uint8_t* dp = c->dp;
                uint32_t* udf = c->udf;
                const uint32_t sf = c->frame;
                for (uint32_t ln = begin; ln < end; ++ln) {
                    uint64_t* w = reinterpret_cast<uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                    if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0ull) {
                        const uint32_t base_u = ln << 4;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            const uint64_t wk = w[k];
                            if (wk != 0ull) {
                                if ((wk & 0x00000000FFFFFFFFull) != 0ull) udf[base_u + k * 2u] = sf;
                                if ((wk & 0xFFFFFFFF00000000ull) != 0ull) udf[base_u + k * 2u + 1u] = sf;
                                w[k] = 0ull;
                            }
                        }
                    }
                }
            },
            &sctx);
        dp_scrub_ = nullptr;
    }
    static constexpr uint32_t kMaxDirtyPitchJobs = 16;
    TextureCache::ActiveDirtyPitchJob dirty_pitch_jobs_[kMaxDirtyPitchJobs]{};
    uint32_t dirty_pitch_count_ = 0;
    std::atomic<uint32_t> dirty_pitch_min_y_[kMaxDirtyPitchJobs]{};
    std::atomic<uint32_t> dirty_pitch_max_y_[kMaxDirtyPitchJobs]{};
    std::vector<uint8_t> tex_needs_serial_;
    SnapshotDrawReads snapshot_draw_reads_;
    bool worker_needs_bindings_[kMaxWorkers]{};
    std::atomic<uint8_t> frame_has_quad_draws_{0u};
    std::atomic<uint8_t> frame_has_gfx_bda_span_table_{0u};
    std::vector<BdaSpanEntry> bda_raw_spans_;
    std::vector<BdaSpanEntry> bda_merged_spans_;
    std::vector<BdaSpanEntry> bda_gw_base_spans_;
    std::vector<BdaSpanEntry> bda_extra_spans_;
    std::vector<BdaSpanEntry> bda_extra_merged_;
    uint32_t bda_gw_base_pool_ep_ = 0u;
    uint64_t bda_gw_base_gen_ = 0ull;
    size_t bda_gw_base_count_ = 0u;
    bool bda_gw_base_dirty_ = true;
    struct BdaSeenCbSlot { const DrawCbufBlock* ptr; uint32_t epoch; uint32_t pad; };
    static constexpr uint32_t kBdaSeenCbSlots = 16384u;
    static constexpr uint32_t kBdaSpanDedupSlots = 8192u;
    std::unique_ptr<BdaSeenCbSlot[]> bda_seen_cb_tab_;
    std::unique_ptr<BdaSpanDedupSlot[]> bda_span_dedup_tab_;
    uint32_t bda_dedup_epoch_ = 1u;
    std::vector<const DrawCbufBlock*> bda_seen_cb_;
    BdaMergeScratch bda_merge_scratch_;
    std::vector<uint32_t> worker_bda_span_draws_[kMaxWorkers];
    std::vector<uint32_t> serial_bda_span_draws_;
    static constexpr uint8_t kPendingViewLane = 16u;
    PendingViews<2048> pending_views_[kMaxWorkers];
    std::vector<DrawBoundSlot> draw_bound_arena_;
    std::vector<uint32_t> draw_bound_off_;
    std::vector<uint16_t> draw_bound_cnt_;
    struct CsArrayElem {
        const void* tex = nullptr;
        uint64_t sampler = 0;
        int16_t rt_slot = -1;
        int16_t vol_slot = -1;
    };
    struct CsArraySpan {
        uint32_t ci = 0;
        uint16_t bi = 0;
        uint16_t extra_count = 0; // elements 1..count-1
        uint32_t offset = 0;
    };
    std::vector<CsArrayElem> cs_array_elems_;
    std::vector<CsArraySpan> cs_array_spans_;
    inline const CsArrayElem* FindCsArrayElems(uint32_t ci, uint32_t bi, uint32_t* out_extra = nullptr) const {
        if (__builtin_expect(cs_array_spans_.empty(), 1)) return nullptr;
        for (const auto& s : cs_array_spans_) {
            if (s.ci == ci && s.bi == bi) {
                if (out_extra) *out_extra = s.extra_count;
                return cs_array_elems_.data() + s.offset;
            }
        }
        return nullptr;
    }
    inline const DrawBoundSlot* DrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr) const {
        if (di >= draw_bound_off_.size()) {
            if (out_cnt) *out_cnt = 0u;
            return nullptr;
        }
        const uint32_t cnt = draw_bound_cnt_[di];
        if (out_cnt) *out_cnt = cnt;
        return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
    }
    inline DrawBoundSlot* MutableDrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr) {
        if (di >= draw_bound_off_.size()) {
            if (out_cnt) *out_cnt = 0u;
            return nullptr;
        }
        const uint32_t cnt = draw_bound_cnt_[di];
        if (out_cnt) *out_cnt = cnt;
        return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
    }
    struct SharedDefCbSlot {
        std::atomic<uint32_t> state{0}; // (epoch << 2) | {0=empty, 1=copying, 2=ready}
        uint32_t sz = 0;
        uint64_t gva = 0;
        uint64_t host_va = 0;
    };
    static constexpr uint32_t kSharedDefCbSlots = 16384u;
    SharedDefCbSlot shared_def_cb_[kSharedDefCbSlots]{};
    uint32_t shared_def_cb_epoch_ = 0;
    struct ConstantPlan* job_constant_plan_ = nullptr;
    hot::HotConfig frame_hot_cfg_{hot::kDefaultHotConfig};
    struct StagedSsboDelta {
        size_t host_off = 0;
        uint32_t size = 0;
        uint32_t data_off = 0;
    };
    struct WorkerSsboScratch {
        StagedSsboDelta* entries = nullptr;
        uint32_t entry_count = 0;
        uint32_t entry_cap = 0;
        uint8_t* bytes = nullptr;
        size_t byte_count = 0;
        size_t byte_cap = 0;
        uint32_t low_usage_frames = 0;
    };
    WorkerSsboScratch worker_ssbo_scratch_[kMaxWorkers]{};
    void StageSsboDelta(uint32_t wid, size_t host_off, const uint8_t* src, uint32_t sz) {
        if (wid >= kMaxWorkers || src == nullptr || sz == 0u) return;
        auto& sc = worker_ssbo_scratch_[wid];
        const size_t need_bytes = sc.byte_count + sz;
        if (need_bytes > sc.byte_cap) {
            size_t new_cap = (sc.byte_cap > 0u) ? (sc.byte_cap * 2u) : (2u * 1024u * 1024u);
            while (new_cap < need_bytes) new_cap *= 2u;
            auto* nb = static_cast<uint8_t*>(std::realloc(sc.bytes, new_cap));
            if (nb == nullptr) {
                uint8_t* pool_base = ssbo_pool_.MappedBase();
                if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                    std::memcpy(pool_base + host_off, src, sz);
                    ssbo_pool_.FlushCpuRange(host_off, sz);
                }
                return;
            }
            sc.bytes = nb;
            sc.byte_cap = new_cap;
        }
        if (sc.entry_count >= sc.entry_cap) {
            const uint32_t new_ecap = (sc.entry_cap > 0u) ? (sc.entry_cap * 2u) : 8192u;
            auto* ne = static_cast<StagedSsboDelta*>(std::realloc(sc.entries, static_cast<size_t>(new_ecap) * sizeof(StagedSsboDelta)));
            if (ne == nullptr) {
                uint8_t* pool_base = ssbo_pool_.MappedBase();
                if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                    std::memcpy(pool_base + host_off, src, sz);
                    ssbo_pool_.FlushCpuRange(host_off, sz);
                }
                return;
            }
            sc.entries = ne;
            sc.entry_cap = new_ecap;
        }
        const uint32_t doff = static_cast<uint32_t>(sc.byte_count);
        std::memcpy(sc.bytes + doff, src, sz);
        sc.byte_count = need_bytes;
        sc.entries[sc.entry_count++] = {host_off, sz, doff};
    }
    void ClearStagedSsboDeltas() {
        deferred_gw_growths_.clear();
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            auto& sc = worker_ssbo_scratch_[w];
            if (sc.byte_cap > 4u * 1024u * 1024u) {
                if (sc.byte_count <= 2u * 1024u * 1024u) {
                    if (++sc.low_usage_frames >= 120u) {
                        std::free(sc.bytes);
                        sc.bytes = nullptr;
                        sc.byte_cap = 0;
                        sc.low_usage_frames = 0;
                    }
                } else {
                    sc.low_usage_frames = 0;
                }
            }
            sc.entry_count = 0;
            sc.byte_count = 0;
        }
    }
    void FreeStagedSsboDeltas() {
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            std::free(worker_ssbo_scratch_[w].entries);
            std::free(worker_ssbo_scratch_[w].bytes);
            worker_ssbo_scratch_[w] = {};
        }
    }
    bool job_parallel_def_cb_ = false;
    bool constant_snapshot_active_ = false;
    bool bg_ssbo_refresh_active_ = false;
    bool bg_chain_constants_ = false;
    WorkerCompletion bg_ssbo_workers_done_;
    struct RbChunk {
        uint32_t entry_idx = 0;
        uint32_t rb_pos = 0;
        uint32_t word_off = 0;
        uint32_t word_cnt = 0;
        uint32_t hash_job_idx = UINT32_MAX;
        uint32_t edited_pages = 0; // relative CPU dirty pages, or guest 4 KiB fragments for split writers
        size_t host_off = 0;
    };
    static_assert(sizeof(RbChunk) <= 32);
    std::vector<RbChunk> rb_chunks_;
    static constexpr uint32_t kMaxIndirectDraws = 32768u; // Stage1FrontEnd draw limit
    uint32_t indirect_draw_buf_[kMaxIndirectDraws]{};
    std::atomic<uint32_t> indirect_draw_count_{0};
    std::atomic<uint32_t> job_def_cb_cnt_{0};
    const uint8_t* job_fastmem_ = nullptr;
    TranslateSpanWorkerFn job_translate_span_ts_ = nullptr;
    void* job_translate_user_ = nullptr;
    uint32_t job_cur_frame_ = 0;
    const std::vector<GpuCopyPacket>* job_gpu_copies_ = nullptr;
    bool job_allow_ephemeral_ro_ssbo_ = false;
    std::vector<DrawResources>* cur_draw_res_mut_ = nullptr;
    std::atomic<uint32_t> next_vtx_cp_{0};
    std::atomic<uint32_t> next_def_cb_{0};
    std::atomic<uint32_t> next_ssbo_ref_{0};
    std::atomic<uint32_t> next_tex_draw_{0};
    std::atomic<uint64_t> job_ssbo_copy_bytes_{0};
    std::atomic<uint64_t> job_ssbo_skip_bytes_{0};
    bool job_prof_tex_ = false;
    uint64_t job_prof_w0_ns_[6]{}; // t0, after_vtx, after_dcb, after_ro, after_lrg, after_dp
    uint64_t job_prof_par_w0_ns_[5]{}; // copy, gw, bset, ssbo, tex
    std::atomic<uint32_t> job_prof_ser_reasons_[8]{};
    std::atomic<uint32_t> job_kind_{0};
    ParallelForFn pfor_fn_ = nullptr;
    void* pfor_user_ = nullptr;
    uint32_t pfor_count_ = 0;

    const std::vector<PassBatch>* cur_passes_ = nullptr;
    const std::vector<DrawPacket>* cur_draws_ = nullptr;
    const std::vector<DrawResources>* cur_draw_res_ = nullptr;
    struct PassDrawChunk {
        uint16_t pass_idx = 0;
        uint32_t first_draw = 0;
        uint32_t draw_count = 0;
        uint8_t depth_ro = 0;
    };
    PassDrawChunk pass_chunks_[kMaxSecChunksPerFrame]{};
    uint32_t pass_chunk_count_ = 0;
    uint16_t pass_chunk_first_[kMaxPassesPerFrame]{};
    uint16_t pass_chunk_len_[kMaxPassesPerFrame]{};
    struct PassInhInfo {
        VkFormat color_fmts[8]{};
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkFormat stencil_fmt = VK_FORMAT_UNDEFINED;
        uint8_t att_cnt = 0;
        uint8_t int_rt_mask = 0;
    };
    PassInhInfo pass_inh_info_[kMaxPassesPerFrame]{};
    uint8_t pass_inline_primary_[kMaxPassesPerFrame]{};
    bool defer_post_submit_maint_ = false;
    bool post_maint_pending_ = false;
    uint64_t post_maint_rt_frame_ = 0;
    uint32_t post_maint_frame32_ = 0;
    struct CsCisCacheSlot {
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        uint32_t epoch = 0u;
        uint8_t is_general = 0u;
        uint8_t bytes[128]{};
    };
    CsCisCacheSlot cs_cis_cache_[512]{};
    std::atomic<uint8_t> pass_chunk_ready_[kMaxSecChunksPerFrame]{};
    std::vector<uint64_t> mesh_args_off_; // byte offset inside mesh_arena_ for task+mesh DrawIndirect (UINT64_MAX if none)
    struct DrawXfbResolved {
        uint64_t host_off[4]{};
        uint32_t size[4]{};
        uint8_t mask = 0;
    };
    std::vector<DrawXfbResolved> draw_xfb_res_; // empty unless frame has XFB draws
    VkCommandBuffer pass_sec_cbs_[kMaxSecChunksPerFrame]{};
    std::vector<std::pair<uint64_t, uint64_t>> native_order_ranges_;
    std::atomic<uint32_t> next_pass_{0};
    std::atomic<uint32_t> active_workers_{0};
    std::atomic<uint32_t> worker_pool_busy_{0};
    std::vector<uint32_t> vol_cube_slots_;
    std::atomic<uint64_t> job_epoch_{0};
    WorkerCompletion completed_workers_;
    std::atomic<uint32_t> workers_sleeping_{0};
    std::atomic<bool> stop_workers_{false};
    pthread_mutex_t worker_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    ui::PerfOverlay* perf_overlay_ = nullptr;
#ifndef MARIACHII_HOST_BUILD
    struct PausedSurface {
        int slot = -1;
        VkImage image = VK_NULL_HANDLE;
        uint64_t va = 0, rendered = 0;
        uint32_t w = 0, h = 0;
        bool flip = false;
        uint64_t present_seq = 0;
    } keyboard_surface_;
#endif
    DebugControlState* dbg_state_ = nullptr;
    std::vector<PassImageEntry> all_pass_images_;
    CaptureReads* capture_reads_ = nullptr;
    std::vector<struct MframeProbe>* frame_probes_ = nullptr;
    bool force_pass_dump_ = false;
    bool force_readback_ = false;
    pthread_cond_t worker_cv_ = PTHREAD_COND_INITIALIZER;
    void WakeWorkers();

    bool CreateBindlessHeapLayouts();
    bool EnsureBindlessTicHeapInit(VkCommandBuffer (*ensure_cb)(void*), void* cb_user);
    void DestroyBindlessHeap();
    void ResetBindlessHeapState();
    void FlushBindlessDescSlot(uint32_t slot);
    bool ResolveBindlessCbufTableSpan(uint64_t tbl_gva, uint64_t tbl_sz_hint,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span,
                                      uint64_t (*translate_va)(uint64_t, void*),
                                      TranslateSpanWorkerFn translate_span_ts,
                                      uint32_t wid, void* user,
                                      uint64_t* out_base, uint32_t* out_size,
                                      uint32_t* out_tbl_size = nullptr);
    void SyncBindlessTicTscHeap(uint64_t tic_pool_va, uint64_t tsc_pool_va,
                                const uint8_t* fastmem_base, TranslateSpanFn translate_span,
                                uint64_t (*translate_va)(uint64_t, void*), void* user,
                                VkCommandBuffer (*ensure_cb)(void*), void (*flush_cb)(void*),
                                void* cb_user, uint64_t cur_rt_frame,
                                const BindlessDemand* demand = nullptr,
                                bool is_maxwell_gob = false);
    bool CollectReadOnlyTics(uint64_t addr, uint64_t bytes);

    VkDescriptorSetLayout empty_set_dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_heap_dsl_ = VK_NULL_HANDLE;
    DeviceBumpBuffer bindless_desc_buf_{};
    VkDeviceSize bindless_desc_size_ = 0;
    VkDeviceSize bindless_desc_stride_ = 0;
    VkDeviceSize bindless_b_off_[6]{};
    bool bindless_heap_ready_ = false;
    bool bindless_slot_init_[kFramesInFlight]{false, false};
    bool bindless_slot_dirty_[kFramesInFlight]{false, false};
    bool bindless_slot_full_dirty_[kFramesInFlight]{false, false};
    VkImage dummy_1d_img_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_1d_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_1d_view_ = VK_NULL_HANDLE;
    VkImageView dummy_1d_array_view_ = VK_NULL_HANDLE;
    VkImage bindless_dummy_cube_img_ = VK_NULL_HANDLE;
    VkDeviceMemory bindless_dummy_cube_mem_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_cube_view_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_cube_array_view_ = VK_NULL_HANDLE;
    VkImage bindless_dummy_3d_img_ = VK_NULL_HANDLE;
    VkDeviceMemory bindless_dummy_3d_mem_ = VK_NULL_HANDLE;
    VkImageView bindless_dummy_3d_view_ = VK_NULL_HANDLE;
    uint8_t bindless_dummy_desc_[6][64]{};
    uint64_t bindless_last_tic_pool_ = 0;
    uint64_t bindless_last_tsc_pool_ = 0;
    bool seen_maxwell_bindless_ = false;
    bool bindless_last_maxwell_gob_ = false;
    uint32_t bindless_tex_gen_ = 0;
    uint32_t bindless_tex_evict_epoch_ = 0;
    uint64_t bindless_tex_inval_seq_ = 0;
    uint64_t bindless_rt_epoch_ = 0;
    uint32_t bindless_touch_cursor_ = 0;
    uint32_t bindless_retry_cursor_ = 0;
    BindlessDemand bindless_demand_;
    bool bindless_was_sparse_ = false;
    bool replay_has_texture_history_ = false;
    bool bindless_tic_full_seeded_ = false;
    bool bindless_tsc_seeded_ = false;
    uint64_t bindless_tic_map_epoch_ = 0;
    uint64_t bindless_tsc_map_epoch_ = 0;
    std::vector<uint32_t> bindless_tic_shadow_;
    std::vector<uint8_t> bindless_tic_active_mask_;
    std::vector<VkImageView> bindless_tic_bound_view_;
    std::vector<uint32_t> bindless_active_tics_;
    std::vector<uint32_t> bindless_tsc_shadow_;
    struct BindlessDirtyMask {
        static constexpr uint32_t kImgBindings = 5u; // bindings 0..3 -> 0..3, binding 5 (CubeArray) -> 4
        static constexpr uint32_t kImgWords = kBindlessTicSlots / 64u;
        static constexpr uint32_t kSmpWords = kBindlessTscSlots / 64u;
        uint64_t img[kImgBindings][kImgWords]{};
        uint64_t smp[kSmpWords]{};
        uint32_t count = 0u;
        bool any_img[kImgBindings]{false, false, false, false, false};
        bool any_smp = false;
        void Clear() {
            if (count == 0u) return;
            for (uint32_t b = 0u; b < kImgBindings; ++b) {
                if (any_img[b]) {
                    std::memset(img[b], 0, sizeof(img[b]));
                    any_img[b] = false;
                }
            }
            if (any_smp) {
                std::memset(smp, 0, sizeof(smp));
                any_smp = false;
            }
            count = 0u;
        }
        bool Set(uint8_t b, uint32_t idx) {
            if (b != 4u) {
                const uint8_t ib = (b < 4u) ? b : (b == 5u ? 4u : 0xFFu);
                if (ib >= kImgBindings || idx >= kBindlessTicSlots) return false;
                const uint32_t w = idx >> 6;
                const uint64_t bit = 1ull << (idx & 63u);
                if ((img[ib][w] & bit) != 0ull) return false;
                img[ib][w] |= bit;
                any_img[ib] = true;
                ++count;
                return true;
            }
            if (idx >= kBindlessTscSlots) return false;
            const uint32_t w = idx >> 6;
            const uint64_t bit = 1ull << (idx & 63u);
            if ((smp[w] & bit) != 0ull) return false;
            smp[w] |= bit;
            any_smp = true;
            ++count;
            return true;
        }
        bool Empty() const { return count == 0u; }
    };
    std::unique_ptr<BindlessDirtyMask> bindless_pending_sync_[kFramesInFlight];
    std::unique_ptr<BindlessDirtyMask> bindless_flush_mask_[kFramesInFlight];
    struct BindlessTableSpanEntry {
        uint64_t tbl_gva = 0;
        uint64_t heap_base = 0;
        uint32_t heap_size = 0;
        uint32_t tbl_size = 0;
        uint32_t frame = 0;
    };
    static constexpr uint32_t kMaxBindlessTableCache = 32u;
    BindlessTableSpanEntry bindless_table_cache_[kMaxBindlessTableCache]{};
    uint32_t bindless_table_cache_cnt_ = 0u;
    mutable std::mutex bindless_table_mtx_;
    std::vector<uint64_t> draw_bindless_table_bases_;
    std::vector<uint64_t> comp_bindless_table_bases_;

    bool open_source_driver_ = false;
    bool initialized_ = false;
};

} // namespace mariachii::gpu
