// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/draw_packet.h"
#include "gpu/frame_limits.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

class DepthReservation;

class ParallelRecorder;
struct GpuMapMeta;
struct MframeProbe;
struct ConstantPlan;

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

namespace recorder {

inline constexpr uint32_t kMaxWorkers = 4;
inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr uint32_t kMaxPassesPerFrame = frame_limits::kMaxPassesPerFrame;
inline constexpr uint32_t kMaxSecChunksPerFrame = 4352;
inline constexpr uint32_t kMaxSecCbsPerWorker = kMaxSecChunksPerFrame;
inline constexpr uint32_t kSecCbAllocBatch = 16;
inline constexpr uint32_t kRtWidth = frame_limits::kRtWidth;
inline constexpr uint32_t kRtHeight = frame_limits::kRtHeight;
inline constexpr uint32_t kDefaultRtDimW = 2560;
inline constexpr uint32_t kDefaultRtDimH = 1440;
inline constexpr uint32_t kMaxRtDimW = frame_limits::kMaxRtDimW;
inline constexpr uint32_t kMaxRtDimH = frame_limits::kMaxRtDimH;
inline constexpr uint32_t kBindlessTicSlots = 65536u;
inline constexpr uint32_t kBindlessTscSlots = 4096u;
inline constexpr size_t kRecGwBloomWords = 1024;

using TranslateSpanFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, void* user);
using TranslateSpanWorkerFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id, void* user);
using VbAssignRangeFn = void (*)(uint32_t begin, uint32_t end, void* user, VbPointChecks* points);
using SafeReadGuestCpuFn = bool (*)(uint64_t cpu_va, void* dst, size_t bytes, void* user);
using QueryMapMetaFn = bool (*)(uint64_t gpu_va, GpuMapMeta* out_meta, void* user);
using ParallelForFn = void (*)(uint32_t begin, uint32_t end, uint32_t wid, void* user);
using PresentPaceFn = void (*)(uint64_t target_tick, void* user);
using PresentDoneFn = void (*)(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user);

} // namespace recorder

} // namespace mariachii::gpu
