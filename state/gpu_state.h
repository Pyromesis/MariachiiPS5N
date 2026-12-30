// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/image_history.h"
#include "gpu/mframe.h"
#include "state/archive.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mariachii::gpu {
class ParallelRecorder;
class Stage1FrontEnd;
} // namespace mariachii::gpu

namespace mariachii::state {

inline constexpr uint32_t kTagGpu = 0x31555047u; // "GPU1" LE
inline constexpr uint32_t kGpuSectionVersion = 4u;

inline constexpr size_t kMaxGpuNvMaps = 1024u;
inline constexpr size_t kMaxGpuNvMapHandles = 8192u;
inline constexpr size_t kMaxGpuMemRegs = 8192u;
inline constexpr size_t kMaxGpuVaMaps = 32768u;
inline constexpr size_t kMaxGpuOnlyRegions = 256u;
inline constexpr size_t kMaxGpuAsStates = 256u;
inline constexpr uint32_t kMaxGpuSyncpoints = 288u;
inline constexpr uint32_t kMaxGpuSyncptCount = 24u;
inline constexpr size_t kMaxGpuFdMaps = 1024u;
inline constexpr size_t kMaxHost1xChannels = 32u;
inline constexpr uint8_t kNvDecFd = 7u, kVicFd = 8u;
inline constexpr size_t kMaxVi2Displays = 16u;
inline constexpr size_t kMaxVi2Layers = 32u;
inline constexpr size_t kMaxBqSlots = 64u;
inline constexpr size_t kMaxMrs8Targets = 64u;
inline constexpr uint64_t kMaxMrs8UnionBytes = 32ull << 20;
inline constexpr uint64_t kMaxMrs8GroupStagingBytes = 128ull << 20;
inline constexpr size_t kMaxImageHistoryRecords = 65536u;
inline constexpr uint64_t kMaxImageHistoryTotalBytes = 2048ull << 20;
inline constexpr size_t kMaxGpuSsboCount = gpu::GpuSsboSnapshotHeader::kMaxRecords;
inline constexpr uint64_t kMaxGpuSsboSingleBytes = 128ull << 20;
inline constexpr uint64_t kMaxGpuSsboTotalBytes = 512ull << 20;

struct NvMapEntryRecord {
    uint32_t handle = 0;
    uint32_t size = 0;
    uint64_t guest_va = 0;
    uint64_t gpu_iova = 0;
};

struct NvMapHandleRecord {
    uint32_t handle = 0;
    uint32_t orig_size = 0;
    uint32_t size = 0;
    uint32_t align = 0x1000u;
    uint32_t heap_mask = 0;
    uint32_t alloc_flags = 0;
    uint8_t kind = 0;
    bool allocated = false;
    uint64_t cpu_addr = 0;
};

struct GpuMemRegRecord {
    uint32_t handle = 0;
    uint64_t cpu_va = 0;
    uint64_t size = 0;
};

struct GpuVaMapRecord {
    uint64_t gpu_va = 0;
    uint64_t cpu_va = 0;
    uint64_t size = 0;
    uint32_t handle = 0;
    uint64_t mem_offset = 0;
    uint32_t alloc_flags = 0;
    uint32_t map_flags = 0;
    uint32_t heap_mask = 0;
    uint8_t nvmap_kind = 0;
    uint8_t is_implicit = 0;
};

struct GpuOnlyRegionRecord {
    uint64_t gpu_va = 0;
    uint64_t end_va = 0;
};

struct NvAsStateRecord {
    uint32_t fd = 0;
    uint64_t va_start = 0x04000000ull;
    uint64_t va_split = 0x100000000ull;
    uint64_t va_end = 0x10000000000ull;
    uint32_t big_page_size = 0x20000u;
    bool has_big_pages = true;
};

struct GpuChannelSnapshot {
    uint32_t next_nvmap_handle = 1u;
    uint64_t next_gpu_iova = 0x100000000ull;
    uint64_t as_va_start = 0x04000000ull;
    uint64_t as_va_split = 0x100000000ull;
    uint64_t as_va_end = 0x10000000000ull;
    uint32_t as_big_page_size = 0x20000u;
    bool as_has_big_pages = true;
    uint32_t nv_ch_syncpt_rr = 0u;
    uint64_t syncpt_rw_va = 0ull;
    uint64_t syncpt_ro_va = 0ull;
    uint32_t syncpt_count = 0u;
    uint32_t syncpt_req_ev = 0u;
    uint32_t syncpt_notify_ev = 0u;
    std::vector<NvMapEntryRecord> nvmaps;
    std::vector<NvMapHandleRecord> nv_nvmap_handles;
    std::vector<GpuMemRegRecord> gpu_regs;
    std::vector<GpuVaMapRecord> gpu_maps;
    std::vector<GpuOnlyRegionRecord> gpu_only_regions;
    std::vector<NvAsStateRecord> as_state;
    uint32_t syncpoints[kMaxGpuSyncpoints]{};
    uint32_t submitted_gpu_syncpt[kMaxGpuSyncptCount]{};
    std::vector<std::pair<uint32_t, uint8_t>> nv_fd_kind;
    std::vector<std::pair<uint32_t, uint32_t>> nv_ch_syncpt;
    std::vector<std::pair<uint32_t, uint32_t>> host1x_channels;
    uint32_t host1x_next_sp = 30u;
    uint32_t host1x_submitted[kMaxGpuSyncpoints]{};
    std::array<uint32_t, 1024> host1x_syncpoints{};
    uint32_t nx2_gpu_events[32]{};
    uint32_t nx2_syncpt_events[32]{};
};

struct Vi2DisplayRecord {
    uint64_t name = 0;
    uint32_t notif_idx = 0;
};

struct Vi2LayerRecord {
    uint64_t token = 0;
    uint32_t destroy_notif = 0;
    uint32_t avail_notif = 0;
    uint64_t held_slots = 0;
};

struct BqSlotRecord {
    bool prealloc = false;
    bool dequeued = false;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t nvmap_handle = 0;
    uint32_t offset = 0;
    uint8_t raw[0x16C]{};
};

struct WsiLayerSnapshot {
    uint64_t present_count = 0;
    uint32_t vi2_rel_seq = 0;
    uint32_t vi2_rel_issued = 0;
    std::vector<Vi2DisplayRecord> vi2_displays;
    std::vector<Vi2LayerRecord> vi2_layers;
    uint32_t vi2_notif_bits[32]{};
    uint32_t nx2_vi2_events[16]{};
    uint32_t nx2_vi2_notif_ev = 0;
    uint32_t vi_vsync_ev = 0;
    uint32_t vi_binder_ev = 0;
    BqSlotRecord bq_slots[kMaxBqSlots]{};
    uint32_t bq_w = 1280;
    uint32_t bq_h = 720;
    uint32_t bq_next_slot = 0;
    uint32_t bq_buffer_count = 0;
    uint64_t present_rt_va = 0;
    uint32_t present_crop_w = 1920;
    uint32_t present_crop_h = 1080;
    bool present_flip_v = false;
};

struct Mrs8TargetMeta {
    uint32_t slot = 0;
    uint32_t rank = 0; // 0 = ordinary ownership; > 0 = composite member rank 1..N
    uint64_t union_cpu_va = 0;
    uint64_t union_bytes = 0;
    uint64_t aligned_staging_bytes = 0;
};

struct GpuResyncTriggers {
    bool bump_gpu_tlb_epoch = true;
    bool invalidate_texture_cache = true;
    bool invalidate_shader_bindings = true;
    bool restore_image_history = false;
};

struct GpuSsboRecord {
    gpu::GpuSsboSnapshotHeader header{};
    std::vector<uint8_t> data;
};

struct GpuCheckpointSnapshot;

struct GpuStreamHooks {
    void* user = nullptr;
    bool (*prepare_restore)(void* user, const GpuCheckpointSnapshot& snap, std::string* err) = nullptr;
    bool (*capture_images)(void* user, gpu::ImageHistorySink sink, void* sink_user,
                           uint64_t max_total_bytes, uint64_t priority_rt_va) = nullptr;
    bool (*capture_ssbos)(void* user, gpu::GpuSsboSink sink, void* sink_user,
                          uint64_t max_total_bytes) = nullptr;
    bool (*restore_images)(void* user, gpu::ImageHistoryHeaderSource next_hdr,
                           gpu::ImageHistoryBytesReader read_bytes, void* src_user,
                           uint32_t* out_stripes, uint64_t* out_bytes) = nullptr;
    bool (*restore_ssbos)(void* user, gpu::GpuSsboHeaderSource next_hdr,
                          gpu::GpuSsboBytesReader read_bytes, void* src_user,
                          uint32_t* out_count, uint64_t* out_bytes) = nullptr;
};

struct GpuCheckpointSnapshot {
    bool has_stage1 = false;
    bool has_recorder = false;
    gpu::MframeStage1Snapshot stage1{};
    GpuChannelSnapshot channel{};
    WsiLayerSnapshot wsi{};
    std::vector<gpu::ImageHistoryRecord> image_history;
    std::vector<GpuSsboRecord> gpu_ssbos;
    std::vector<Mrs8TargetMeta> mrs8_targets;
    std::vector<std::pair<uint64_t, uint64_t>> mrs8_target_ranges;
    GpuResyncTriggers resync_triggers{};
};

bool ValidateMrs8CompositeTargets(const std::vector<Mrs8TargetMeta>& targets,
                                  const std::vector<std::pair<uint64_t, uint64_t>>& target_ranges,
                                  std::string* err = nullptr);
GpuResyncTriggers ComputeGpuResyncTriggers(const GpuCheckpointSnapshot& snap);
bool ValidateGpuCheckpointSnapshot(const GpuCheckpointSnapshot& snap, std::string* err = nullptr);

// Narrow decoupled hook: callers with full GPU/IpcHle linkage bind Stage1FrontEnd::CaptureStateSnapshot,
// ParallelRecorder::CaptureImageHistory/RestoreImageHistory, and IpcHle GPU/WSI tables here.
class GpuBackend {
public:
    virtual ~GpuBackend() = default;
    virtual bool Capture(GpuCheckpointSnapshot& out, gpu::ParallelRecorder* recorder,
                         gpu::Stage1FrontEnd* stage1, std::string* err = nullptr) = 0;
    virtual bool Restore(const GpuCheckpointSnapshot& snap, gpu::ParallelRecorder* recorder,
                         gpu::Stage1FrontEnd* stage1, GpuResyncTriggers* out_triggers,
                         std::string* err = nullptr) = 0;
    virtual bool TransferStream(Archive& ar, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, GpuResyncTriggers* out_triggers,
                                std::string* err = nullptr);
};

class GpuState {
public:
    static bool Transfer(Archive& ar, GpuCheckpointSnapshot& snap, std::string* err = nullptr,
                         const GpuStreamHooks* hooks = nullptr);
};

} // namespace mariachii::state
