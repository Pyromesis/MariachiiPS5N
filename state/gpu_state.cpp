// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "state/gpu_state.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <new>

namespace mariachii::state {
namespace {

bool SetErr(std::string* err, const char* msg) {
    if (err) *err = msg;
    return false;
}

// A CPU baseline is part of its declared owner. The stream must not
// terminate or advance to a new owner until that baseline has arrived.
struct SsboHistory {
    using H = gpu::GpuSsboSnapshotHeader;
    H pending{}, owner{};
    uint64_t previous_end = 0, total_bytes = 0;
    size_t shadow_bytes = 0;
    uint32_t count = 0;
    bool failed = false;

    bool Header(const H& h, std::string* err) {
        if (failed) return false;
        failed = true;
        if (pending.size) return SetErr(err, "Missing GPU storage data");
        if (count >= kMaxGpuSsboCount) return SetErr(err, "GPU SSBO snapshot count exceeds 4096");
        if (!h.size || h.size > kMaxGpuSsboSingleBytes || h.size > kMaxGpuSsboTotalBytes - total_bytes)
            return SetErr(err, "Invalid GPU storage size or budget");
        if (owner.size) {
            if (!gpu::ValidateGpuSsboShadowHeader(owner, h, shadow_bytes))
                return SetErr(err, "Invalid storage buffer CPU history");
        } else if (h.guest_va < 0x100000ull || h.guest_va < previous_end || h.guest_va > UINT64_MAX - h.size ||
                   (h.flags & ~(H::Probed | H::CpuNoAccess | H::HasCpuShadow))) {
            return SetErr(err, "Invalid or overlapping GPU storage range");
        }
        pending = h;
        failed = false;
        return true;
    }

    bool Payload(const uint8_t* data, size_t bytes, std::string* err) {
        if (failed) return false;
        failed = true;
        if (!data || !bytes || pending.size != bytes) return SetErr(err, "GPU SSBO byte count mismatch");
        if (owner.size) {
            if (!gpu::ValidateGpuSsboShadowWords(data, bytes, owner.size))
                return SetErr(err, "Invalid storage buffer CPU history");
            shadow_bytes += bytes;
            owner = {};
        } else {
            previous_end = pending.guest_va + bytes;
            if (pending.flags & H::HasCpuShadow) owner = pending;
        }
        pending = {};
        ++count;
        total_bytes += bytes;
        failed = false;
        return true;
    }

    bool Complete(std::string* err) const {
        if (failed) return false;
        if (pending.size) return SetErr(err, "Missing GPU storage data");
        return !owner.size || SetErr(err, "Missing storage buffer CPU history");
    }
};

void ResetGpuCheckpointSnapshot(GpuCheckpointSnapshot& snap) {
    snap.~GpuCheckpointSnapshot();
    ::new (static_cast<void*>(&snap)) GpuCheckpointSnapshot();
}

bool TransferStage1(Archive& ar, gpu::MframeStage1Snapshot& s) {
    return ar(s.version, s.cur_channel, s.seen_maxwell_class, s.seen_ampere_class, s.mme_positions,
              s.compute_mme_positions) &&
           ar.Vector(s.mme_code_ram, s.kMaxMmeWords) &&
           ar.Vector(s.compute_mme_code_ram, s.kMaxMmeWords) &&
           ar.Vector(s.channels, s.kMaxChannels) &&
           ar.Vector(s.sem_entries, s.kMaxSemEntries) &&
           ar.Vector(s.qmd_entries, s.kMaxQmdEntries) &&
           ar.Vector(s.msaa_surfaces, s.kMaxMsaaSlots) &&
           ar.Vector(s.recent_rts, s.kMaxRecentRtSlots);
}

bool TransferChannel(Archive& ar, GpuChannelSnapshot& c) {
    if (!ar(c.next_nvmap_handle, c.next_gpu_iova, c.as_va_start, c.as_va_split, c.as_va_end,
            c.as_big_page_size, c.as_has_big_pages, c.nv_ch_syncpt_rr, c.syncpt_rw_va,
            c.syncpt_ro_va, c.syncpt_count, c.syncpt_req_ev, c.syncpt_notify_ev,
            c.syncpoints, c.submitted_gpu_syncpt, c.nx2_gpu_events, c.nx2_syncpt_events))
        return false;

    uint32_t nv_cnt = 0;
    if (!ar.Count(c.nvmaps, kMaxGpuNvMaps, nv_cnt)) return false;
    if (ar.Reading()) c.nvmaps.resize(nv_cnt);
    for (auto& e : c.nvmaps)
        if (!ar(e.handle, e.size, e.guest_va, e.gpu_iova)) return false;

    uint32_t nh_cnt = 0;
    if (!ar.Count(c.nv_nvmap_handles, kMaxGpuNvMapHandles, nh_cnt)) return false;
    if (ar.Reading()) c.nv_nvmap_handles.resize(nh_cnt);
    for (auto& h : c.nv_nvmap_handles) {
        if (!ar(h.handle, h.orig_size, h.size, h.align, h.heap_mask, h.alloc_flags, h.kind,
                h.allocated, h.cpu_addr))
            return false;
    }

    uint32_t reg_cnt = 0;
    if (!ar.Count(c.gpu_regs, kMaxGpuMemRegs, reg_cnt)) return false;
    if (ar.Reading()) c.gpu_regs.resize(reg_cnt);
    for (auto& r : c.gpu_regs)
        if (!ar(r.handle, r.cpu_va, r.size)) return false;

    uint32_t map_cnt = 0;
    if (!ar.Count(c.gpu_maps, kMaxGpuVaMaps, map_cnt)) return false;
    if (ar.Reading()) c.gpu_maps.resize(map_cnt);
    for (auto& m : c.gpu_maps) {
        if (!ar(m.gpu_va, m.cpu_va, m.size, m.handle, m.mem_offset, m.alloc_flags, m.map_flags,
                m.heap_mask, m.nvmap_kind, m.is_implicit))
            return false;
    }

    uint32_t regn_cnt = 0;
    if (!ar.Count(c.gpu_only_regions, kMaxGpuOnlyRegions, regn_cnt)) return false;
    if (ar.Reading()) c.gpu_only_regions.resize(regn_cnt);
    for (auto& r : c.gpu_only_regions)
        if (!ar(r.gpu_va, r.end_va)) return false;

    uint32_t as_cnt = 0;
    if (!ar.Count(c.as_state, kMaxGpuAsStates, as_cnt)) return false;
    if (ar.Reading()) c.as_state.resize(as_cnt);
    for (auto& s : c.as_state)
        if (!ar(s.fd, s.va_start, s.va_split, s.va_end, s.big_page_size, s.has_big_pages))
            return false;

    uint32_t fd_cnt = 0, sp_cnt = 0;
    if (!ar.Count(c.nv_fd_kind, kMaxGpuFdMaps, fd_cnt)) return false;
    if (ar.Reading()) c.nv_fd_kind.resize(fd_cnt);
    for (auto& kv : c.nv_fd_kind)
        if (!ar(kv.first, kv.second)) return false;

    uint32_t channels = 0;
    if (!ar(c.host1x_next_sp, c.host1x_submitted, c.host1x_syncpoints) ||
        !ar.Count(c.host1x_channels, kMaxHost1xChannels, channels)) return false;
    if (ar.Reading()) c.host1x_channels.resize(channels);
    for (auto& kv : c.host1x_channels)
        if (!ar(kv.first, kv.second)) return false;

    if (!ar.Count(c.nv_ch_syncpt, kMaxGpuFdMaps, sp_cnt)) return false;
    if (ar.Reading()) c.nv_ch_syncpt.resize(sp_cnt);
    for (auto& kv : c.nv_ch_syncpt)
        if (!ar(kv.first, kv.second)) return false;

    return ar.Good();
}

bool TransferWsi(Archive& ar, WsiLayerSnapshot& w) {
    if (!ar(w.present_count, w.vi2_rel_seq, w.vi2_rel_issued, w.vi2_notif_bits, w.nx2_vi2_events,
            w.nx2_vi2_notif_ev, w.vi_vsync_ev, w.vi_binder_ev, w.bq_w, w.bq_h, w.bq_next_slot,
            w.bq_buffer_count, w.present_rt_va, w.present_crop_w, w.present_crop_h, w.present_flip_v))
        return false;

    uint32_t disp_cnt = 0;
    if (!ar.Count(w.vi2_displays, kMaxVi2Displays, disp_cnt)) return false;
    if (ar.Reading()) w.vi2_displays.resize(disp_cnt);
    for (auto& d : w.vi2_displays)
        if (!ar(d.name, d.notif_idx)) return false;

    uint32_t layer_cnt = 0;
    if (!ar.Count(w.vi2_layers, kMaxVi2Layers, layer_cnt)) return false;
    if (ar.Reading()) w.vi2_layers.resize(layer_cnt);
    for (auto& l : w.vi2_layers)
        if (!ar(l.token, l.destroy_notif, l.avail_notif, l.held_slots)) return false;

    for (auto& b : w.bq_slots) {
        if (!ar(b.prealloc, b.dequeued, b.width, b.height, b.nvmap_handle, b.offset, b.raw))
            return false;
    }
    return ar.Good();
}

} // namespace

bool ValidateMrs8CompositeTargets(const std::vector<Mrs8TargetMeta>& targets,
                                  const std::vector<std::pair<uint64_t, uint64_t>>& target_ranges,
                                  std::string* err) {
    if (targets.size() > kMaxMrs8Targets)
        return SetErr(err, "MRS8 target count exceeds 64");
    if (targets.size() != target_ranges.size())
        return SetErr(err, "MRS8 target range count mismatch");

    struct Member {
        uint32_t rank = 0;
        uint64_t start = 0;
        uint64_t end = 0;
        uint64_t aligned_staging_bytes = 0;
    };
    struct GroupKey {
        uint64_t va = 0;
        uint64_t bytes = 0;
        bool operator<(const GroupKey& o) const {
            return va != o.va ? va < o.va : bytes < o.bytes;
        }
    };
    std::map<GroupKey, std::vector<Member>> groups;
    uint64_t seen_slots = 0;

    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& t = targets[i];
        const auto& r = target_ranges[i];
        if (t.slot >= kMaxMrs8Targets)
            return SetErr(err, "MRS8 target slot out of range");
        if ((seen_slots & (1ull << t.slot)) != 0ull)
            return SetErr(err, "Duplicate MRS8 slot");
        seen_slots |= (1ull << t.slot);
        if (t.rank == 0u) {
            if (t.union_cpu_va != 0ull || t.union_bytes != 0ull)
                return SetErr(err, "MRS8 ordinary target carries non-zero union range");
            continue;
        }
        if (t.union_bytes == 0ull || t.union_bytes > kMaxMrs8UnionBytes ||
            t.union_cpu_va == 0ull || t.union_cpu_va > UINT64_MAX - t.union_bytes)
            return SetErr(err, "MRS8 composite union range invalid or exceeds 32 MiB");
        if (r.second == 0ull || r.first > UINT64_MAX - r.second)
            return SetErr(err, "MRS8 composite plane interval invalid");
        const uint64_t u_end = t.union_cpu_va + t.union_bytes;
        const uint64_t p_end = r.first + r.second;
        if (r.first < t.union_cpu_va || p_end > u_end)
            return SetErr(err, "MRS8 composite plane lies outside declared union");
        if (t.aligned_staging_bytes < r.second || t.aligned_staging_bytes > kMaxMrs8GroupStagingBytes)
            return SetErr(err, "MRS8 composite aligned staging size invalid");
        groups[{t.union_cpu_va, t.union_bytes}].push_back(
            {t.rank, r.first, p_end, t.aligned_staging_bytes});
    }

    uint64_t prev_union_end = 0;
    bool have_prev_union = false;
    for (auto& [key, members] : groups) {
        if (have_prev_union && key.va < prev_union_end)
            return SetErr(err, "MRS8 composite union ranges overlap or collide");
        prev_union_end = key.va + key.bytes;
        have_prev_union = true;

        if (members.size() < 2u)
            return SetErr(err, "MRS8 composite union requires at least 2 planes");

        std::vector<bool> seen_rank(members.size(), false);
        uint64_t staging_sum = 0;
        for (const auto& m : members) {
            if (m.rank == 0u || m.rank > members.size() || seen_rank[m.rank - 1u])
                return SetErr(err, "MRS8 composite ranks must form 1..N");
            seen_rank[m.rank - 1u] = true;
            if (m.aligned_staging_bytes > kMaxMrs8GroupStagingBytes - staging_sum)
                return SetErr(err, "MRS8 composite group staging exceeds 128 MiB");
            staging_sum += m.aligned_staging_bytes;
        }

        std::sort(members.begin(), members.end(), [](const Member& a, const Member& b) {
            return a.start != b.start ? a.start < b.start : a.end < b.end;
        });

        if (members[0].start != key.va)
            return SetErr(err, "MRS8 composite planes do not cover union start");
        uint64_t cur_end = members[0].end;
        for (size_t j = 1; j < members.size(); ++j) {
            if (members[j].start >= cur_end)
                return SetErr(err, "MRS8 composite planes must strictly overlap (touching alone invalid)");
            cur_end = std::max(cur_end, members[j].end);
        }
        if (cur_end != key.va + key.bytes)
            return SetErr(err, "MRS8 composite planes do not match union end");
    }

    return true;
}

GpuResyncTriggers ComputeGpuResyncTriggers(const GpuCheckpointSnapshot& snap) {
    GpuResyncTriggers triggers{};
    triggers.bump_gpu_tlb_epoch = true;
    triggers.invalidate_texture_cache = true;
    triggers.invalidate_shader_bindings = true;
    triggers.restore_image_history = !snap.image_history.empty();
    return triggers;
}

bool ValidateGpuCheckpointSnapshot(const GpuCheckpointSnapshot& snap, std::string* err) {
    const auto& c = snap.channel;
    if (c.nvmaps.size() > kMaxGpuNvMaps || c.nv_nvmap_handles.size() > kMaxGpuNvMapHandles ||
        c.gpu_regs.size() > kMaxGpuMemRegs || c.gpu_maps.size() > kMaxGpuVaMaps ||
        c.gpu_only_regions.size() > kMaxGpuOnlyRegions || c.as_state.size() > kMaxGpuAsStates ||
        c.nv_fd_kind.size() > kMaxGpuFdMaps || c.nv_ch_syncpt.size() > kMaxGpuFdMaps)
        return SetErr(err, "GPU channel table exceeds capacity");
    if (c.syncpt_count > kMaxGpuSyncpoints)
        return SetErr(err, "GPU syncpoint count out of range");
    for (const auto& r : c.gpu_only_regions) {
        if (r.end_va < r.gpu_va) return SetErr(err, "Invalid GPU-only region range");
    }
    for (const auto& m : c.gpu_maps) {
        if (m.size > 0 && (m.gpu_va > UINT64_MAX - m.size || m.cpu_va > UINT64_MAX - m.size))
            return SetErr(err, "GPU VA mapping wraps 64-bit space");
    }
    if (c.host1x_channels.size() > kMaxHost1xChannels || c.host1x_next_sp < 30u)
        return SetErr(err, "Invalid video channel state");
    std::map<uint32_t, uint8_t> kinds;
    size_t expected_channels = 0;
    for (const auto& [fd, kind] : c.nv_fd_kind) {
        if (kind > kVicFd || !kinds.emplace(fd, kind).second)
            return SetErr(err, "Invalid or duplicate nvdrv descriptor");
        if (kind == kNvDecFd || kind == kVicFd) ++expected_channels;
    }
    if (expected_channels != c.host1x_channels.size())
        return SetErr(err, "Incomplete video channels");
    for (const auto& [fd, sp] : c.host1x_channels) {
        const auto it = kinds.find(fd);
        if (it == kinds.end() || (it->second != kNvDecFd && it->second != kVicFd) ||
            sp < 30u || sp >= 46u)
            return SetErr(err, "Invalid video channel binding");
        kinds.erase(it);
    }

    const auto& w = snap.wsi;
    if (w.vi2_displays.size() > kMaxVi2Displays || w.vi2_layers.size() > kMaxVi2Layers ||
        w.bq_next_slot >= kMaxBqSlots || w.bq_buffer_count > kMaxBqSlots)
        return SetErr(err, "WSI layer table exceeds capacity");
    for (const auto& b : w.bq_slots) {
        if (b.width > 16384u || b.height > 16384u) return SetErr(err, "Invalid BufferQueue slot extent");
    }

    if (snap.has_stage1) {
        const auto& s = snap.stage1;
        if (!gpu::ValidateStage1Snapshot(s))
            return SetErr(err, "Invalid or unsupported Stage 1 synchronization state");
    }

    uint64_t total_history_bytes = 0;
    if (snap.image_history.size() > kMaxImageHistoryRecords)
        return SetErr(err, "GPU image history record count exceeds 65536");
    for (const auto& rec : snap.image_history) {
        if (rec.data.size() > gpu::kImageHistoryChunkBytes ||
            rec.data.size() > kMaxImageHistoryTotalBytes - total_history_bytes)
            return SetErr(err, "GPU image history exceeds 2 GiB streaming budget");
        total_history_bytes += rec.data.size();
    }
    if (!gpu::ValidateImageHistorySequence(snap.image_history))
        return SetErr(err, "Invalid GPU image history sequence");

    SsboHistory history{};
    for (const auto& rec : snap.gpu_ssbos) {
        if (!history.Header(rec.header, err) || !history.Payload(rec.data.data(), rec.data.size(), err))
            return false;
    }
    if (!history.Complete(err)) return false;

    if (!ValidateMrs8CompositeTargets(snap.mrs8_targets, snap.mrs8_target_ranges, err))
        return false;

    return true;
}

bool GpuBackend::TransferStream(Archive& ar, gpu::ParallelRecorder* recorder,
                                gpu::Stage1FrontEnd* stage1, GpuResyncTriggers* out_triggers,
                                std::string* err) {
    if (!ar.Reading()) {
        auto snap = std::make_unique<GpuCheckpointSnapshot>();
        if (!Capture(*snap, recorder, stage1, err)) return false;
        return GpuState::Transfer(ar, *snap, err, nullptr);
    }
    auto snap = std::make_unique<GpuCheckpointSnapshot>();
    if (!GpuState::Transfer(ar, *snap, err, nullptr)) return false;
    return Restore(*snap, recorder, stage1, out_triggers, err);
}

bool GpuState::Transfer(Archive& ar, GpuCheckpointSnapshot& snap, std::string* err,
                        const GpuStreamHooks* hooks) {
    if (!ar.BeginSection(kTagGpu, kGpuSectionVersion)) return SetErr(err, ar.Error());
    if (!ar.Reading()) {
        std::string v_err;
        if (!ValidateGpuCheckpointSnapshot(snap, &v_err)) {
            ar.Require(false, v_err.c_str());
            return SetErr(err, v_err.c_str());
        }
        ar.SetFlags(ar.Flags() | kSecGpu);
    } else {
        ResetGpuCheckpointSnapshot(snap);
    }

    if (!ar(snap.has_stage1, snap.has_recorder)) return SetErr(err, ar.Error());
    if (snap.has_stage1 && !TransferStage1(ar, snap.stage1)) return SetErr(err, ar.Error());

    if (!TransferChannel(ar, snap.channel) || !TransferWsi(ar, snap.wsi))
        return SetErr(err, ar.Error());

    uint32_t mrs8_cnt = 0;
    if (!ar.Count(snap.mrs8_targets, kMaxMrs8Targets, mrs8_cnt)) return SetErr(err, ar.Error());
    if (ar.Reading()) {
        snap.mrs8_targets.resize(mrs8_cnt);
        snap.mrs8_target_ranges.resize(mrs8_cnt);
    } else if (snap.mrs8_target_ranges.size() != snap.mrs8_targets.size()) {
        ar.Require(false, "MRS8 target range count mismatch");
        return SetErr(err, ar.Error());
    }
    for (uint32_t i = 0; i < mrs8_cnt; ++i) {
        auto& t = snap.mrs8_targets[i];
        auto& r = snap.mrs8_target_ranges[i];
        if (!ar(t.slot, t.rank, t.union_cpu_va, t.union_bytes, t.aligned_staging_bytes, r.first,
                r.second))
            return SetErr(err, ar.Error());
    }

    if (!ar(snap.resync_triggers.bump_gpu_tlb_epoch, snap.resync_triggers.invalidate_texture_cache,
            snap.resync_triggers.invalidate_shader_bindings, snap.resync_triggers.restore_image_history))
        return SetErr(err, ar.Error());

    if (ar.Reading()) {
        std::string v_err;
        if (!ValidateGpuCheckpointSnapshot(snap, &v_err)) {
            ar.Require(false, v_err.c_str());
            return SetErr(err, v_err.c_str());
        }
        if (hooks && hooks->prepare_restore) {
            if (!hooks->prepare_restore(hooks->user, snap, err)) {
                ar.Require(false, (err && !err->empty()) ? err->c_str() : "GPU prepare_restore failed");
                return false;
            }
        }
    }

    // Stream 1: sentinel-framed ImageHistory records (zero heap buffer in streaming mode).
    uint32_t streamed_img_stripes = 0u;
    if (!ar.Reading()) {
        if (hooks && hooks->capture_images) {
            struct ImgWriteCtx {
                Archive* ar = nullptr;
                uint64_t count = 0;
                uint64_t total_bytes = 0;
                std::string* err = nullptr;
                gpu::ImageHistoryStream history{};
            } wctx{&ar, 0, 0, err};
            const bool ok = hooks->capture_images(
                hooks->user,
                [](void* u, const gpu::ImageHistory& hdr, const uint8_t* data, size_t bytes) -> bool {
                    auto* c = static_cast<ImgWriteCtx*>(u);
                    if (c->count >= kMaxImageHistoryRecords) {
                        SetErr(c->err, "GPU image history record count exceeds 65536");
                        return false;
                    }
                    if (!data || !c->history.Push(hdr, bytes)) {
                        SetErr(c->err, "Invalid GPU image history stripe");
                        return false;
                    }
                    if (bytes > gpu::kImageHistoryChunkBytes ||
                        bytes > kMaxImageHistoryTotalBytes - c->total_bytes) {
                        SetErr(c->err, "GPU image history exceeds 2 GiB streaming budget");
                        return false;
                    }
                    uint8_t more = 1u;
                    auto hdr_copy = hdr;
                    uint32_t n = static_cast<uint32_t>(bytes);
                    if (!(*c->ar)(more, hdr_copy, n) || !c->ar->Write(data, bytes)) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    ++c->count;
                    c->total_bytes += bytes;
                    return true;
                },
                &wctx, kMaxImageHistoryTotalBytes, snap.wsi.present_rt_va);
            if (!ok) {
                ar.Require(false, (err && !err->empty()) ? err->c_str() : "GPU image history capture failed");
                return SetErr(err, (err && !err->empty()) ? err->c_str() : "GPU image history capture failed");
            }
            if (!ar.Require(wctx.history.Complete(), "Incomplete GPU image history capture"))
                return SetErr(err, ar.Error());
        } else {
            for (const auto& rec : snap.image_history) {
                uint8_t more = 1u;
                auto hdr_copy = rec.header;
                uint32_t n = static_cast<uint32_t>(rec.data.size());
                if (!ar(more, hdr_copy, n) || !ar.Write(rec.data.data(), rec.data.size()))
                    return SetErr(err, ar.Error());
            }
        }
        uint8_t end_marker = 0u;
        if (!ar(end_marker)) return SetErr(err, ar.Error());
    } else {
        struct ImgReadCtx {
            Archive* ar = nullptr;
            uint64_t count = 0;
            uint64_t total_bytes = 0;
            size_t pending_bytes = 0;
            bool ended = false;
            std::string* err = nullptr;
            gpu::ImageHistoryStream history{};
        } rctx{&ar, 0, 0, 0, false, err};

        if (hooks && hooks->restore_images) {
            uint64_t restored_bytes = 0;
            const bool ok = hooks->restore_images(
                hooks->user,
                [](void* u, bool* out_has_more, gpu::ImageHistory* out_hdr, size_t* out_bytes) -> bool {
                    auto* c = static_cast<ImgReadCtx*>(u);
                    if (c->pending_bytes) return SetErr(c->err, "Missing GPU image history pixels");
                    if (c->ended) {
                        *out_has_more = false;
                        return true;
                    }
                    uint8_t more = 0u;
                    if (!(*c->ar)(more)) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    if (more > 1u) {
                        SetErr(c->err, "Invalid GPU image history sentinel");
                        return false;
                    }
                    if (more == 0u) {
                        if (!c->history.Complete()) return SetErr(c->err, "Incomplete GPU image history");
                        c->ended = true;
                        *out_has_more = false;
                        return true;
                    }
                    if (c->count >= kMaxImageHistoryRecords) {
                        SetErr(c->err, "GPU image history record count exceeds 65536");
                        return false;
                    }
                    gpu::ImageHistory hdr{};
                    uint32_t n = 0u;
                    if (!(*c->ar)(hdr, n)) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    if (n > gpu::kImageHistoryChunkBytes ||
                        n > kMaxImageHistoryTotalBytes - c->total_bytes) {
                        SetErr(c->err, "GPU image history exceeds 2 GiB streaming budget");
                        return false;
                    }
                    if (n > c->ar->Length() - c->ar->Position()) {
                        SetErr(c->err, "GPU image history truncated");
                        return false;
                    }
                    if (!c->history.Push(hdr, n)) return SetErr(c->err, "Invalid GPU image history stripe");
                    c->pending_bytes = n;
                    c->total_bytes += n;
                    ++c->count;
                    *out_has_more = true;
                    *out_hdr = hdr;
                    *out_bytes = n;
                    return true;
                },
                [](void* u, uint8_t* dst, size_t bytes) -> bool {
                    auto* c = static_cast<ImgReadCtx*>(u);
                    if (!dst || !bytes || bytes != c->pending_bytes) {
                        SetErr(c->err, "GPU image history byte count mismatch");
                        return false;
                    }
                    c->pending_bytes = 0u;
                    if (bytes > 0u && !c->ar->Bytes(dst, bytes)) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    return true;
                },
                &rctx, &streamed_img_stripes, &restored_bytes);
            if (!ok) {
                ar.Require(false, (err && !err->empty()) ? err->c_str() : "GPU image history restore failed");
                return SetErr(err, (err && !err->empty()) ? err->c_str() : "GPU image history restore failed");
            }
            if (!rctx.ended || rctx.pending_bytes || rctx.count != streamed_img_stripes ||
                rctx.total_bytes != restored_bytes) {
                ar.Require(false, "Incomplete GPU image history restore");
                return SetErr(err, ar.Error());
            }
        } else {
            uint64_t total_history_bytes = 0;
            for (;;) {
                uint8_t more = 0u;
                if (!ar(more) || !ar.Require(more <= 1u, "Invalid GPU image history sentinel"))
                    return SetErr(err, ar.Error());
                if (more == 0u) break;
                if (!ar.Require(snap.image_history.size() < kMaxImageHistoryRecords,
                                "GPU image history record count exceeds 65536"))
                    return SetErr(err, ar.Error());
                gpu::ImageHistoryRecord rec{};
                uint32_t bytes = 0u;
                if (!ar(rec.header, bytes)) return SetErr(err, ar.Error());
                if (!ar.Require(bytes <= gpu::kImageHistoryChunkBytes &&
                                    bytes <= kMaxImageHistoryTotalBytes - total_history_bytes,
                                "GPU image history exceeds 2 GiB streaming budget") ||
                    !ar.Require(bytes <= ar.Length() - ar.Position(), "GPU image history truncated"))
                    return SetErr(err, ar.Error());
                rec.data.resize(bytes);
                if (bytes > 0u && !ar.Array(rec.data.data(), bytes)) return SetErr(err, ar.Error());
                total_history_bytes += bytes;
                snap.image_history.push_back(std::move(rec));
            }
            streamed_img_stripes = static_cast<uint32_t>(snap.image_history.size());
        }
    }

    // Stream 2: sentinel-framed gpu_written SSBO snapshots.
    if (!ar.Reading()) {
        if (hooks && hooks->capture_ssbos) {
            struct SsboWriteCtx {
                Archive* ar;
                std::string* err;
                SsboHistory history{};
            } wctx{&ar, err};
            const bool ok = hooks->capture_ssbos(
                hooks->user,
                [](void* u, const gpu::GpuSsboSnapshotHeader& hdr, const uint8_t* data, size_t bytes) -> bool {
                    auto* c = static_cast<SsboWriteCtx*>(u);
                    if (!c->history.Header(hdr, c->err) || !c->history.Payload(data, bytes, c->err))
                        return false;
                    uint8_t more = 1u;
                    auto hdr_copy = hdr;
                    if (!(*c->ar)(more, hdr_copy) || (bytes > 0u && !c->ar->Write(data, bytes))) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    return true;
                },
                &wctx, kMaxGpuSsboTotalBytes);
            if (!ok || !wctx.history.Complete(err)) {
                ar.Require(false, (err && !err->empty()) ? err->c_str() : "GPU SSBO capture failed");
                return SetErr(err, (err && !err->empty()) ? err->c_str() : "GPU SSBO capture failed");
            }
        } else {
            for (const auto& rec : snap.gpu_ssbos) {
                uint8_t more = 1u;
                auto hdr_copy = rec.header;
                if (!ar(more, hdr_copy) ||
                    (rec.data.size() > 0u && !ar.Write(rec.data.data(), rec.data.size())))
                    return SetErr(err, ar.Error());
            }
        }
        uint8_t end_marker = 0u;
        if (!ar(end_marker)) return SetErr(err, ar.Error());
    } else {
        struct SsboReadCtx {
            Archive* ar;
            std::string* err;
            SsboHistory history{};
            bool ended = false;
        } rctx{&ar, err};

        if (hooks && hooks->restore_ssbos) {
            uint32_t restored_cnt = 0u;
            uint64_t restored_bytes = 0ull;
            const bool ok = hooks->restore_ssbos(
                hooks->user,
                [](void* u, bool* out_has_more, gpu::GpuSsboSnapshotHeader* out_hdr) -> bool {
                    auto* c = static_cast<SsboReadCtx*>(u);
                    if (c->ended) {
                        *out_has_more = false;
                        return true;
                    }
                    uint8_t more = 0u;
                    if (!(*c->ar)(more)) {
                        SetErr(c->err, c->ar->Error());
                        return false;
                    }
                    if (more > 1u) {
                        SetErr(c->err, "Invalid GPU SSBO sentinel");
                        return false;
                    }
                    if (more == 0u) {
                        if (!c->history.Complete(c->err)) return false;
                        c->ended = true;
                        *out_has_more = false;
                        return true;
                    }
                    gpu::GpuSsboSnapshotHeader hdr{};
                    if (!(*c->ar)(hdr)) return SetErr(c->err, c->ar->Error());
                    if (!c->history.Header(hdr, c->err)) return false;
                    if (hdr.size > c->ar->Length() - c->ar->Position()) {
                        SetErr(c->err, "GPU SSBO snapshot truncated");
                        return false;
                    }
                    *out_has_more = true;
                    *out_hdr = hdr;
                    return true;
                },
                [](void* u, uint8_t* dst, size_t bytes) -> bool {
                    auto* c = static_cast<SsboReadCtx*>(u);
                    if (!dst || !bytes || bytes != c->history.pending.size)
                        return SetErr(c->err, "GPU SSBO byte count mismatch");
                    if (!c->ar->Bytes(dst, bytes)) return SetErr(c->err, c->ar->Error());
                    return c->history.Payload(dst, bytes, c->err);
                },
                &rctx, &restored_cnt, &restored_bytes);
            if (!ok) {
                ar.Require(false, (err && !err->empty()) ? err->c_str() : "GPU SSBO restore failed");
                return SetErr(err, (err && !err->empty()) ? err->c_str() : "GPU SSBO restore failed");
            }
            if (!rctx.ended || !rctx.history.Complete(err) || rctx.history.count != restored_cnt ||
                rctx.history.total_bytes != restored_bytes) {
                ar.Require(false, "Incomplete GPU SSBO restore");
                return SetErr(err, ar.Error());
            }
        } else {
            uint64_t total_ssbo_bytes = 0;
            for (;;) {
                uint8_t more = 0u;
                if (!ar(more) || !ar.Require(more <= 1u, "Invalid GPU SSBO sentinel"))
                    return SetErr(err, ar.Error());
                if (more == 0u) break;
                if (!ar.Require(snap.gpu_ssbos.size() < kMaxGpuSsboCount,
                                "GPU SSBO snapshot count exceeds 4096"))
                    return SetErr(err, ar.Error());
                GpuSsboRecord rec{};
                if (!ar(rec.header)) return SetErr(err, ar.Error());
                if (!ar.Require(rec.header.size <= kMaxGpuSsboSingleBytes &&
                                    rec.header.size <= kMaxGpuSsboTotalBytes - total_ssbo_bytes,
                                "GPU SSBO snapshot exceeds 512 MiB budget") ||
                    !ar.Require(rec.header.size <= ar.Length() - ar.Position(),
                                "GPU SSBO snapshot truncated"))
                    return SetErr(err, ar.Error());
                rec.data.resize(rec.header.size);
                if (rec.header.size > 0u && !ar.Array(rec.data.data(), rec.header.size))
                    return SetErr(err, ar.Error());
                total_ssbo_bytes += rec.header.size;
                snap.gpu_ssbos.push_back(std::move(rec));
            }
        }
    }

    if (!ar.EndSection(kTagGpu)) return SetErr(err, ar.Error());
    std::string v_err;
    if (!ValidateGpuCheckpointSnapshot(snap, &v_err)) {
        ar.Require(false, v_err.c_str());
        return SetErr(err, v_err.c_str());
    }
    if (ar.Reading()) {
        snap.resync_triggers = ComputeGpuResyncTriggers(snap);
        snap.resync_triggers.restore_image_history = (streamed_img_stripes > 0u);
    }
    return true;
}

} // namespace mariachii::state
