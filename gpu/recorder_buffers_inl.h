// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

inline size_t ParallelRecorder::MeshCounterStride() const {
    // Each pass counter is a separate SSBO, including the four-byte atomic.
    const size_t alignment = ctx_->props.limits.minStorageBufferOffsetAlignment;
    return alignment > sizeof(uint32_t) ? alignment : sizeof(uint32_t);
}

inline size_t ParallelRecorder::MeshCounterSlotBytes() const {
    return kMeshCountersPerSlot * MeshCounterStride() + kMeshIndFeedbackBytes;
}

inline void ParallelRecorder::RetireSsboVersion(PersistentSsboEntry& e) {
    if (e.cached_vidx != UINT32_MAX) {
        mem_versions_.RemoveEntry(e.cached_vidx);
        e.cached_vidx = UINT32_MAX;
    }
}

inline void ParallelRecorder::AdoptDeferredGwCopies(std::vector<DeferredGwGrowth>& growths,
                                                    uint32_t child, uint32_t parent) {
    for (auto& g : growths) {
        if (g.entry_idx != child) continue;
        g.entry_idx = parent;
        g.is_absorbed_copy = true;
        g.intermediate = true;
    }
}

inline bool ParallelRecorder::ApplyDeferredGwGrowthCopies(
    uint8_t* pool_base, size_t cap,
    const std::vector<DeferredGwGrowth>& growths,
    void (*flush_range)(size_t off, size_t len, void* u),
    void* user) {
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

inline void ParallelRecorder::ChainDeferredGwRelocation(std::vector<DeferredGwGrowth>& growths,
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

inline void ParallelRecorder::AdvanceGwWrittenListEpoch() {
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

inline void ParallelRecorder::ResetGwWrittenTracking() {
    AdvanceGwWrittenListEpoch();
    for (uint32_t i = 0u; i < 4u; ++i) recent_written_gw_ring_[i].clear();
    for (uint32_t i = 0u; i < 4u; ++i) recent_lin_rts_[i].clear();
    for (uint32_t i = 0u; i < 4u; ++i) recent_occ_vas_[i].clear();
    slot_has_same_frame_occ_[0] = slot_has_same_frame_occ_[1] = false;
    slot_has_prev_frame_occ_[0] = slot_has_prev_frame_occ_[1] = false;
}

inline void ParallelRecorder::MarkGwWrittenThisFrame(uint32_t gidx, uint32_t cur_frame, uint32_t write_pass) {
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

inline void ParallelRecorder::MarkGwWrittenFromWorker(uint32_t wid, uint32_t gidx, uint32_t cur_frame, uint32_t write_pass) {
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

inline bool ParallelRecorder::IsSsboWrittenAtOrBeforePass(uint32_t entry_idx, uint32_t cur_frame, uint32_t draw_pass) const {
    if (entry_idx >= ssbo_entries_.size()) return false;
    const auto& se = ssbo_entries_[entry_idx];
    if (__atomic_load_n(&se.last_gpu_write_frame, __ATOMIC_ACQUIRE) != cur_frame) return false;
    return __atomic_load_n(&se.first_gpu_write_pass, __ATOMIC_RELAXED) <= draw_pass;
}

inline bool ParallelRecorder::AllRoBloomMayOverlap(uint64_t gva, uint32_t sz) const {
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

inline void ParallelRecorder::MarkGpuWrittenDirty() {
    gpu_written_dirty_ = true;
    all_gw_ranges_dirty_ = true;
    all_ro_ranges_dirty_ = true;
    bda_gw_base_dirty_ = true;
    gpu_written_valid_until_ = 0u;
}

inline bool ParallelRecorder::AllGwBloomMayContainPoint(uint64_t gva) const {
    return all_gw_bloom_all_ || GwBloomMayContain(all_gw_bloom_, gva & ~0xFFFFull);
}

inline bool ParallelRecorder::AllGwBloomMayOverlap(uint64_t gva, uint32_t sz) const {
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

inline bool ParallelRecorder::OverlapsAllGwRanges(uint64_t gva, uint32_t sz) const {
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

inline bool ParallelRecorder::HasMatchingSubMipRt(uint64_t tex_gva, uint32_t width, uint32_t height,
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

inline void ParallelRecorder::BuildGpuCopyDstRanges(const std::vector<GpuCopyPacket>* copies, uint64_t seq) {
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

inline bool ParallelRecorder::OverlapsGpuCopyDstFast(uint64_t gva, uint32_t sz) const {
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

inline void ParallelRecorder::CollectOverlappingGpuWrittenRanges(
    uint64_t gva, uint32_t min_bytes,
    std::vector<const GpuSsboRange*>& out) const {
    CollectOverlappingSortedRanges(gpu_written_ranges_, gpu_written_min_g_, gpu_written_max_e_,
                                   gva, min_bytes, out);
}

inline void ParallelRecorder::BumpSsboGwAddEpoch(uint64_t gva, uint64_t end) {
    if (++ssbo_gw_add_epoch_ == 0u) ssbo_gw_add_epoch_ = 1u;
    recent_gw_added_[ssbo_gw_add_epoch_ & (kRecentGwAddedCap - 1u)] = {gva, end};
}

inline bool ParallelRecorder::OverlapsRecentGwOrAll(uint32_t prev_ep, uint64_t gva, uint32_t sz) {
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

inline uint32_t ParallelRecorder::NextSsboEntryGen() {
    if (++next_ssbo_entry_gen_ == 0u) next_ssbo_entry_gen_ = 1u;
    return next_ssbo_entry_gen_;
}

} // namespace mariachii::gpu
