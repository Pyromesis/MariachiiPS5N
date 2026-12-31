// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/storage_span.h"
#include "platform/ps5/log.h"
#include "gpu/memory_version.h"

#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mariachii::gpu {

void ParallelRecorder::RebuildSsboHash() {
    const auto begin = platform::NowNs();
    all_ro_ranges_dirty_ = true;
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const uint64_t gva = ssbo_entries_[i].guest_va;
        if (gva == 0) continue;
        uint64_t hh = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        hh ^= hh >> 33;
        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[sl] >= 0) sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[sl] = static_cast<int32_t>(i);
    }
    storage_timing_.hash_ns += platform::NowNs() - begin;
}

uint32_t ParallelRecorder::ComputeGeometricGwGrowSize(uint32_t eidx, uint32_t min_need,
                                                      bool exact_size,
                                                      TranslateSpanFn translate_span, void* user) {
    if (exact_size || eidx >= ssbo_entries_.size() || min_need >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const auto& e = ssbo_entries_[eidx];
    if (e.guest_va == 0ull || e.size >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const uint32_t doubled = e.size * 2u;
    uint32_t target = (doubled > min_need) ? doubled : min_need;
    if (target < 4096u) target = 4096u;
    uint32_t geo = 4096u;
    while (geo < target && geo < StorageSpan::kMaxShadow) geo <<= 1;
    if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
    if (geo <= min_need) return min_need;

    uint32_t cap = geo;
    RefreshAllGwRanges();
    if (!all_gw_ranges_.empty()) {
        auto it = std::upper_bound(
            all_gw_ranges_.begin(), all_gw_ranges_.end(), e.guest_va,
            [](uint64_t g, const GpuSsboRange& r) { return g < r.gva; });
        while (it != all_gw_ranges_.end() && it->entry_idx == eidx) ++it;
        if (it != all_gw_ranges_.end() && it->gva > e.guest_va) {
            const uint64_t gap = it->gva - e.guest_va;
            if (gap < cap) cap = static_cast<uint32_t>(gap);
        }
    }
    if (cap > min_need && translate_span != nullptr) {
        uint64_t cg = 0ull;
        const uint64_t cva = translate_span(e.guest_va, &cg, user);
        if (cva >= 0x100000ull && cva < 0x4000000000ull) {
            if (cg < cap) cap = static_cast<uint32_t>(cg);
        } else {
            cap = min_need;
        }
    }
    return (cap > min_need) ? cap : min_need;
}

bool ParallelRecorder::GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                                          const uint8_t* fastmem_base,
                                          uint64_t (*translate_va)(uint64_t, void*), void* user,
                                          TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return false;
    auto& e0 = ssbo_entries_[eidx];
    if (!e0.gpu_written || e0.host_va[0] == 0 || new_sz <= e0.size) return false;
    constexpr uint32_t kMaxGwSz = 64u * 1024u * 1024u;
    if (new_sz > kMaxGwSz) new_sz = kMaxGwSz;
    if (new_sz <= e0.size) return false;

    const uint64_t base_gva = e0.guest_va;
    const auto grow_begin = platform::NowNs();
    ++storage_timing_.growths;
    RefreshAllGwRanges();
    StorageSpan span{base_gva, new_sz};
    const size_t pos = span.IsolatedGrowthIndex(all_gw_ranges_, eidx, e0.size);
    bool isolated = pos < all_gw_ranges_.size();
    if (isolated) {
        for (size_t ri = (pos > 0u ? pos - 1u : 0u); ri < all_gw_ranges_.size(); ++ri) {
            const auto& r = all_gw_ranges_[ri];
            if (r.gva >= base_gva + new_sz) break;
            if (r.entry_idx != eidx && r.gva > base_gva) {
                isolated = false;
                break;
            }
        }
    }
    if (!isolated) {
        if (span.Expand(gpu_written_ssbo_indices_, ssbo_entries_)) new_sz = span.bytes;
        // Also expand past any tail-overlapping GW entries when growing beyond kMaxShadow (up to kMaxGwSz)
        // so split-brain overlapping GPU-written slices never coexist.
        for (;;) {
            uint32_t prev_sz = new_sz;
            for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
                const uint64_t req = (o.guest_va - base_gva) + o.size;
                if (req > new_sz && req <= kMaxGwSz) {
                    new_sz = static_cast<uint32_t>(req);
                }
            }
            if (new_sz == prev_sz) break;
        }
    }

    const uint32_t prev_slot = cur_slot_ ^ 1u;
    const bool prev_slot_active = IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot);
    int32_t existing_dg_idx = -1;
    for (size_t di = 0u; di < deferred_gw_growths_.size(); ++di) {
        if (deferred_gw_growths_[di].entry_idx == eidx && !deferred_gw_growths_[di].is_absorbed_copy) {
            existing_dg_idx = static_cast<int32_t>(di);
            break;
        }
    }
    const bool already_deferred = (existing_dg_idx >= 0);
    auto is_entry_deferred = [&](uint32_t idx) -> bool {
        for (const auto& dg : deferred_gw_growths_) {
            if (dg.entry_idx == idx) return true;
        }
        return false;
    };
    auto is_entry_in_prev_rb = [&](uint32_t idx) -> bool {
        for (const uint32_t rbi : pending_ssbo_readback_[prev_slot]) {
            if (rbi == idx) return true;
        }
        return false;
    };
    const bool prev_slot_may_touch =
        !isolated || already_deferred ||
        (e0.last_used_frame + 1u >= cur_frame && e0.last_used_frame < cur_frame) ||
        (e0.last_gpu_write_frame + 1u >= cur_frame && e0.last_gpu_write_frame < cur_frame) ||
        (e0.last_rb_enqueued_frame + 1u >= cur_frame && e0.last_rb_enqueued_frame < cur_frame);
    const bool was_large0 = e0.UsesLargeShadow();
    const bool now_large0 = (new_sz > 524288u);
    const bool word_aligned_sizes = ((e0.size & 3u) == 0u) && ((new_sz & 3u) == 0u);
    bool overlap_deferred = already_deferred;
    bool can_defer_absorb =
        !isolated && !e0.host_va[1] && !was_large0 && !now_large0 &&
        prev_slot_active && word_aligned_sizes &&
        (!e0.shadow_words.empty() || e0.cpu_no_access) &&
        ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    if (!isolated) {
        for (const uint32_t oidx : gpu_written_ssbo_indices_) {
            if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
            const auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
            if (is_entry_deferred(oidx)) overlap_deferred = true;
            if (can_defer_absorb) {
                if ((o.guest_va - base_gva) + o.size > new_sz && o.size > 65536u) continue;
                const uint64_t rel_off = o.guest_va - base_gva;
                const uint32_t copy_len = (rel_off + o.size <= new_sz) ? o.size : static_cast<uint32_t>(new_sz - rel_off);
                if (o.UsesLargeShadow() || o.host_va[1] != 0ull ||
                    (o.shadow_words.empty() && !o.cpu_no_access) ||
                    (rel_off & 3ull) != 0ull || (copy_len & 3u) != 0u ||
                    is_entry_in_prev_rb(oidx)) {
                    can_defer_absorb = false;
                }
            }
        }
    }
    const bool large_pages_materialized =
        was_large0 && now_large0 && e0.large_shadow && e0.size <= kLargeShadowFullRangeMaxBytes &&
        e0.large_shadow->pages.size() >= ((e0.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift);
    const bool can_defer_large =
        isolated && !already_deferred && !e0.host_va[1] && large_pages_materialized &&
        prev_slot_may_touch && prev_slot_active && word_aligned_sizes &&
        !is_entry_in_prev_rb(eidx) && ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    const bool chained_ok =
        already_deferred && (isolated || can_defer_absorb) &&
        !e0.host_va[1] && !was_large0 && !now_large0 &&
        prev_slot_active && word_aligned_sizes &&
        (!e0.shadow_words.empty() || e0.cpu_no_access) &&
        ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    // Small appends can stay in the already committed 256-byte allocation with zero fence wait.
    // Isolated (and eligible chained / non-isolated <=512 KiB / materialized large) relocating
    // growths while prev_slot is in flight allocate a fresh slice, populate [old_sz, new_sz) from
    // guest RAM, retire old_off on cur_frame, and defer copying GPU-written prefixes to
    // CommitStagedSsboDeltas() after post-wake drain.
    const uint32_t usable_pool_sz =
        (e0.pool_sz > (e0.host_off[0] & 255u)) ? (e0.pool_sz - static_cast<uint32_t>(e0.host_off[0] & 255u)) : 0u;
    const bool in_place =
        isolated && !e0.host_va[1] && new_sz <= usable_pool_sz && !already_deferred &&
        (!prev_slot_active || !prev_slot_may_touch || !e0.shadow_words.empty() || e0.cpu_no_access || was_large0) &&
        (!prev_slot_active || (e0.size & 63u) == 0u || (!now_large0 && word_aligned_sizes));
    const bool in_place_chained =
        isolated && chained_ok && new_sz <= usable_pool_sz &&
        (deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].copy_old_prefix ||
         (!deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty() &&
          deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].old_bytes +
                  deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.size() ==
              e0.size) ||
         (deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty() &&
          (e0.size & 63u) == 0u));
    const bool in_place_any = in_place || in_place_chained;
    const bool defer_reloc_chained = chained_ok && !in_place_chained;
    const bool defer_reloc =
        !in_place_any &&
        ((isolated && !e0.host_va[1] && !was_large0 && !now_large0 && !already_deferred &&
          prev_slot_may_touch && prev_slot_active && word_aligned_sizes &&
          (!e0.shadow_words.empty() || e0.cpu_no_access) &&
          ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr) ||
         can_defer_large || can_defer_absorb || defer_reloc_chained);
    const bool use_staged_tail =
        (in_place && prev_slot_active && ((e0.size & 63u) != 0u)) ||
        (in_place_chained && !deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].copy_old_prefix &&
         !deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty());

    if (!in_place_any && !defer_reloc) {
        if ((prev_slot_may_touch || overlap_deferred) && prev_slot_active) {
            ++prof_ssbo_fence_waits_[0];
            if (!isolated) ++prof_ssbo_fence_reasons_[0];
            if (already_deferred) ++prof_ssbo_fence_reasons_[1];
            if (was_large0 || now_large0) ++prof_ssbo_fence_reasons_[2];
            if (e0.shadow_words.empty() && !e0.cpu_no_access) ++prof_ssbo_fence_reasons_[3];
            if (!word_aligned_sizes) ++prof_ssbo_fence_reasons_[4];
            if (e0.host_va[1] != 0ull) ++prof_ssbo_fence_reasons_[5];
            CompleteSlotFence(prev_slot);
            DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                               cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                               /*priority_only=*/false,
                                               /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
        }
        if (!deferred_gw_growths_.empty() &&
            !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
            CommitDeferredGwGrowths();
        }
    }

    void* ncpu0 = nullptr;
    uint64_t nhva0 = 0;
    size_t noff0 = 0;
    uint32_t npsz = 0;
    if (in_place_any) {
        noff0 = e0.host_off[0];
        nhva0 = e0.host_va[0];
        ncpu0 = ssbo_pool_.MappedBase() + noff0;
        npsz = e0.pool_sz;
    } else if (!AllocSsboSlice(new_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, /*top_down=*/false, e0.guest_va)) {
        return false;
    }

    auto& e = ssbo_entries_[eidx];
    const uint64_t old_hva = e.host_va[0];
    const size_t old_off = e.host_off[0];
    const uint64_t old_hva1 = e.host_va[1];
    const size_t old_off1 = e.host_off[1];
    const uint32_t old_sz = e.size;
    const uint32_t old_psz = e.pool_sz;
    uint8_t* dst_base = static_cast<uint8_t*>(ncpu0);
    uint8_t* pool_base = ssbo_pool_.MappedBase();

    // Preserve existing live GPU-written bytes in [0, old_sz) (deferred to CommitStagedSsboDeltas on defer_reloc).
    bool flushed_gw_grow = false;
    if (!in_place_any && !defer_reloc) {
        ssbo_pool_.InvalidateCpuRange(old_off, old_sz);
        std::memcpy(dst_base, pool_base + old_off, old_sz);
        ssbo_pool_.FlushCpuRangeNoFence(noff0, old_sz);
        flushed_gw_grow = true;
    } else if (defer_reloc_chained) {
        const auto& prev_dg = deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)];
        const uint32_t mid_len = (old_sz > prev_dg.old_bytes) ? (old_sz - prev_dg.old_bytes) : 0u;
        if (mid_len > 0u) {
            if (!prev_dg.staged_tail.empty() && prev_dg.staged_tail.size() == mid_len) {
                std::memcpy(dst_base + prev_dg.old_bytes, prev_dg.staged_tail.data(), mid_len);
            } else {
                std::memcpy(dst_base + prev_dg.old_bytes, pool_base + old_off + prev_dg.old_bytes, mid_len);
            }
            ssbo_pool_.FlushCpuRangeNoFence(noff0 + prev_dg.old_bytes, mid_len);
            flushed_gw_grow = true;
        }
    }

    // Populate newly extended tail [old_sz, new_sz) from guest RAM.
    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    const uint32_t tail_need = new_sz - old_sz;
    std::vector<uint8_t> staged_tail;
    uint8_t* tail_dst = dst_base + old_sz;
    if (use_staged_tail) {
        staged_tail.resize(tail_need);
        tail_dst = staged_tail.data();
    }
    uint32_t tail_done = 0;
    while (tail_done < tail_need) {
        const uint64_t gva = base_gva + old_sz + tail_done;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
            const uint32_t page_rem = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
            const uint32_t skip = (tail_need - tail_done < page_rem) ? (tail_need - tail_done) : page_rem;
            std::memset(tail_dst + tail_done, 0, skip);
            tail_done += skip;
            continue;
        }
        const uint32_t take = (tail_need - tail_done < contig) ? (tail_need - tail_done) : static_cast<uint32_t>(contig);
        uint8_t* dp = tail_dst + tail_done;
        if (take >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu, take, dp, take,
                (take >= 262144u) ? pfor_ssbo : nullptr, (take >= 262144u) ? this : nullptr);
            if (rp != dp) std::memcpy(dp, rp, take);
        } else {
            std::memcpy(dp, fastmem_base + cpu, take);
        }
        tail_done += take;
    }
    if (tail_done < tail_need) {
        std::memset(tail_dst + tail_done, 0, tail_need - tail_done);
    }
    if (!use_staged_tail && tail_need > 0u) {
        ssbo_pool_.FlushCpuRangeNoFence(noff0 + old_sz, tail_need);
        flushed_gw_grow = true;
    }
    ssbo_copy_bytes_ += tail_done;

    ssbo_relocs_.push_back({old_hva, old_sz, nhva0, new_sz});
    for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
        if (p.host_off >= old_off && p.host_off < old_off + old_sz) {
            const size_t rel = p.host_off - old_off;
            p.host_off = noff0 + rel;
            p.entry_idx = eidx;
            p.word_idx = static_cast<uint32_t>(rel >> 2);
        }
    }

    // Transition/extend e's own shadow state BEFORE absorbing sub-entries so absorbed
    // shadow_words/gpu_words/shadow_flags merge cleanly into e's final representation.
    const bool was_large = e.UsesLargeShadow();
    const bool now_large = (new_sz > 524288u);
    RetireSsboVersion(e);
    e.host_va[0] = nhva0;
    e.host_off[0] = noff0;
    e.host_va[1] = 0;
    e.host_off[1] = 0;
    e.size = new_sz;
    e.gw_active_size = 0u;
    e.shrink_streak = 0u;
    e.pool_sz = npsz;
    e.active_slot = 0u;
    e.cached_vidx = UINT32_MAX;
    e.block_hashes.clear();

    if (now_large) {
        if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
        if (!was_large && !e.shadow_words.empty()) {
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            e.EnsureLargeShadowRange(0ull, old_nw * 4u, dst_base);
            for (uint32_t wi = 0u; wi < old_nw; ++wi) {
                auto* pg = e.large_shadow->FindPage(wi >> kSsboHashBlockShift);
                if (!pg) continue;
                const uint32_t lw = wi & (kLargeSsboPageWords - 1u);
                if (lw < pg->word_count) {
                    pg->shadow_words[lw] = e.shadow_words[wi];
                    pg->gpu_words[lw] = (wi < e.gpu_words.size()) ? e.gpu_words[wi] : e.shadow_words[wi];
                    pg->shadow_flags[lw] = (wi < e.shadow_flags.size()) ? e.shadow_flags[wi] : 0u;
                    pg->block_hash.valid = false;
                }
            }
        } else if (was_large && e.large_shadow && !e.large_shadow->pages.empty()) {
            // If old tail page was shorter than 1024 words, extend it with freshly copied tail bytes.
            const uint32_t old_tail_pg = (old_sz > 0u) ? ((old_sz - 1u) >> kLargeSsboPageShift) : 0u;
            if (auto* tpg = e.large_shadow->FindPage(old_tail_pg)) {
                const uint32_t new_total_w = new_sz / 4u;
                const uint32_t base_w = tpg->page_idx << kSsboHashBlockShift;
                const uint32_t rem = (new_total_w > base_w) ? (new_total_w - base_w) : 0u;
                const uint32_t target_wc = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
                if (target_wc > tpg->word_count) {
                    const uint32_t add_w = target_wc - tpg->word_count;
                    std::memcpy(tpg->shadow_words + tpg->word_count,
                                dst_base + static_cast<size_t>(base_w + tpg->word_count) * 4u,
                                static_cast<size_t>(add_w) * 4u);
                    std::memcpy(tpg->gpu_words + tpg->word_count, tpg->shadow_words + tpg->word_count,
                                static_cast<size_t>(add_w) * 4u);
                    std::memset(tpg->shadow_flags + tpg->word_count, 0, add_w);
                    tpg->word_count = target_wc;
                    tpg->block_hash.valid = false;
                }
            }
        }
        std::vector<uint32_t>().swap(e.shadow_words);
        std::vector<uint32_t>().swap(e.gpu_words);
        std::vector<uint8_t>().swap(e.shadow_flags);
        if (new_sz <= kLargeShadowFullRangeMaxBytes) {
            e.EnsureLargeShadowRange(0ull, new_sz, dst_base);
        } else {
            e.EnsureLargeShadowPage(0u, dst_base);
        }
        if (e.large_shadow) {
            e.large_shadow->ExtendInitPageHashes(was_large ? old_sz : 0u, new_sz, dst_base);
        }
    } else {
        if (!e.cpu_no_access || !e.shadow_words.empty()) {
            const uint32_t new_nw = new_sz / 4u;
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            if (new_nw != old_nw) {
                e.shadow_words.resize(new_nw);
                e.gpu_words.resize(new_nw);
                e.shadow_flags.resize(new_nw, 0u);
                if (new_nw > old_nw) {
                    if (use_staged_tail && old_nw == old_sz / 4u) {
                        std::memcpy(e.shadow_words.data() + old_nw, staged_tail.data(),
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    } else {
                        std::memcpy(e.shadow_words.data() + old_nw, dst_base + static_cast<size_t>(old_nw) * 4u,
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    }
                    std::memcpy(e.gpu_words.data() + old_nw, e.shadow_words.data() + old_nw,
                                static_cast<size_t>(new_nw - old_nw) * 4u);
                    e.last_presync_frame = 0u;
                }
            }
        } else if (defer_reloc || use_staged_tail) {
            e.last_presync_frame = cur_frame;
        }
    }
    if (defer_reloc_chained) {
        ChainDeferredGwRelocation(deferred_gw_growths_, eidx, old_off, noff0);
    } else if (in_place_chained) {
        if (use_staged_tail && !staged_tail.empty()) {
            auto& dst_tail = deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail;
            dst_tail.insert(dst_tail.end(), staged_tail.begin(), staged_tail.end());
        }
    } else if (defer_reloc || (in_place && prev_slot_active)) {
        deferred_gw_growths_.push_back(
            {eidx, old_off, noff0, old_sz, old_sz / 4u, defer_reloc, /*is_absorbed_copy=*/false,
             std::move(staged_tail)});
    }

    // Absorb any other GPU-written entries strictly inside (base_gva, base_gva + new_sz) so split-brain
    // overlapping ranges unify into a single coherent GPU buffer.
    uint32_t absorbed = 0;
    bool absorbed_unsynced = false;
    if (!isolated) {
        for (const uint32_t oidx : gpu_written_ssbo_indices_) {
            if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
            if ((o.guest_va - base_gva) + o.size > new_sz && o.size > 65536u) continue;
            const uint64_t rel_off = o.guest_va - base_gva;
            const uint32_t copy_len = (rel_off + o.size <= new_sz) ? o.size : static_cast<uint32_t>(new_sz - rel_off);
            if (o.last_presync_frame != cur_frame) absorbed_unsynced = true;
            if (defer_reloc && overlap_deferred) AdoptDeferredGwCopies(deferred_gw_growths_, oidx, eidx);
            if (o.guest_va >= base_gva + old_sz || o.last_gpu_write_frame >= e.last_gpu_write_frame) {
                if (defer_reloc) {
                    deferred_gw_growths_.push_back(
                        {eidx, o.host_off[0], noff0 + static_cast<size_t>(rel_off), copy_len, copy_len / 4u,
                         /*copy_old_prefix=*/true, /*is_absorbed_copy=*/true, {}});
                } else {
                    ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
                    std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                    ssbo_pool_.FlushCpuRangeNoFence(noff0 + static_cast<size_t>(rel_off), copy_len);
                    flushed_gw_grow = true;
                }
                AbsorbSsboShadowInto(e, rel_off, o, dst_base);
                if (now_large && e.large_shadow && !e.large_shadow->init_page_hashes.empty() && copy_len >= 4u) {
                    const uint32_t p0 = static_cast<uint32_t>(rel_off >> kLargeSsboPageShift);
                    const uint32_t p1 = static_cast<uint32_t>((rel_off + copy_len - 1ull) >> kLargeSsboPageShift);
                    const bool o_has_hashes = o.UsesLargeShadow() && o.large_shadow &&
                                              !o.large_shadow->init_page_hashes.empty() &&
                                              ((rel_off & (kLargeSsboPageBytes - 1ull)) == 0ull);
                    for (uint32_t p = p0; p <= p1 && p < e.large_shadow->init_page_hashes.size(); ++p) {
                        const uint32_t op = p - p0;
                        const uint32_t off_b = p << kLargeSsboPageShift;
                        const uint32_t rem = new_sz - off_b;
                        const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                        const bool full_o_page = o_has_hashes && op < o.large_shadow->init_page_hashes.size() &&
                                                 ((static_cast<uint64_t>(op) << kLargeSsboPageShift) + len_b <= copy_len);
                        if (full_o_page) {
                            e.large_shadow->init_page_hashes[p] = o.large_shadow->init_page_hashes[op];
                            if (p < e.large_shadow->page_gpu_hashes.size()) {
                                if (op < o.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[p] = o.large_shadow->page_gpu_hashes[op];
                                } else {
                                    e.large_shadow->page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(dst_base + off_b, len_b >> 2);
                                }
                            }
                        } else {
                            e.large_shadow->init_page_hashes[p] = HashLargeSsboPageBytes(dst_base + off_b, len_b);
                            if (p < e.large_shadow->page_gpu_hashes.size()) {
                                e.large_shadow->page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(dst_base + off_b, len_b >> 2);
                            }
                        }
                    }
                }
            }
            ssbo_relocs_.push_back({o.host_va[0], o.size, nhva0 + rel_off, static_cast<uint32_t>(new_sz - rel_off)});
            for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = noff0 + rel;
                    p.entry_idx = eidx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            for (auto& pc : pending_cb_splice_pieces_) {
                if (pc.entry_idx == oidx) {
                    pc.entry_idx = eidx;
                    pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            if (!o.xfb_only) e.xfb_only = false;
            e.cpu_read_tier |= o.cpu_read_tier;
            e.tex_alias_sync |= o.tex_alias_sync;
            e.feedback_osc_locked |= o.feedback_osc_locked;
            if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, new_sz);
                if (o_min < e.gpu_dirty_min_off) e.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                if (o_max > e.gpu_dirty_max_off) e.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
            }
            if (o.last_gpu_write_frame > e.last_gpu_write_frame) {
                e.last_gpu_write_frame = o.last_gpu_write_frame;
                e.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                e.first_gpu_write_pass = o.first_gpu_write_pass;
            } else if (o.last_gpu_write_frame == e.last_gpu_write_frame) {
                if (o.first_gpu_write_cs_idx < e.first_gpu_write_cs_idx) {
                    e.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                }
                if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                    (e.last_gpu_write_cs_idx == UINT32_MAX || o.last_gpu_write_cs_idx > e.last_gpu_write_cs_idx)) {
                    e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                }
                if (o.first_gpu_write_pass < e.first_gpu_write_pass) {
                    e.first_gpu_write_pass = o.first_gpu_write_pass;
                }
            }
            if (e.last_gpu_write_frame == cur_frame) {
                MarkGwWrittenThisFrame(eidx, cur_frame, e.first_gpu_write_pass);
            }
            RetireSsboVersion(o);
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
            ++absorbed;
        }
    }

    if (flushed_gw_grow) ssbo_pool_.FlushCpuFence();

    if (!in_place_any && old_psz > 0u) {
        retired_ssbo_slices_.push_back({old_off, old_psz, cur_frame});
        if (old_hva1 != 0) retired_ssbo_slices_.push_back({old_off1, old_psz, cur_frame});
    }

    if (absorbed > 0u) {
        if (absorbed_unsynced) e.last_presync_frame = 0u;
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
    }
    EvictContainedRoSsbos(base_gva, new_sz, nhva0, cur_frame, eidx);

    // The allocator may have evicted owners while reserving the new slice.
    if (isolated && !all_gw_ranges_dirty_ && pos < all_gw_ranges_.size() &&
        all_gw_ranges_[pos].entry_idx == eidx) {
        auto& r = all_gw_ranges_[pos];
        const uint64_t first_new_page = (r.end + 0xffffull) & ~0xffffull;
        r.hva = nhva0;
        r.end = r.prefix_max_end = base_gva + new_sz;
        r.xfb_only = e.xfb_only;
        all_gw_max_e_ = std::max(all_gw_max_e_, r.end);
        AddGwBloomPages(first_new_page, r.end);
        gpu_written_dirty_ = true;
        gpu_written_valid_until_ = 0u;
    } else {
        ReplaceGwOwners(eidx, absorbed, true);
    }
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    BumpSsboGwAddEpoch(ssbo_entries_[eidx].guest_va, ssbo_entries_[eidx].guest_va + ssbo_entries_[eidx].size);
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    ssbo_entries_[eidx].entry_gen = NextSsboEntryGen();
    static uint32_t s_grow_gw_logs = 0;
    storage_timing_.grows_ns += platform::NowNs() - grow_begin;
    // Newly grown or absorbed address ranges may hold brand-new CPU-read query headers (e.g.
    // 8-byte BLAS compacted sizes merged into a larger buffer): re-arm warmup strict-sync probes.
    ssbo_entries_[eidx].gw_drain_count = 0u;
    if (s_grow_gw_logs < 16u) {
        ++s_grow_gw_logs;
        platform::Log("ssbo_pool: grew gw gva=0x%llx %u->%u bytes (absorbed=%u)",
                      static_cast<unsigned long long>(base_gva), old_sz, new_sz, absorbed);
    }
    return true;
}

uint64_t ParallelRecorder::ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva,
                                                 uint32_t want_sz, bool is_written,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 uint32_t* out_sz, TranslateSpanFn translate_span,
                                                 bool defer_gw_sync, bool exact_size, bool is_xfb,
                                                 bool explicit_nvn, bool mark_clamped_ro,
                                                 uint32_t write_pass) {
    if (ssbo_gva < 0x100000ull || !fastmem_base || !translate_va) return 0ull;
    const uint32_t min_sz = (exact_size || explicit_nvn) ? 4u : 256u;
    if (want_sz < min_sz) want_sz = min_sz;
    const uint32_t max_ssbo_sz = is_written ? (64u * 1024u * 1024u) : (256u * 1024u * 1024u);
    if (want_sz > max_ssbo_sz) want_sz = max_ssbo_sz;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);

    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    auto copy_span_no_unpack = [&](uint8_t* dst_p, uint64_t cpu_off, uint32_t n) {
        if (n >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu_off, n, dst_p, n,
                (n >= 262144u) ? pfor_ssbo : nullptr, (n >= 262144u) ? this : nullptr);
            if (rp != dst_p) std::memcpy(dst_p, rp, n);
        } else {
            std::memcpy(dst_p, fastmem_base + cpu_off, n);
        }
    };
    auto copy_guest_pages = [&](uint8_t* dst, uint64_t gva, uint32_t sz,
                                bool skip_all_holes = false,
                                uint32_t* out_mapped = nullptr) -> uint32_t {
        constexpr uint32_t kRoMaxHoleRun = 256u * 1024u;
        uint32_t done = 0;
        uint32_t mapped = 0;
        uint32_t unmapped_run = 0;
        if (translate_span != nullptr) {
            while (done < sz) {
                uint64_t contig = 0;
                const uint64_t cpu = translate_span(gva + done, &contig, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t page_rem = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                    const uint32_t skip = (sz - done < page_rem) ? (sz - done) : page_rem;
                    if (!skip_all_holes && unmapped_run + skip > kRoMaxHoleRun) break;
                    std::memset(dst + done, 0, skip);
                    done += skip;
                    unmapped_run += skip;
                    continue;
                }
                unmapped_run = 0;
                const uint32_t take = (sz - done < contig) ? (sz - done) : static_cast<uint32_t>(contig);
                copy_span_no_unpack(dst + done, cpu, take);
                done += take;
                mapped += take;
            }
            if (out_mapped) *out_mapped = mapped;
            return done;
        }
        while (done < sz) {
            const uint64_t pg_gva = gva + done;
            const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(pg_gva & 0xFFFu);
            const uint32_t chunk0 = (sz - done < pg_rem) ? (sz - done) : pg_rem;
            const uint64_t run_cpu = translate_va(pg_gva, user);
            if (run_cpu < 0x100000ull || run_cpu >= 0x4000000000ull) {
                if (!skip_all_holes && unmapped_run + chunk0 > kRoMaxHoleRun) break;
                std::memset(dst + done, 0, chunk0);
                done += chunk0;
                unmapped_run += chunk0;
                continue;
            }
            unmapped_run = 0;
            uint32_t run_len = chunk0;
            while (done + run_len < sz) {
                const uint64_t next_gva = gva + done + run_len;
                const uint32_t rem = sz - done - run_len;
                const uint32_t nchunk = (rem < 0x1000u) ? rem : 0x1000u;
                const uint64_t next_cpu = translate_va(next_gva, user);
                if (next_cpu != run_cpu + run_len) break;
                run_len += nchunk;
            }
            copy_span_no_unpack(dst + done, run_cpu, run_len);
            done += run_len;
            mapped += run_len;
        }
        if (out_mapped) *out_mapped = mapped;
        return done;
    };

    const uint32_t fslot = cur_slot_ & 1u;
    auto refresh_ro_entry = [&](PersistentSsboEntry& e, size_t /*idx*/) {
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        if (e.host_va[1] == 0 && e.size < 2u * 1024u * 1024u && e.pool_sz > 0u) {
            const size_t phase = SsboPhaseForGuestVa(e.guest_va);
            uint64_t off1 = 0;
            if (ssbo_alloc_.Alloc(e.pool_sz, 256u, &off1)) {
                if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off1), e.pool_sz)) {
                    const size_t data_off1 = static_cast<size_t>(off1) + phase;
                    if (phase > 0u) std::memset(ssbo_pool_.MappedBase() + off1, 0, phase);
                    e.host_va[1] = ssbo_pool_.GpuBase() + data_off1;
                    e.host_off[1] = data_off1;
                    std::memcpy(ssbo_pool_.MappedBase() + data_off1, ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    ssbo_pool_.FlushCpuRange(static_cast<size_t>(off1), phase + e.size);
                    e.last_upload_frame[1] = e.last_upload_frame[0];
                } else {
                    ssbo_alloc_.Free(off1, e.pool_sz);
                }
            }
        }
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
        const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
        const bool use_dp = HasDirtyPageTracking() &&
                            (e.last_checked_frame != 0u) &&
                            (e.last_checked_frame + dp_win >= cur_frame) &&
                            (e.last_upload_frame[cur_s] != 0u);
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
        uint8_t* next_ptr = pool_base + e.host_off[next_s];
        // Bounded COW for small single-buffered RO SSBOs (<= 256 KiB) when prev_slot is in flight.
        // Larger single-buffered RO SSBOs use parallel dirty-page StageSsboDelta to avoid multi-MiB
        // single-threaded memcpy stalls and full-frame ssbo_relocs_ scans on render_thread.
        bool cow_direct = false;
        if (!dbl && e.pool_sz > 0u && e.pool_sz <= 262144u &&
            !PollSlotFence(fslot ^ 1u) && e.last_used_frame + 1u >= cur_frame) {
            uint64_t check_contig = 0ull;
            const uint64_t check_cpu = translate_span ? translate_span(e.guest_va, &check_contig, user)
                                                      : translate_va(e.guest_va, user);
            const bool likely_dirty =
                (check_cpu >= 0x100000ull && check_cpu < 0x4000000000ull) &&
                (!use_dp || IsDirtyPageRange(check_cpu, std::min<uint64_t>(e.size, check_contig ? check_contig : e.size)));
            if (likely_dirty) {
                const BackingKey bkey{check_cpu, static_cast<uint32_t>(cur_tlb_epoch_), e.size,
                                      translate_span != nullptr && check_contig < e.size};
                const size_t phase = SsboPhaseForGuestVa(e.guest_va);
                const size_t cur_base_off = e.host_off[cur_s] & ~size_t{255};
                const uint32_t vidx = mem_versions_.RegisterOrUpdate(
                    e.guest_va, e.size, bkey, cur_base_off, e.pool_sz, VisibilityClass::GpuOnly);
                uint64_t cow_off = 0ull;
                if (vidx != UINT32_MAX && ssbo_alloc_.Alloc(e.pool_sz, 256u, &cow_off)) {
                    if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(cow_off), e.pool_sz) &&
                        mem_versions_.TryReserveCow(vidx, cur_base_off, e.pool_sz,
                                                    cow_off, e.pool_sz, fslot ^ 1u, slot_gen_[fslot ^ 1u])) {
                        const size_t cow_data_off = static_cast<size_t>(cow_off) + phase;
                        if (phase > 0u) std::memset(pool_base + cow_off, 0, phase);
                        const uint64_t old_hva = e.host_va[cur_s];
                        const uint64_t new_hva = ssbo_pool_.GpuBase() + cow_data_off;
                        std::memcpy(pool_base + cow_data_off, cur_ptr, e.size);
                        ssbo_pool_.FlushCpuRange(static_cast<size_t>(cow_off), phase + e.size);
                        e.host_off[cur_s] = cow_data_off;
                        e.host_va[cur_s] = new_hva;
                        cur_ptr = pool_base + cow_data_off;
                        next_ptr = pool_base + cow_data_off;
                        ssbo_relocs_.push_back({old_hva, e.size, new_hva, e.size});
                        cow_direct = true;
                    } else {
                        ssbo_alloc_.Free(cow_off, e.pool_sz);
                    }
                }
            }
        }
        uint32_t copied_b = 0;
        uint32_t done = 0;
        const uint64_t tlb_ep = cur_tlb_epoch_;
        while (done < e.size) {
            uint64_t contig = 0;
            uint64_t cpu = 0;
            if (done == 0u && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep) {
                cpu = e.cached_cpu_va;
                contig = e.cached_contig;
            } else if (translate_span != nullptr) {
                cpu = translate_span(e.guest_va + done, &contig, user);
                if (done == 0u && tlb_ep != 0ull) {
                    e.cached_cpu_va = cpu;
                    e.cached_contig = contig;
                    e.cached_tlb_epoch = tlb_ep;
                }
            } else {
                cpu = translate_va(e.guest_va + done, user);
                contig = 0x1000u - static_cast<uint32_t>((e.guest_va + done) & 0xFFFu);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                done += step;
                continue;
            }
            const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
            if (use_dp && !IsDirtyPageRange(cpu, take)) {
                done += take;
                continue;
            }
            if (!use_dp && take >= 262144u) {
                constexpr uint32_t kParChunk = 65536u;
                const uint32_t nchunks = (take + kParChunk - 1u) / kParChunk;
                struct RoRefCtx {
                    ParallelRecorder* self;
                    const uint8_t* fastmem;
                    const uint8_t* cur_ptr;
                    uint8_t* next_ptr;
                    size_t host_off_cur;
                    uint64_t cpu;
                    uint32_t done;
                    uint32_t take;
                    bool dbl;
                    bool cow_direct;
                    bool force_copy;
                    std::atomic<uint32_t> copied{0};
                } rctx{this, fastmem_base, cur_ptr, next_ptr, e.host_off[cur_s], cpu, done, take, dbl, cow_direct,
                       (e.last_upload_frame[cur_s] == 0u), {0}};
                RunParallelFor(
                    nchunks,
                    [](uint32_t c0, uint32_t c1, uint32_t wid, void* u) {
                        auto* rc = static_cast<RoRefCtx*>(u);
                        const uint32_t widx = wid & (kMaxWorkers - 1u);
                        uint32_t local_cp = 0;
                        for (uint32_t ci = c0; ci < c1; ++ci) {
                            const uint32_t off0 = ci * kParChunk;
                            const uint32_t off1 = (off0 + kParChunk < rc->take) ? (off0 + kParChunk) : rc->take;
                            uint32_t off = off0;
                            while (off < off1) {
                                const uint64_t caddr = rc->cpu + off;
                                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                                const uint32_t pg = (off1 - off < pg_rem) ? (off1 - off) : pg_rem;
                                if (rc->force_copy ||
                                    std::memcmp(rc->cur_ptr + rc->done + off, rc->fastmem + caddr, pg) != 0) {
                                    if (rc->cow_direct) {
                                        std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                        rc->self->ssbo_pool_.FlushCpuRangeNoFence(
                                            static_cast<size_t>(rc->next_ptr - rc->self->ssbo_pool_.MappedBase()) + rc->done + off, pg);
                                    } else {
                                        if (rc->dbl) {
                                            std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                            rc->self->ssbo_pool_.FlushCpuRangeNoFence(
                                                static_cast<size_t>(rc->next_ptr - rc->self->ssbo_pool_.MappedBase()) + rc->done + off, pg);
                                        }
                                        rc->self->StageSsboDelta(widx, rc->host_off_cur + rc->done + off,
                                                                 rc->fastmem + caddr, pg);
                                    }
                                    local_cp += pg;
                                }
                                off += pg;
                            }
                        }
                        if (local_cp) { rc->self->ssbo_pool_.FlushCpuFence(); rc->copied.fetch_add(local_cp, std::memory_order_relaxed); }
                    },
                    &rctx);
                copied_b += rctx.copied.load(std::memory_order_relaxed);
                done += take;
                continue;
            }
            uint32_t off = 0;
            while (off < take) {
                const uint64_t caddr = cpu + off;
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                if (use_dp && !IsDirtyPage(caddr)) {
                    const uint32_t dp_rem = cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                    const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                    off += (skip < take - off) ? skip : (take - off);
                    continue;
                }
                if (e.last_upload_frame[cur_s] == 0u ||
                    std::memcmp(cur_ptr + done + off, fastmem_base + caddr, pg) != 0) {
                    if (cow_direct) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                    } else if (dbl) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    } else {
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    }
                    copied_b += pg;
                }
                off += pg;
            }
            done += take;
        }
        if (copied_b > 0u) {
            if (cow_direct || dbl) ssbo_pool_.FlushCpuFence();
            ssbo_copy_bytes_ += copied_b;
            e.active_slot = static_cast<uint8_t>(next_s);
            e.last_upload_frame[next_s] = cur_frame;
            if (dbl) e.last_upload_frame[cur_s] = cur_frame;
            e.clean_streak = 0;
        } else {
            ssbo_skip_bytes_ += e.size;
            if (e.clean_streak < 1000u) ++e.clean_streak;
        }
        e.last_checked_frame = cur_frame;
    };

    if (ssbo_hash_.empty()) ssbo_hash_.assign(kSsboCacheBuckets, -1);
    uint64_t h = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = ssbo_hash_[slot];
        if (idx < 0) break;
        auto& e = ssbo_entries_[static_cast<size_t>(idx)];
        if (e.guest_va == ssbo_gva) {
            e.last_used_frame = cur_frame;
            if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                gpu_written_dirty_ = true;
            }
            bool ro_overlaps_inner_gw = false;
            if (!is_written && !e.gpu_written && !gpu_written_ssbo_indices_.empty()) {
                const uint32_t chk_want = (!exact_size && want_sz > 4u * 1024u * 1024u)
                                              ? (4u * 1024u * 1024u) : want_sz;
                const uint32_t ro_chk_sz = (chk_want > e.size) ? chk_want : e.size;
                RefreshAllGwRanges();
                if (OverlapsAllGwRanges(ssbo_gva, ro_chk_sz)) {
                    size_t lo = 0, hi = all_gw_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                        else hi = mid;
                    }
                    // A cached reader may start inside a newer writer and end
                    // beyond it. Let the covering owner below grow over its tail.
                    if (lo != 0u && all_gw_ranges_[lo - 1u].prefix_max_end > ssbo_gva) break;
                    for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                        const auto& r = all_gw_ranges_[ri];
                        if (r.gva >= ssbo_gva + ro_chk_sz) break;
                        const auto& o = ssbo_entries_[r.entry_idx];
                        if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                        if ((o.guest_va - ssbo_gva) + o.size <= max_ssbo_sz) {
                            ro_overlaps_inner_gw = true;
                            break;
                        }
                    }
                }
            }
            if ((is_written || ro_overlaps_inner_gw) && !e.gpu_written) {
                const uint32_t uidx = static_cast<uint32_t>(idx);
                const uint32_t orig_ro_sz = e.size;
                const uint32_t eff_want = (ro_overlaps_inner_gw && !exact_size && want_sz > 4u * 1024u * 1024u)
                                              ? (4u * 1024u * 1024u) : want_sz;
                const uint32_t need_sz = (eff_want > orig_ro_sz) ? eff_want : orig_ro_sz;
                // First check if an earlier GPU-written owner already covers ssbo_gva; if so,
                // unify into that owner instead of creating a duplicate overlapping GW entry.
                if (!gpu_written_ssbo_indices_.empty()) {
                    RefreshAllGwRanges();
                    if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
                        AllGwBloomMayContainPoint(ssbo_gva)) {
                        size_t lo = 0, hi = all_gw_ranges_.size();
                        while (lo < hi) {
                            const size_t mid = (lo + hi) >> 1;
                            if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                            else hi = mid;
                        }
                        for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                            const auto& r = all_gw_ranges_[ri];
                            if (r.gva >= ssbo_gva) break;
                            if (ssbo_gva >= r.end) continue;
                            const uint32_t oidx = r.entry_idx;
                            if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                            auto& owner = ssbo_entries_[oidx];
                            if (!owner.gpu_written || owner.host_va[0] == 0) continue;
                            const uint64_t off = ssbo_gva - owner.guest_va;
                            const uint64_t req_end = off + need_sz;
                            if (req_end > owner.size && req_end <= max_ssbo_sz) {
                                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                                    oidx, static_cast<uint32_t>(req_end), exact_size, translate_span, user);
                                GrowGpuWrittenSsbo(oidx, grow_sz, cur_frame,
                                                   fastmem_base, translate_va, user, translate_span);
                            }
                            auto& owner2 = ssbo_entries_[oidx];
                            if (owner2.gpu_written && owner2.host_va[0] != 0 &&
                                ssbo_gva >= owner2.guest_va &&
                                (ssbo_gva - owner2.guest_va) + want_sz <= owner2.size) {
                                const uint64_t off2 = ssbo_gva - owner2.guest_va;
                                const uint32_t avail2 = static_cast<uint32_t>(owner2.size - off2);
                                // Retire the old RO entry if GrowGpuWrittenSsbo did not already evict it.
                                if (uidx < ssbo_entries_.size() && ssbo_entries_[uidx].guest_va == ssbo_gva &&
                                    !ssbo_entries_[uidx].gpu_written) {
                                    auto& ro = ssbo_entries_[uidx];
                                    ssbo_relocs_.push_back({ro.host_va[0], ro.size, owner2.host_va[0] + off2, avail2});
                                    if (ro.host_va[1] != 0) {
                                        ssbo_relocs_.push_back({ro.host_va[1], ro.size, owner2.host_va[0] + off2, avail2});
                                    }
                                    if (ro.pool_sz > 0u) {
                                        retired_ssbo_slices_.push_back({ro.host_off[0], ro.pool_sz, cur_frame});
                                        if (ro.host_va[1] != 0) retired_ssbo_slices_.push_back({ro.host_off[1], ro.pool_sz, cur_frame});
                                    }
                                    RetireSsboVersion(ro);
                                    ro = {};
                                    free_ssbo_entry_slots_.push_back(uidx);
                                    size_t rw = 0;
                                    for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].in_active_ro) {
                                            ro_ssbo_indices_[rw++] = ri2;
                                        }
                                    }
                                    ro_ssbo_indices_.resize(rw);
                                    size_t lw = 0;
                                    for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = large_ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].size >= 4u * 1024u * 1024u) {
                                            large_ro_ssbo_indices_[lw++] = ri2;
                                        }
                                    }
                                    large_ro_ssbo_indices_.resize(lw);
                                    RebuildSsboHash();
                                    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                                    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
                                    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                                }
                                if (owner2.last_gpu_write_frame != cur_frame) {
                                    owner2.first_gpu_write_cs_idx = UINT32_MAX;
                                    owner2.first_gpu_write_pass = UINT32_MAX;
                                }
                                owner2.last_gpu_write_cs_idx = UINT32_MAX;
                                owner2.last_used_frame = cur_frame;
                                MarkGwWrittenThisFrame(oidx, cur_frame, write_pass);
                                if (owner2.UsesLargeShadow()) {
                                    const uint8_t* pbase = ssbo_pool_.MappedBase() + owner2.host_off[0];
                                    if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                        owner2.EnsureLargeShadowRange(off2, (want_sz < avail2) ? want_sz : avail2, pbase);
                                    } else {
                                        owner2.EnsureLargeShadowPage(static_cast<uint32_t>(off2 >> kLargeSsboPageShift), pbase);
                                    }
                                }
                                if (!defer_gw_sync) {
                                    SyncGpuWrittenEntry(oidx, fastmem_base, translate_va, user, translate_span);
                                }
                                if (out_sz) *out_sz = avail2;
                                return owner2.host_va[0] + off2;
                            }
                            break;
                        }
                    }
                }
                // Preserve latest CPU-uploaded data when promoting a read-only SSBO from slot 1 to slot 0
                // without stalling the overlapped prev_slot fence: swap the active slice into slot 0 and
                // retire the unused slice for reclamation after in-flight GPU work completes.
                if (e.host_va[1] != 0 && e.host_va[0] != 0) {
                    if (e.active_slot != 0u) {
                        std::swap(e.host_va[0], e.host_va[1]);
                        std::swap(e.host_off[0], e.host_off[1]);
                    }
                    if (e.pool_sz > 0u) {
                        retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    e.host_va[1] = 0;
                    e.host_off[1] = 0;
                    e.active_slot = 0u;
                    e.entry_gen = NextSsboEntryGen();
                }
                e.gpu_written = true;
                e.xfb_only = is_written ? is_xfb : true;
                e.in_active_ro = false;
                e.block_hashes.clear();
                gpu_written_ssbo_indices_.push_back(uidx);
                if (e.UsesLargeShadow()) {
                    std::vector<uint32_t>().swap(e.shadow_words);
                    std::vector<uint32_t>().swap(e.gpu_words);
                    std::vector<uint8_t>().swap(e.shadow_flags);
                    if (e.size <= kLargeShadowFullRangeMaxBytes) {
                        e.EnsureLargeShadowRange(0ull, e.size, ssbo_pool_.MappedBase() + e.host_off[0]);
                    } else {
                        e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
                    }
                    if (e.large_shadow) {
                        e.large_shadow->InitPageHashes(ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    }
                } else if (e.shadow_words.empty() && e.size >= 4u) {
                    const uint32_t nw = e.size / 4u;
                    e.shadow_words.resize(nw);
                    std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                    e.gpu_words = e.shadow_words;
                    e.shadow_flags.assign(nw, 0u);
                }
                // Find any existing GW entries overlapped by this promoted entry and absorb them so
                // split-brain overlapping GW entries never coexist.
                uint32_t promo_target_sz = (need_sz > e.size) ? need_sz : e.size;
                bool has_inner_gw = false;
                for (;;) {
                    uint32_t prev_sz = promo_target_sz;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + promo_target_sz) continue;
                        has_inner_gw = true;
                        const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                        if (req > promo_target_sz && req <= max_ssbo_sz) {
                            promo_target_sz = static_cast<uint32_t>(req);
                        }
                    }
                    if (promo_target_sz == prev_sz) break;
                }
                if (promo_target_sz > e.size) {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    }
                    const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                        uidx, promo_target_sz, exact_size || has_inner_gw, translate_span, user);
                    GrowGpuWrittenSsbo(uidx, grow_sz, cur_frame,
                                       fastmem_base, translate_va, user, translate_span);
                } else if (has_inner_gw) {
                    bool inner_prev_slot = false;
                    bool inner_deferred = false;
                    for (const auto& dg : deferred_gw_growths_) {
                        if (dg.entry_idx == uidx) { inner_deferred = true; break; }
                    }
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + ssbo_entries_[uidx].size) continue;
                        if (!inner_deferred) {
                            for (const auto& dg : deferred_gw_growths_) {
                                if (dg.entry_idx == oidx) { inner_deferred = true; break; }
                            }
                        }
                        if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                            (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                            (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                            inner_prev_slot = true;
                        }
                    }
                    const uint32_t prev_slot = cur_slot_ ^ 1u;
                    if ((inner_prev_slot || inner_deferred) &&
                        (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                        ++prof_ssbo_fence_waits_[1];
                        CompleteSlotFence(prev_slot);
                        DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                           cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                           /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                           /*priority_only=*/false,
                                                           /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
                    }
                    if (!deferred_gw_growths_.empty() &&
                        !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                        CommitDeferredGwGrowths();
                    }
                    uint8_t* pool_base = ssbo_pool_.MappedBase();
                    auto& pe = ssbo_entries_[uidx];
                    uint8_t* dst_base = pool_base + pe.host_off[0];
                    uint32_t absorbed_p = 0u;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + pe.size) continue;
                        const uint64_t rel_off = o.guest_va - ssbo_gva;
                        const uint32_t copy_len = (rel_off + o.size <= pe.size)
                            ? o.size : static_cast<uint32_t>(pe.size - rel_off);
                        ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
                        std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                        ssbo_pool_.FlushCpuRangeNoFence(pe.host_off[0] + static_cast<size_t>(rel_off), copy_len);
                        AbsorbSsboShadowInto(pe, rel_off, o, dst_base);
                        ssbo_relocs_.push_back({o.host_va[0], o.size, pe.host_va[0] + rel_off,
                                                static_cast<uint32_t>(pe.size - rel_off)});
                        for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                            if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                                const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                                p.host_off = pe.host_off[0] + rel;
                                p.entry_idx = uidx;
                                p.word_idx = static_cast<uint32_t>(rel >> 2);
                            }
                        }
                        for (auto& pc : pending_cb_splice_pieces_) {
                            if (pc.entry_idx == oidx) {
                                pc.entry_idx = uidx;
                                pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                            }
                        }
                        if (o.pool_sz > 0u) {
                            retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                            if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
                        }
                        if (!o.xfb_only) pe.xfb_only = false;
                        pe.cpu_read_tier |= o.cpu_read_tier;
                        pe.tex_alias_sync |= o.tex_alias_sync;
                        pe.feedback_osc_locked |= o.feedback_osc_locked;
                        // Re-arm warmup strict-sync probes on promoted/absorbed address ranges.
                        pe.gw_drain_count = 0u;
                        if (o.last_presync_frame != cur_frame) pe.last_presync_frame = 0u;
                        if (o.last_rb_enqueued_frame > pe.last_rb_enqueued_frame) pe.last_rb_enqueued_frame = o.last_rb_enqueued_frame;
                        if (o.prev_rb_enqueued_frame > pe.prev_rb_enqueued_frame) pe.prev_rb_enqueued_frame = o.prev_rb_enqueued_frame;
                        if (o.last_dma_copy_rb_frame > pe.last_dma_copy_rb_frame) pe.last_dma_copy_rb_frame = o.last_dma_copy_rb_frame;
                        pe.dma_rb_pending_slots |= o.dma_rb_pending_slots;
                        if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                            const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                            const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, pe.size);
                            if (o_min < pe.gpu_dirty_min_off) pe.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                            if (o_max > pe.gpu_dirty_max_off) pe.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
                        }
                        if (o.last_gpu_write_frame > pe.last_gpu_write_frame) {
                            pe.last_gpu_write_frame = o.last_gpu_write_frame;
                            pe.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                            pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                            pe.first_gpu_write_pass = o.first_gpu_write_pass;
                        } else if (o.last_gpu_write_frame == pe.last_gpu_write_frame) {
                            if (o.first_gpu_write_cs_idx < pe.first_gpu_write_cs_idx) {
                                pe.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                            }
                            if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                                (pe.last_gpu_write_cs_idx == UINT32_MAX ||
                                 o.last_gpu_write_cs_idx > pe.last_gpu_write_cs_idx)) {
                                pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                            }
                            if (o.first_gpu_write_pass < pe.first_gpu_write_pass) {
                                pe.first_gpu_write_pass = o.first_gpu_write_pass;
                            }
                        }
                        if (pe.last_gpu_write_frame == cur_frame) {
                            MarkGwWrittenThisFrame(uidx, cur_frame, pe.first_gpu_write_pass);
                        }
                        RetireSsboVersion(o);
                        o = {};
                        free_ssbo_entry_slots_.push_back(oidx);
                        ++absorbed_p;
                    }
                    if (absorbed_p > 0u) {
                        ssbo_pool_.FlushCpuFence();
                        size_t w = 0;
                        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                            const uint32_t gi = gpu_written_ssbo_indices_[i];
                            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                                ssbo_entries_[gi].gpu_written) {
                                gpu_written_ssbo_indices_[w++] = gi;
                            }
                        }
                        gpu_written_ssbo_indices_.resize(w);
                        RebuildSsboHash();
                        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                    }
                    MarkGpuWrittenDirty();
                    BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + pe.size);
                    EvictContainedRoSsbos(ssbo_gva, pe.size, pe.host_va[0], cur_frame, uidx);
                } else {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    } else {
                        MarkGpuWrittenDirty();
                    }
                    BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + e.size);
                    EvictContainedRoSsbos(ssbo_gva, e.size, e.host_va[0], cur_frame, uidx);
                }
            }
            if (!e.gpu_written && !e.in_active_ro) {
                e.in_active_ro = true;
                ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
                MarkRoSsboRangesDirty();
            }
            if (!e.gpu_written && mark_clamped_ro) {
                e.clamped_ro = true;
            }
            if (e.gpu_written && want_sz > e.size &&
                (is_written || want_sz <= 32u * 1024u * 1024u)) {
                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                    static_cast<uint32_t>(idx), want_sz, exact_size, translate_span, user);
                GrowGpuWrittenSsbo(static_cast<uint32_t>(idx), grow_sz, cur_frame,
                                   fastmem_base, translate_va, user, translate_span);
            }
            if (e.gpu_written && e.UsesLargeShadow()) {
                const uint32_t chk_sz = (want_sz < e.size) ? want_sz : e.size;
                bool any_created = false;
                if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                    if (!e.large_shadow || !e.large_shadow->HasRange(0ull, chk_sz, e.size)) {
                        any_created = EnsureLargeShadowRangeSafe(
                            static_cast<uint32_t>(idx), 0ull, chk_sz, cur_frame,
                            fastmem_base, translate_va, user, translate_span);
                    }
                } else if (!e.large_shadow || !e.large_shadow->FindPage(0u)) {
                    any_created = EnsureLargeShadowPageSafe(
                        static_cast<uint32_t>(idx), 0u, cur_frame,
                        fastmem_base, translate_va, user, translate_span);
                }
                const bool need_init_sync = any_created && e.large_shadow && e.large_shadow->has_pending_init_sync;
                if (((!is_written && any_created && chk_sz <= 65536u && e.last_presync_frame != cur_frame) ||
                     (need_init_sync && e.last_presync_frame == cur_frame))) {
                    SyncLargeShadowSubRange(static_cast<uint32_t>(idx), 0ull, chk_sz,
                                            fastmem_base, translate_va, user,
                                            translate_span, cur_frame);
                }
            }
            if (is_written && e.gpu_written) {
                if (!is_xfb && e.xfb_only) {
                    e.xfb_only = false;
                    MarkGpuWrittenDirty();
                }
                if (e.last_gpu_write_frame != cur_frame) {
                    e.first_gpu_write_cs_idx = UINT32_MAX;
                    e.first_gpu_write_pass = UINT32_MAX;
                }
                e.last_gpu_write_cs_idx = UINT32_MAX;
                MarkGwWrittenThisFrame(static_cast<uint32_t>(idx), cur_frame, write_pass);
                if (!defer_gw_sync) {
                    SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
                }
            } else if (e.gpu_written && !defer_gw_sync && e.last_presync_frame != cur_frame) {
                SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
            }
            const bool grow_dbl = (want_sz < 2u * 1024u * 1024u);
            if (!e.gpu_written && want_sz > e.size) {
                const bool grow_top = (want_sz >= 32u * 1024u * 1024u);
                void* ncpu0 = nullptr; uint64_t nhva0 = 0; size_t noff0 = 0; uint32_t npsz = 0;
                void* ncpu1 = nullptr; uint64_t nhva1 = 0; size_t noff1 = 0; uint32_t npsz1 = 0;
                const bool ok0 = AllocSsboSlice(want_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, grow_top, e.guest_va);
                const bool ok1 = ok0 && (!grow_dbl || AllocSsboSlice(want_sz, cur_frame, &ncpu1, &nhva1, &noff1, &npsz1, false, e.guest_va));
                if (ok0 && ok1) {
                    if (e.pool_sz > 0u) {
                        if (e.host_va[0] != 0) retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
                        if (e.host_va[1] != 0) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    const uint32_t gslot = grow_dbl ? fslot : 0u;
                    void* dst_cpu = (gslot == 0u) ? ncpu0 : ncpu1;
                    uint32_t grow_mapped = 0u;
                    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(dst_cpu), ssbo_gva, want_sz,
                                                             /*skip_all_holes=*/false, &grow_mapped);
                    if (copied < want_sz) {
                        std::memset(static_cast<uint8_t*>(dst_cpu) + copied, 0, want_sz - copied);
                    }
                    if (grow_dbl) {
                        std::memcpy(gslot == 0u ? ncpu1 : ncpu0, dst_cpu, want_sz);
                        ssbo_pool_.FlushCpuRangeNoFence(gslot == 0u ? noff1 : noff0, want_sz);
                    }
                    ssbo_pool_.FlushCpuRangeNoFence(gslot == 0u ? noff0 : noff1, want_sz);
                    ssbo_pool_.FlushCpuFence();
                    ssbo_copy_bytes_ += grow_mapped;
                    e.host_va[0] = nhva0; e.host_off[0] = noff0;
                    if (grow_dbl) {
                        e.host_va[1] = nhva1; e.host_off[1] = noff1;
                    } else {
                        e.host_va[1] = 0; e.host_off[1] = 0;
                    }
                    const uint32_t prev_sz = e.size;
                    RetireSsboVersion(e);
                    e.size = want_sz;
                    e.gw_active_size = 0u;
                    e.shrink_streak = 0u;
                    e.pool_sz = npsz;
                    if (prev_sz < 4u * 1024u * 1024u && want_sz >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
                    }
                    e.active_slot = static_cast<uint8_t>(gslot);
                    e.last_upload_frame[gslot] = cur_frame;
                    e.last_upload_frame[gslot ^ 1u] = grow_dbl ? cur_frame : 0u;
                    e.clean_streak = 0;
                    e.last_checked_frame = cur_frame;
                } else if (ok0 && !ok1) {
                    FreeSsboSlice(noff0, npsz);
                }
            } else if (!e.gpu_written && e.last_checked_frame != cur_frame) {
                refresh_ro_entry(e, static_cast<size_t>(idx));
            }
            const uint32_t ret_s = e.gpu_written ? 0u : ((e.host_va[e.active_slot] != 0) ? e.active_slot : 0u);
            if (out_sz) *out_sz = e.size;
            return e.host_va[ret_s];
        }
        slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
    }

    // Sub-range aliasing for GPU-written SSBOs: when multiple bindings address nearby offsets inside
    // the same GPU-written buffer (e.g. indirect-args table at +0x00, +0xC0, +0x100, +0x140 with
    // unsized default 64 KiB), alias into the covering GPU-written slot so writers & readers stay coherent.
    // Keep adjacent non-overlapping ranges independent.
    if (!gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayContainPoint(ssbo_gva)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            // Only an unsized pointer may use the available prefix of the default
            // 64 KiB probe. An explicit view needs its full range, including the tail.
            const bool default_probe = !exact_size && !explicit_nvn && want_sz == 65536u;
            size_t best_fit_ri = SIZE_MAX;
            uint64_t best_fit_span = UINT64_MAX;
            size_t best_grow_ri = SIZE_MAX;
            uint64_t best_grow_span = UINT64_MAX;
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva > ssbo_gva) break;
                if (ssbo_gva >= r.end) continue;
                const uint32_t gidx = r.entry_idx;
                const auto& e = ssbo_entries_[gidx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    const uint64_t span_sz = e.size;
                    if (avail >= want_sz || (default_probe && off < 4096u && avail >= 256u)) {
                        if (span_sz < best_fit_span ||
                            (span_sz == best_fit_span && e.guest_va == ssbo_gva &&
                             best_fit_ri != SIZE_MAX && ssbo_entries_[all_gw_ranges_[best_fit_ri].entry_idx].guest_va != ssbo_gva)) {
                            best_fit_span = span_sz;
                            best_fit_ri = ri;
                        }
                    } else if (span_sz < best_grow_span) {
                        best_grow_span = span_sz;
                        best_grow_ri = ri;
                    }
                }
            }
            const size_t chosen_ri = (best_fit_ri != SIZE_MAX) ? best_fit_ri : best_grow_ri;
            for (size_t ri = chosen_ri; ri < all_gw_ranges_.size(); ++ri) {
                if (ri != chosen_ri) break;
                const auto& r = all_gw_ranges_[ri];
                const uint32_t gidx = r.entry_idx;
                auto& e = ssbo_entries_[gidx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    if (avail >= want_sz || (default_probe && off < 4096u && avail >= 256u)) {
                        e.last_used_frame = cur_frame;
                        if (!e.in_gw_range && e.size < 4096u) {
                            gpu_written_dirty_ = true;
                        }
                        if (e.UsesLargeShadow()) {
                            bool any_created = false;
                            const uint32_t chk_sz = (want_sz < avail) ? want_sz : avail;
                            if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                any_created = EnsureLargeShadowRangeSafe(
                                    gidx, off, chk_sz, cur_frame, fastmem_base, translate_va, user, translate_span);
                            } else {
                                any_created = EnsureLargeShadowPageSafe(
                                    gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                    fastmem_base, translate_va, user, translate_span);
                            }
                            const bool need_init_sync =
                                any_created && e.large_shadow && e.large_shadow->has_pending_init_sync;
                            if ((!is_written && any_created && chk_sz <= 65536u && e.last_presync_frame != cur_frame) ||
                                (need_init_sync && e.last_presync_frame == cur_frame)) {
                                SyncLargeShadowSubRange(gidx, off, chk_sz, fastmem_base, translate_va, user,
                                                        translate_span, cur_frame);
                            }
                        }
                        if (is_written) {
                            if (!is_xfb && e.xfb_only) {
                                e.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (e.last_gpu_write_frame != cur_frame) {
                                e.first_gpu_write_cs_idx = UINT32_MAX;
                                e.last_gpu_write_cs_idx = UINT32_MAX;
                                e.first_gpu_write_pass = UINT32_MAX;
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame, write_pass);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                        } else if (!defer_gw_sync && e.last_presync_frame != cur_frame) {
                            SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                        }
                        if (out_sz) *out_sz = avail;
                        return e.host_va[0] + off;
                    }
                    // A straddling writer would split the previous owner, forcing
                    // repeated relocation and readback on subsequent wider views.
                    // Grow with geometric headroom (capped by kMaxShadow, next GW neighbor,
                    // and mapped contiguous guest span) so incremental appends relocate O(log N) times,
                    // while still allowing growth up to max_ssbo_sz to avoid split-brain duplicates.
                    const uint64_t grow_limit = static_cast<uint64_t>(max_ssbo_sz);
                    if (is_written && off + want_sz <= grow_limit) {
                        const uint32_t min_need = static_cast<uint32_t>(off) + want_sz;
                        uint32_t target_sz = min_need;
                        if (!exact_size && min_need < StorageSpan::kMaxShadow) {
                            uint32_t geo = (e.size < 2048u) ? 4096u : (e.size * 2u);
                            if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
                            if (geo > target_sz) {
                                uint32_t cap = geo;
                                if (ri + 1u < all_gw_ranges_.size() && all_gw_ranges_[ri + 1u].gva > e.guest_va) {
                                    const uint64_t gap = all_gw_ranges_[ri + 1u].gva - e.guest_va;
                                    if (gap < cap) cap = static_cast<uint32_t>(gap);
                                }
                                if (cap > target_sz && translate_span != nullptr) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(e.guest_va, &cg, user);
                                    if (cva >= 0x100000ull && cva < 0x4000000000ull && cg < cap) {
                                        cap = static_cast<uint32_t>(cg);
                                    }
                                }
                                if (cap > target_sz) target_sz = cap;
                            }
                        }
                        uint32_t grow_sz = target_sz;
                        StorageSpan joined{e.guest_va, target_sz};
                        if (ExpandStorageSpanFast(joined)) {
                            grow_sz = joined.bytes;
                        }
                        if (GrowGpuWrittenSsbo(gidx, grow_sz, cur_frame, fastmem_base,
                                               translate_va, user, translate_span)) {
                            auto& owner = ssbo_entries_[gidx];
                            if (!is_xfb && owner.xfb_only) {
                                owner.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (owner.last_gpu_write_frame != cur_frame) {
                                owner.first_gpu_write_cs_idx = UINT32_MAX;
                                owner.last_gpu_write_cs_idx = UINT32_MAX;
                                owner.first_gpu_write_pass = UINT32_MAX;
                            }
                            owner.last_used_frame = cur_frame;
                            if (owner.UsesLargeShadow()) {
                                const uint32_t avail_g = static_cast<uint32_t>(owner.size - off);
                                const uint32_t chk_sz = (want_sz < avail_g) ? want_sz : avail_g;
                                if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                    if (!owner.large_shadow || !owner.large_shadow->HasRange(off, chk_sz, owner.size)) {
                                        EnsureLargeShadowRangeSafe(
                                            gidx, off, chk_sz, cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    }
                                } else if (!owner.large_shadow ||
                                           !owner.large_shadow->FindPage(static_cast<uint32_t>(off >> kLargeSsboPageShift))) {
                                    EnsureLargeShadowPageSafe(
                                        gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                        fastmem_base, translate_va, user, translate_span);
                                }
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame, write_pass);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                            if (out_sz) *out_sz = static_cast<uint32_t>(owner.size - off);
                            return owner.host_va[0] + off;
                        }
                    } else if (!is_written) {
                        // Read-only binding straddling the tail of a live GPU-written SSBO:
                        // never fall through to allocate a disjoint stale RO copy from guest RAM.
                        // Grow the covering GW owner across mapped tail bytes (without marking it
                        // written this frame), or alias its resident tail when unmapped/capped.
                        uint64_t req_end = off + static_cast<uint64_t>(want_sz);
                        if (!exact_size && want_sz > 4u * 1024u * 1024u && e.size < 4u * 1024u * 1024u) {
                            const uint64_t ro_cap = std::max<uint64_t>(e.size, off + 4ull * 1024u * 1024u);
                            if (req_end > ro_cap) req_end = ro_cap;
                        }
                        if (req_end > grow_limit) req_end = grow_limit;
                        if (!exact_size && req_end > e.size && translate_span != nullptr) {
                            uint64_t mapped_tail = 0;
                            const uint64_t need_tail = req_end - e.size;
                            while (mapped_tail < need_tail) {
                                uint64_t cg = 0;
                                const uint64_t cva = translate_span(e.guest_va + e.size + mapped_tail, &cg, user);
                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
                                mapped_tail += cg;
                            }
                            if (mapped_tail < need_tail) {
                                req_end = static_cast<uint64_t>(e.size) + mapped_tail;
                            }
                        }
                        bool ro_grew = false;
                        if (req_end > e.size && req_end <= grow_limit) {
                            ro_grew = GrowGpuWrittenSsbo(gidx, static_cast<uint32_t>(req_end), cur_frame,
                                                         fastmem_base, translate_va, user, translate_span);
                        }
                        auto& owner = ssbo_entries_[gidx];
                        if (owner.gpu_written && owner.host_va[0] != 0 &&
                            ssbo_gva >= owner.guest_va && ssbo_gva < owner.guest_va + owner.size) {
                            const uint64_t off2 = ssbo_gva - owner.guest_va;
                            const uint32_t avail2 = static_cast<uint32_t>(owner.size - off2);
                            if (ro_grew || avail2 >= want_sz || (!exact_size && avail2 >= 256u)) {
                                owner.last_used_frame = cur_frame;
                                if (!owner.in_gw_range && owner.size < 4096u) {
                                    gpu_written_dirty_ = true;
                                }
                                if (owner.UsesLargeShadow()) {
                                    bool any_created = false;
                                    const uint32_t chk_sz = (want_sz < avail2) ? want_sz : avail2;
                                    if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                        any_created = EnsureLargeShadowRangeSafe(
                                            gidx, off2, chk_sz, cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    } else {
                                        any_created = EnsureLargeShadowPageSafe(
                                            gidx, static_cast<uint32_t>(off2 >> kLargeSsboPageShift), cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    }
                                    const bool need_init_sync =
                                        any_created && owner.large_shadow && owner.large_shadow->has_pending_init_sync;
                                    if ((any_created && chk_sz <= 65536u && owner.last_presync_frame != cur_frame) ||
                                        (need_init_sync && owner.last_presync_frame == cur_frame)) {
                                        SyncLargeShadowSubRange(gidx, off2, chk_sz, fastmem_base, translate_va, user,
                                                                translate_span, cur_frame);
                                    }
                                }
                                if (!defer_gw_sync && owner.last_presync_frame != cur_frame) {
                                    SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                                }
                                if (out_sz) *out_sz = avail2;
                                return owner.host_va[0] + off2;
                            }
                        }
                    }
                }
            }
        }
    }

    // Use the same range for the large-pool reuse decision and head unification.
    const uint32_t ro_overlap_size = !is_written && !exact_size && !explicit_nvn
        ? std::min(want_sz, 4u * 1024u * 1024u) : want_sz;
    // Sub-range aliasing for read-only pools (e.g. multiple table pointers inside one 200+ MiB guest pool):
    // reuse the covering large RO entry at +offset instead of duplicating hundreds of MiB in ssbo_pool_.
    if (!is_written) {
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            auto& e = ssbo_entries_[ridx];
            if (e.gpu_written || e.size < 4u * 1024u * 1024u) continue;
            if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                const uint64_t off = ssbo_gva - e.guest_va;
                const uint32_t avail = static_cast<uint32_t>(e.size - off);
                const uint32_t min_accept = (e.clamped_ro || mark_clamped_ro || want_sz >= 64u * 1024u * 1024u)
                                                ? std::min<uint32_t>(want_sz, 16u * 1024u * 1024u)
                                                : want_sz;
                if (avail >= min_accept ||
                    (want_sz >= 256u * 1024u * 1024u && avail >= 64u * 1024u * 1024u)) {
                    // A writer inside this view leaves the larger RO pool alive.
                    // Use the refreshed index above and let the view absorb it below.
                    if (!gpu_written_ssbo_indices_.empty() && OverlapsAllGwRanges(ssbo_gva, ro_overlap_size)) break;
                    e.last_used_frame = cur_frame;
                    if (mark_clamped_ro) e.clamped_ro = true;
                    if (!e.in_active_ro) {
                        e.in_active_ro = true;
                        ro_ssbo_indices_.push_back(ridx);
                    }
                    if (e.last_checked_frame != cur_frame) {
                        refresh_ro_entry(e, ridx);
                    }
                    const uint32_t ret_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                    if (out_sz) *out_sz = avail;
                    return e.host_va[ret_s] + off;
                }
            }
        }
    }

    // Keep adjacent <= 64 KiB unsized GPU-written SSBOs (including tightly packed 0x40/0xC0 indirect-draw
    // entries) strictly disjoint so gpu_written_ranges_ and shadow_words readbacks never cross-write.
    // Explicitly sized GPU writes (e.g. Maxwell3D Transform Feedback target buffers) must never be truncated
    // below their hardware-specified byte size; they unify overlapping sub-entries via contained_gw below.
    if (is_written && !exact_size && !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva + want_sz > all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayOverlap(ssbo_gva, want_sz)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva >= ssbo_gva + want_sz) break;
                if (r.end <= ssbo_gva) continue;
                auto& e = ssbo_entries_[r.entry_idx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (e.size <= 65536u && e.guest_va < ssbo_gva && ssbo_gva < e.guest_va + e.size) {
                    const uint32_t new_sz = static_cast<uint32_t>(ssbo_gva - e.guest_va) & ~3u;
                    if (new_sz >= 16u) {
                        RetireSsboVersion(e);
                        e.size = new_sz;
                        e.gw_active_size = 0u;
                        e.shrink_streak = 0u;
                        if (e.shadow_words.size() > new_sz / 4u) {
                            e.shadow_words.resize(new_sz / 4u);
                            if (e.gpu_words.size() > new_sz / 4u) {
                                e.gpu_words.resize(new_sz / 4u);
                            }
                            if (e.shadow_flags.size() > new_sz / 4u) {
                                e.shadow_flags.resize(new_sz / 4u);
                            }
                        }
                        MarkGpuWrittenDirty();
                    }
                } else if (want_sz <= 65536u && e.guest_va > ssbo_gva && e.guest_va < ssbo_gva + want_sz) {
                    const uint32_t clamped = static_cast<uint32_t>(e.guest_va - ssbo_gva) & ~3u;
                    if (clamped >= 16u) {
                        want_sz = clamped;
                    }
                }
            }
        }
    }

    // When allocating a large (> 64 KiB) or explicitly sized GPU-written buffer that encloses existing
    // smaller GPU-written entries, absorb them into the new unified slice (expanding exact_size spans to
    // cover any overlapping entry tail so zero live GPU-written bytes are truncated).
    std::vector<uint32_t> contained_gw;
    const bool try_ro_head_unify = (!is_written && !gpu_written_ssbo_indices_.empty());
    if (((is_written && (want_sz > 65536u || exact_size)) || try_ro_head_unify) &&
        !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (OverlapsAllGwRanges(ssbo_gva, ro_overlap_size)) {
            uint32_t unify_sz = ro_overlap_size;
            if (is_written && exact_size) {
                StorageSpan span{ssbo_gva, unify_sz};
                if (ExpandStorageSpanFast(span) && span.bytes > unify_sz) {
                    unify_sz = (span.bytes <= max_ssbo_sz) ? span.bytes : max_ssbo_sz;
                }
            }
            // Expand unify_sz across any tail-overlapping GW entries up to max_ssbo_sz (or clamp
            // non-exact probed spans at the neighbor boundary if unifying would exceed max_ssbo_sz)
            // so two GPU-written entries never overlap in guest VA space and RO bindings starting
            // right before a live GW entry (e.g. BVH header +0x000 before +0x180 nodes) unify with it.
            bool ro_can_unify = true;
            for (;;) {
                const uint32_t prev_want = unify_sz;
                size_t lo = 0, hi = all_gw_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                    const auto& r = all_gw_ranges_[ri];
                    if (r.gva >= ssbo_gva + unify_sz) break;
                    const auto& o = ssbo_entries_[r.entry_idx];
                    if (!o.gpu_written || o.host_va[0] == 0) continue;
                    const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                    if (req > unify_sz) {
                        if (req <= max_ssbo_sz) {
                            unify_sz = static_cast<uint32_t>(req);
                        } else if (try_ro_head_unify) {
                            ro_can_unify = false;
                            break;
                        } else if (!exact_size && o.guest_va > ssbo_gva) {
                            const uint32_t clamped = static_cast<uint32_t>(o.guest_va - ssbo_gva) & ~3u;
                            if (clamped >= 256u) unify_sz = clamped;
                            break;
                        }
                    }
                }
                if (!ro_can_unify || unify_sz == prev_want) break;
            }
            if (ro_can_unify) {
                size_t lo = 0, hi = all_gw_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                    const auto& r = all_gw_ranges_[ri];
                    if (r.gva >= ssbo_gva + unify_sz) break;
                    const uint32_t gidx = r.entry_idx;
                    const auto& o = ssbo_entries_[gidx];
                    if (!o.gpu_written || o.host_va[0] == 0) continue;
                    if (o.guest_va > ssbo_gva && o.guest_va < ssbo_gva + unify_sz &&
                        (exact_size || o.size <= 65536u || (o.guest_va - ssbo_gva) + o.size <= unify_sz)) {
                        contained_gw.push_back(gidx);
                    }
                }
                if (!contained_gw.empty() || is_written) {
                    want_sz = unify_sz;
                }
            }
        }
        if (!contained_gw.empty()) {
            bool contained_prev_slot = false;
            bool contained_deferred = false;
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                if (!contained_deferred) {
                    for (const auto& dg : deferred_gw_growths_) {
                        if (dg.entry_idx == oidx) { contained_deferred = true; break; }
                    }
                }
                const auto& o = ssbo_entries_[oidx];
                if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                    (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                    (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                    contained_prev_slot = true;
                }
            }
            const uint32_t prev_slot = cur_slot_ ^ 1u;
            if ((contained_prev_slot || contained_deferred) &&
                (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                ++prof_ssbo_fence_waits_[2];
                CompleteSlotFence(prev_slot);
                DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                   cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                   /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                   /*priority_only=*/false,
                                                   /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
            }
            if (!deferred_gw_growths_.empty() &&
                !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                CommitDeferredGwGrowths();
            }
        }
    }

    // Not found: allocate persistent slice from coalescing free-list + LRU SsboArena.
    if (!is_written) {
        const uint64_t check_cpu = translate_va(ssbo_gva, user);
        if (check_cpu < 0x100000ull || check_cpu >= 0x4000000000ull) {
            return 0ull;
        }
    }
    const bool make_gw = is_written || !contained_gw.empty();
    const uint32_t alloc_sz = (want_sz < 256u) ? 256u : want_sz;
    const bool dbl_buf = (!make_gw && want_sz < 2u * 1024u * 1024u);
    const bool top_down = (!make_gw && alloc_sz >= 32u * 1024u * 1024u);
    const size_t live_entries = ssbo_entries_.size() - free_ssbo_entry_slots_.size();
    // Byte pressure is handled at frame start and on allocation failure.
    if (live_entries * 2u >= kSsboCacheBuckets - 128u) {
        EvictColdRoSsbos(cur_frame, 16u * 1024u * 1024u);
    }
    void* cpu_ptr0 = nullptr; uint64_t hva0 = 0; size_t off0 = 0; uint32_t psz = 0;
    if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down, ssbo_gva)) {
        const size_t need_bytes = dbl_buf ? (static_cast<size_t>(alloc_sz) * 2u + 512u)
                                          : (static_cast<size_t>(alloc_sz) + 256u);
        platform::Log("ssbo_pool: RESET used=%.1f MiB need=%.1f MiB cap=%.1f MiB entries=%zu (gva=0x%llx sz=%u)",
                      static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                      static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0),
                      ssbo_entries_.size() - free_ssbo_entry_slots_.size(),
                      static_cast<unsigned long long>(ssbo_gva), want_sz);
        ResetSsboPoolSafe(fastmem_base, translate_va, user);
        contained_gw.clear();
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down, ssbo_gva)) {
            return 0ull;
        }
    }
    void* cpu_ptr1 = cpu_ptr0; uint64_t hva1 = hva0; size_t off1 = off0; uint32_t psz1 = 0;
    if (dbl_buf) {
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr1, &hva1, &off1, &psz1, false, ssbo_gva)) {
            cpu_ptr1 = cpu_ptr0;
            hva1 = hva0;
            off1 = off0;
        }
    }
    if (want_sz >= 2u * 1024u * 1024u) {
        static uint32_t s_big_ssbo_logs = 0;
        if (s_big_ssbo_logs < 16u) {
            ++s_big_ssbo_logs;
            platform::Log("ssbo_pool: alloc big gva=0x%llx sz=%.2f MiB wr=%d dbl=%d used=%.1f/%.1f MiB",
                          static_cast<unsigned long long>(ssbo_gva),
                          static_cast<double>(want_sz) / (1024.0 * 1024.0),
                          is_written ? 1 : 0, (hva1 != hva0) ? 1 : 0,
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    const uint32_t init_s = (hva1 != hva0) ? fslot : 0u;
    void* active_cpu = (init_s == 0u) ? cpu_ptr0 : cpu_ptr1;
    uint32_t mapped_bytes = 0u;
    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(active_cpu), ssbo_gva, want_sz,
                                             /*skip_all_holes=*/make_gw, &mapped_bytes);
    if (copied < alloc_sz) {
        std::memset(static_cast<uint8_t*>(active_cpu) + copied, 0, alloc_sz - copied);
    }
    if (cpu_ptr1 != cpu_ptr0) {
        std::memcpy(init_s == 0u ? cpu_ptr1 : cpu_ptr0, active_cpu, alloc_sz);
        ssbo_pool_.FlushCpuRangeNoFence(init_s == 0u ? off1 : off0, alloc_sz);
    }
    ssbo_pool_.FlushCpuRangeNoFence(init_s == 0u ? off0 : off1, alloc_sz);
    ssbo_pool_.FlushCpuFence();
    ssbo_copy_bytes_ += mapped_bytes;
    if (mapped_bytes == 0 && !is_written) {
        FreeSsboSlice(off0, psz);
        if (hva1 != hva0) FreeSsboSlice(off1, psz1);
        return 0ull;
    }
    std::vector<uint64_t> init_large_hashes;
    std::vector<SsboBlockDigest> init_gpu_digests;
    if (make_gw && want_sz > 524288u) {
        const uint32_t num_pages = (want_sz + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
        init_large_hashes.resize(num_pages);
        const bool track_gpu = (num_pages <= kMaxFullHashLargePages);
        if (track_gpu) init_gpu_digests.resize(num_pages);
        const auto* init_b = static_cast<const uint8_t*>(active_cpu);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t off_b = p << kLargeSsboPageShift;
            const uint32_t rem = want_sz - off_b;
            const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
            init_large_hashes[p] = HashLargeSsboPageBytes(init_b + off_b, len_b);
            if (track_gpu) {
                init_gpu_digests[p] = ComputeSsboBlockDigestCpu(init_b + off_b, len_b >> 2);
            }
        }
    }
    bool contained_gw_unsynced = false;
    if (!contained_gw.empty()) {
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size()) continue;
            const auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.last_presync_frame != cur_frame) contained_gw_unsynced = true;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            const uint32_t copy_len = (rel_off + o.size <= want_sz) ? o.size : static_cast<uint32_t>(want_sz - rel_off);
            ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
            std::memcpy(static_cast<uint8_t*>(active_cpu) + rel_off, pool_base + o.host_off[0], copy_len);
            ssbo_pool_.FlushCpuRange((init_s == 0u ? off0 : off1) + static_cast<size_t>(rel_off), copy_len);
            ssbo_relocs_.push_back({o.host_va[0], o.size, hva0 + rel_off, static_cast<uint32_t>(want_sz - rel_off)});
            if (!init_large_hashes.empty() && copy_len >= 4u) {
                const uint32_t p0 = static_cast<uint32_t>(rel_off >> kLargeSsboPageShift);
                const uint32_t p1 = static_cast<uint32_t>((rel_off + copy_len - 1ull) >> kLargeSsboPageShift);
                const bool o_has_hashes = o.UsesLargeShadow() && o.large_shadow &&
                                          !o.large_shadow->init_page_hashes.empty() &&
                                          ((rel_off & (kLargeSsboPageBytes - 1ull)) == 0ull);
                const auto* dst_b = static_cast<const uint8_t*>(active_cpu);
                for (uint32_t p = p0; p <= p1 && p < init_large_hashes.size(); ++p) {
                    const uint32_t op = p - p0;
                    const uint32_t off_b = p << kLargeSsboPageShift;
                    const uint32_t rem = want_sz - off_b;
                    const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                    const bool full_o_page = o_has_hashes && op < o.large_shadow->init_page_hashes.size() &&
                                             ((static_cast<uint64_t>(op) << kLargeSsboPageShift) + len_b <= copy_len);
                    if (full_o_page) {
                        init_large_hashes[p] = o.large_shadow->init_page_hashes[op];
                        if (p < init_gpu_digests.size()) {
                            if (op < o.large_shadow->page_gpu_hashes.size()) {
                                init_gpu_digests[p] = o.large_shadow->page_gpu_hashes[op];
                            } else {
                                init_gpu_digests[p] = ComputeSsboBlockDigestCpu(dst_b + off_b, len_b >> 2);
                            }
                        }
                    } else {
                        init_large_hashes[p] = HashLargeSsboPageBytes(dst_b + off_b, len_b);
                        if (p < init_gpu_digests.size()) {
                            init_gpu_digests[p] = ComputeSsboBlockDigestCpu(dst_b + off_b, len_b >> 2);
                        }
                    }
                }
            }
        }
    }
    PersistentSsboEntry ne{};
    ne.guest_va = ssbo_gva;
    ne.host_va[0] = hva0; ne.host_off[0] = off0;
    if (hva1 != hva0) {
        ne.host_va[1] = hva1; ne.host_off[1] = off1;
    }
    ne.size = want_sz;
    ne.pool_sz = psz;
    ne.entry_gen = NextSsboEntryGen();
    ne.last_upload_frame[init_s] = cur_frame;
    if (hva1 != hva0) ne.last_upload_frame[init_s ^ 1u] = cur_frame;
    ne.last_checked_frame = cur_frame;
    ne.last_used_frame = cur_frame;
    ne.active_slot = static_cast<uint8_t>(init_s);
    ne.gpu_written = make_gw;
    ne.xfb_only = is_written ? is_xfb : (!contained_gw.empty());
    ne.in_active_ro = !make_gw;
    ne.clamped_ro = (!make_gw && (mark_clamped_ro || want_sz >= 64u * 1024u * 1024u));
    if (is_written) {
        ne.last_gpu_write_frame = cur_frame;
        ne.first_gpu_write_pass = write_pass;
        ne.last_presync_frame = contained_gw_unsynced ? 0u : cur_frame;
    } else if (make_gw) {
        ne.last_gpu_write_frame = 0u;
        ne.first_gpu_write_cs_idx = UINT32_MAX;
        ne.last_gpu_write_cs_idx = UINT32_MAX;
        ne.first_gpu_write_pass = UINT32_MAX;
        ne.last_presync_frame = contained_gw_unsynced ? 0u : cur_frame;
    }
    if (make_gw && want_sz >= 4u) {
        if (ne.UsesLargeShadow()) {
            if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                ne.EnsureLargeShadowRange(0ull, want_sz, static_cast<const uint8_t*>(active_cpu));
            } else {
                ne.EnsureLargeShadowPage(0u, static_cast<const uint8_t*>(active_cpu));
            }
            if (ne.large_shadow && !init_large_hashes.empty()) {
                ne.large_shadow->init_page_hashes = std::move(init_large_hashes);
                ne.large_shadow->page_gpu_hashes = std::move(init_gpu_digests);
            }
        } else if (copied >= 4u) {
            const uint32_t nw = ((copied < want_sz) ? copied : want_sz) / 4u;
            ne.shadow_words.resize(nw);
            std::memcpy(ne.shadow_words.data(), active_cpu, nw * 4u);
            ne.gpu_words = ne.shadow_words;
            ne.shadow_flags.assign(nw, 0u);
        }
        if (!contained_gw.empty()) {
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0) continue;
                if (!o.xfb_only) ne.xfb_only = false;
                ne.cpu_read_tier |= o.cpu_read_tier;
                ne.tex_alias_sync |= o.tex_alias_sync;
                ne.feedback_osc_locked |= o.feedback_osc_locked;
                // Re-arm warmup strict-sync probes on newly created entries that absorbed sub-entries.
                ne.gw_drain_count = 0u;
                if (o.last_rb_enqueued_frame > ne.last_rb_enqueued_frame) ne.last_rb_enqueued_frame = o.last_rb_enqueued_frame;
                if (o.prev_rb_enqueued_frame > ne.prev_rb_enqueued_frame) ne.prev_rb_enqueued_frame = o.prev_rb_enqueued_frame;
                if (o.last_dma_copy_rb_frame > ne.last_dma_copy_rb_frame) ne.last_dma_copy_rb_frame = o.last_dma_copy_rb_frame;
                ne.dma_rb_pending_slots |= o.dma_rb_pending_slots;
                const uint64_t rel_off = o.guest_va - ssbo_gva;
                if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                    const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                    const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, want_sz);
                    if (o_min < ne.gpu_dirty_min_off) ne.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                    if (o_max > ne.gpu_dirty_max_off) ne.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
                }
                if (o.last_gpu_write_frame > ne.last_gpu_write_frame) {
                    ne.last_gpu_write_frame = o.last_gpu_write_frame;
                    ne.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                    ne.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                    ne.first_gpu_write_pass = o.first_gpu_write_pass;
                } else if (o.last_gpu_write_frame == ne.last_gpu_write_frame) {
                    if (o.first_gpu_write_cs_idx < ne.first_gpu_write_cs_idx) {
                        ne.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                    }
                    if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                        (ne.last_gpu_write_cs_idx == UINT32_MAX || o.last_gpu_write_cs_idx > ne.last_gpu_write_cs_idx)) {
                        ne.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                    }
                    if (o.first_gpu_write_pass < ne.first_gpu_write_pass) {
                        ne.first_gpu_write_pass = o.first_gpu_write_pass;
                    }
                }
                AbsorbSsboShadowInto(ne, rel_off, o, static_cast<const uint8_t*>(active_cpu));
            }
        }
    }
    if (ne.xfb_only) any_xfb_ssbo_ = true;
    const bool mark_new_gw_written = is_written || (make_gw && ne.last_gpu_write_frame == cur_frame);
    const uint32_t new_write_pass = is_written ? std::min(write_pass, ne.first_gpu_write_pass) : ne.first_gpu_write_pass;
    const uint32_t new_idx = AllocSsboEntrySlot(std::move(ne));
    if (!make_gw) {
        ro_ssbo_indices_.push_back(new_idx);
        if (want_sz >= 4u * 1024u * 1024u) {
            large_ro_ssbo_indices_.push_back(new_idx);
        }
        MarkRoSsboRangesDirty();
    } else {
        gpu_written_ssbo_indices_.push_back(new_idx);
        if (mark_new_gw_written) {
            MarkGwWrittenThisFrame(new_idx, cur_frame, new_write_pass);
        }
        if (contained_gw.empty()) {
            if (!all_gw_ranges_dirty_) {
                InsertGwRangeIncremental(new_idx);
                gpu_written_dirty_ = true;
            } else {
                MarkGpuWrittenDirty();
            }
        }
    }
    if (!contained_gw.empty()) {
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size() || oidx == new_idx) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = off0 + rel;
                    p.entry_idx = new_idx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            for (auto& pc : pending_cb_splice_pieces_) {
                if (pc.entry_idx == oidx) {
                    pc.entry_idx = new_idx;
                    pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            RetireSsboVersion(o);
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
        }
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
        ReplaceGwOwners(new_idx, contained_gw.size(), false);
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        static uint32_t s_abs_gw_logs = 0;
        if (s_abs_gw_logs < 16u) {
            ++s_abs_gw_logs;
            platform::Log("ssbo_pool: new gw gva=0x%llx sz=%u absorbed %zu sub-entries",
                          static_cast<unsigned long long>(ssbo_gva), want_sz, contained_gw.size());
        }
    } else {
        slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[slot] >= 0) slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[slot] = static_cast<int32_t>(new_idx);
    }
    if (make_gw) {
        BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + want_sz);
        EvictContainedRoSsbos(ssbo_gva, want_sz, hva0, cur_frame, new_idx);
    }
    if (out_sz) *out_sz = want_sz;
    return ssbo_entries_[new_idx].host_va[init_s];
}

bool ParallelRecorder::EnsureLargeShadowPageSafe(uint32_t eidx, uint32_t page_idx, uint32_t cur_frame,
                                                 const uint8_t* fastmem_base,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size()) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0) return false;
    if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
    if (e.large_shadow->FindPage(page_idx) != nullptr) return false;
    const uint8_t* pbase = ssbo_pool_.MappedBase() + e.host_off[0];
    bool created = false;
    if (fastmem_base != nullptr && translate_va != nullptr && e.large_shadow->HasInitPageHash(page_idx)) {
        auto read_span = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
            if (translate_span != nullptr) return translate_span(g, out_c, user);
            *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
            return translate_va(g, user);
        };
        alignas(16) uint8_t tmp[kLargeSsboPageBytes];
        const uint64_t cur_h = HashGuestLargeSsboPageImpl(e.guest_va, e.size, page_idx, fastmem_base, read_span, tmp);
        if (cur_h == e.large_shadow->init_page_hashes[page_idx]) {
            // Guest RAM on this page has never changed since entry creation: seed shadow_words from
            // unmodified guest RAM while keeping gpu_words = live ssbo_pool_ so PreSync/SyncSubRange
            // never overwrite GPU-written data with stale pre-existing guest RAM!
            e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame, tmp);
            return created;
        }
        // Guest RAM genuinely differs from this page's initial hash: materialize the page and mark
        // needs_init_sync so PreSync / SyncLargeShadowSubRange always propagates the CPU writes even
        // if they occurred outside the 2-frame dirty-page ring window.
        LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame);
        if (pg != nullptr && created) {
            pg->needs_init_sync = true;
            e.large_shadow->has_pending_init_sync = true;
        }
        return created;
    }
    e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame,
                               nullptr, e.last_gpu_write_frame != 0u);
    return created;
}

bool ParallelRecorder::EnsureLargeShadowRangeSafe(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                                  uint32_t cur_frame, const uint8_t* fastmem_base,
                                                  uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                  TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || byte_len == 0u) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0 || byte_off >= e.size) return false;
    const uint64_t end = std::min<uint64_t>(e.size, byte_off + byte_len);
    if (end - byte_off > 2097152u) return false;
    const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
    const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
    bool any_created = false;
    for (uint32_t p = p0; p <= p1; ++p) {
        if (e.large_shadow && e.large_shadow->pages.size() >= kMaxLargeShadowPages) break;
        if (EnsureLargeShadowPageSafe(eidx, p, cur_frame, fastmem_base, translate_va, user, translate_span)) {
            any_created = true;
        }
    }
    return any_created;
}

bool ParallelRecorder::ExpandStorageSpanFast(StorageSpan& span) const {
    if (!span.bytes || span.bytes > StorageSpan::kMaxShadow) return false;
    if (all_gw_ranges_.empty()) return true;
    const uint64_t base = span.base;
    uint32_t end = span.bytes;
    if (base >= all_gw_max_e_ || base + end <= all_gw_min_g_) return true;
    size_t lo = 0u, hi = all_gw_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (all_gw_ranges_[mid].prefix_max_end <= base) lo = mid + 1u;
        else hi = mid;
    }
    size_t i = lo;
    for (; i < all_gw_ranges_.size() && all_gw_ranges_[i].gva < base; ++i) {
        if (all_gw_ranges_[i].end > base) return false;
    }
    for (; i < all_gw_ranges_.size(); ++i) {
        const auto& r = all_gw_ranges_[i];
        const uint64_t off = r.gva - base;
        if (off >= end) break;
        const uint64_t rsz = r.end - r.gva;
        if (rsz > static_cast<uint64_t>(StorageSpan::kMaxShadow) - off) return false;
        const uint32_t next = static_cast<uint32_t>(off + rsz);
        if (end < next) end = next;
    }
    span.bytes = end;
    return true;
}

void ParallelRecorder::ReapRetiredSsboSlices(uint32_t cur_frame) {
    if (retired_ssbo_slices_.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < retired_ssbo_slices_.size(); ++i) {
        const auto& r = retired_ssbo_slices_[i];
        if (r.retire_frame + 4u <= cur_frame) {
            FreeSsboSlice(r.off, r.size);
        } else {
            retired_ssbo_slices_[w++] = r;
        }
    }
    retired_ssbo_slices_.resize(w);
}

uint32_t ParallelRecorder::EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down,
                                            uint32_t min_ro_age, bool allow_gw_evict,
                                            uint32_t max_gw_age_override) {
    ReapRetiredSsboSlices(cur_frame);
    std::vector<uint32_t> ro_cands;
    std::vector<uint32_t> gw_cands;
    ro_cands.reserve(ro_ssbo_indices_.size());
    if (allow_gw_evict) gw_cands.reserve(gpu_written_ssbo_indices_.size());
    const size_t pool_used = ssbo_alloc_.UsedBytes();
    const size_t pool_cap = ssbo_pool_.Capacity();
    const uint32_t gw_age = (max_gw_age_override > 0u)
                          ? max_gw_age_override
                          : ((pool_used > (pool_cap * 7u) / 8u) ? 600u
                          : ((pool_used > (pool_cap * 13u) / 16u) ? 900u : 1800u));
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const auto& e = ssbo_entries_[i];
        if (e.guest_va == 0 || e.host_va[0] == 0 || e.pool_sz == 0) continue;
        if (!e.gpu_written) {
            if (e.last_used_frame + min_ro_age < cur_frame) {
                ro_cands.push_back(i);
            }
        } else if (allow_gw_evict && e.last_used_frame + gw_age < cur_frame &&
                   (max_gw_age_override == 0u || e.prev_rb_enqueued_frame + 3u < cur_frame)) {
            // Reclaim abandoned GPU-written SSBOs from unloaded areas/saves completely unreferenced.
            gw_cands.push_back(i);
        }
    }
    if (ro_cands.empty() && gw_cands.empty()) return 0u;
    auto sort_cands = [&](std::vector<uint32_t>& vec) {
        std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) {
            if (top_down) {
                const bool la = ssbo_entries_[a].pool_sz >= 32u * 1024u * 1024u;
                const bool lb = ssbo_entries_[b].pool_sz >= 32u * 1024u * 1024u;
                if (la != lb) return la;
            }
            return ssbo_entries_[a].last_used_frame < ssbo_entries_[b].last_used_frame;
        });
    };
    sort_cands(ro_cands);
    sort_cands(gw_cands);

    uint32_t evicted_ro = 0u;
    uint32_t evicted_gw = 0u;
    uint64_t freed_bytes = 0u;
    const uint64_t target_need = (need_bytes < 256u) ? 256ull : ((need_bytes + 255ull) & ~255ull);
    auto probe_fits = [&]() -> bool {
        if (freed_bytes < target_need) return false;
        uint64_t probe_off = 0;
        const bool fits = top_down ? ssbo_alloc_.AllocTop(target_need, 256u, &probe_off)
                                   : ssbo_alloc_.Alloc(target_need, 256u, &probe_off);
        if (fits) {
            ssbo_alloc_.Free(probe_off, target_need);
            return true;
        }
        return false;
    };
    auto free_entry = [&](uint32_t idx) {
        auto& e = ssbo_entries_[idx];
        const bool was_gw = e.gpu_written;
        FreeSsboSlice(e.host_off[0], e.pool_sz);
        freed_bytes += e.pool_sz;
        if (e.host_va[1] != 0) {
            FreeSsboSlice(e.host_off[1], e.pool_sz);
            freed_bytes += e.pool_sz;
        }
        RetireSsboVersion(e);
        e = {};
        free_ssbo_entry_slots_.push_back(idx);
        if (was_gw) ++evicted_gw;
        else ++evicted_ro;
    };

    // Always reclaim cold RO entries first; only evict abandoned GPU-written entries if RO eviction
    // alone cannot satisfy the allocation (prevents dropping live auto-exposure/terrain GW SSBOs).
    uint64_t dm_free_ssbo = UINT64_MAX;
    const bool dm_tight = platform::GetCachedDmStats(&dm_free_ssbo, nullptr) && dm_free_ssbo < (2048ull << 20);
    const uint64_t ro_keep_floor = dm_tight ? (pool_cap / 4u) : ((pool_cap * 3u) / 4u);
    const uint64_t ro_batch_target =
        std::min<uint64_t>(pool_cap / 4u, std::max<uint64_t>(target_need, 32ull * 1024ull * 1024ull));
    if (!probe_fits() || (freed_bytes < ro_batch_target && ssbo_alloc_.UsedBytes() > ro_keep_floor)) {
        for (const uint32_t idx : ro_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            free_entry(idx);
            if (probe_fits() && (freed_bytes >= ro_batch_target || ssbo_alloc_.UsedBytes() <= ro_keep_floor)) break;
        }
    }
    if (!probe_fits() && !gw_cands.empty()) {
        for (const uint32_t idx : gw_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            if (ssbo_entries_[idx].last_used_frame + gw_age >= cur_frame) continue;
            free_entry(idx);
            if (probe_fits()) break;
        }
    }

    const uint32_t evicted = evicted_ro + evicted_gw;
    if (evicted > 0u) {
        if (evicted_ro > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                    const uint32_t ri = ro_ssbo_indices_[i];
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
                        !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                        ro_ssbo_indices_[w++] = ri;
                    }
                }
                ro_ssbo_indices_.resize(w);
            }
            {
                size_t w = 0;
                for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
                    const uint32_t ri = large_ro_ssbo_indices_[i];
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
                        !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_[w++] = ri;
                    }
                }
                large_ro_ssbo_indices_.resize(w);
            }
        }
        if (evicted_gw > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                    const uint32_t gi = gpu_written_ssbo_indices_[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        gpu_written_ssbo_indices_[w++] = gi;
                    }
                }
                gpu_written_ssbo_indices_.resize(w);
            }
            for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
                auto& rb = pending_ssbo_readback_[f];
                size_t w = 0;
                for (size_t i = 0; i < rb.size(); ++i) {
                    const uint32_t gi = rb[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        rb[w++] = gi;
                    }
                }
                rb.resize(w);
                ssbo_hash_meta_[f].clear();
                ssbo_hash_job_count_[f] = 0u;
            }
            pending_cpu_ssbo_patches_.EraseIf([this](uint32_t idx, uint32_t) {
                return idx >= ssbo_entries_.size() || ssbo_entries_[idx].guest_va == 0 ||
                       !ssbo_entries_[idx].gpu_written;
            });
            if (!deferred_gw_growths_.empty()) {
                deferred_gw_growths_.erase(
                    std::remove_if(deferred_gw_growths_.begin(), deferred_gw_growths_.end(),
                                   [this](const DeferredGwGrowth& g) {
                                       return g.entry_idx >= ssbo_entries_.size() ||
                                              ssbo_entries_[g.entry_idx].guest_va == 0ull ||
                                              !ssbo_entries_[g.entry_idx].gpu_written;
                                   }),
                    deferred_gw_growths_.end());
            }
            MarkGpuWrittenDirty();
        }
        RebuildSsboHash();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (evicted_ro > 0u) {
            if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
        }
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        if (evicted_gw > 0u || freed_bytes >= 512ull * 1024ull) {
            platform::Log("ssbo_pool: LRU evicted %u RO + %u GW cold entries (freed %.1f MiB, used=%.1f/%.1f MiB)",
                          evicted_ro, evicted_gw, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    return evicted;
}

bool ParallelRecorder::AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                                      uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                                      bool top_down, uint64_t guest_va) {
    if (ssbo_pool_.MappedBase() == nullptr || ssbo_pool_.Capacity() == 0) return false;
    const size_t phase = SsboPhaseForGuestVa(guest_va);
    const size_t need = static_cast<size_t>(alloc_sz) + phase;
    const uint32_t psz = static_cast<uint32_t>(((need < 256u ? 256u : need) + 255u) & ~size_t{255});
    uint64_t off = 0;
    auto try_alloc = [&](uint64_t* o) -> bool {
        return top_down ? ssbo_alloc_.AllocTop(psz, 256u, o) : ssbo_alloc_.Alloc(psz, 256u, o);
    };
    if (!try_alloc(&off)) {
        ReapRetiredSsboSlices(cur_frame);
        if (!try_alloc(&off)) {
            EvictColdRoSsbos(cur_frame, psz, top_down);
            if (!try_alloc(&off)) {
                // Progressive emergency reclaim of quiescent RO/GW entries before falling back
                // to a full mid-frame ResetSsboPoolSafe() (which invalidates earlier frame BDAs).
                EvictColdRoSsbos(cur_frame, psz, top_down, 1u, true, 60u);
                if (!try_alloc(&off)) {
                    EvictColdRoSsbos(cur_frame, psz, top_down, 0u, true, 4u);
                    if (!try_alloc(&off)) {
                        return false;
                    }
                }
            }
        }
    }
    if (!ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off), psz)) {
        ssbo_alloc_.Free(off, psz);
        return false;
    }
    if (phase > 0u) {
        std::memset(ssbo_pool_.MappedBase() + off, 0, phase);
    }
    const size_t data_off = static_cast<size_t>(off) + phase;
    if (out_cpu) *out_cpu = ssbo_pool_.MappedBase() + data_off;
    if (out_hva) *out_hva = ssbo_pool_.GpuBase() + data_off;
    if (out_off) *out_off = data_off;
    if (out_pool_sz) *out_pool_sz = psz;
    return true;
}

uint32_t ParallelRecorder::AllocSsboEntrySlot(PersistentSsboEntry&& ne) {
    ++storage_timing_.allocated;
#ifdef MARIACHII_HOST_BUILD
    const size_t slot = free_ssbo_entry_slots_.empty() ? ssbo_entries_.size() : free_ssbo_entry_slots_.back();
    if (slot < replay_input_live_.size()) replay_input_live_[slot] = 0u;
#endif
    if (!free_ssbo_entry_slots_.empty()) {
        const uint32_t idx = free_ssbo_entry_slots_.back();
        free_ssbo_entry_slots_.pop_back();
        ssbo_entries_[idx] = std::move(ne);
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(ssbo_entries_.size());
    ssbo_entries_.push_back(std::move(ne));
    return idx;
}

void ParallelRecorder::CommitDeferredGwGrowths() {
    if (deferred_gw_growths_.empty()) return;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    bool flushed = false;
    if (pool_base != nullptr) {
        bool inv_old = false;
        for (const auto& g : deferred_gw_growths_) {
            if (g.copy_old_prefix && g.old_bytes > 0u && g.old_off != g.new_off &&
                g.old_off + g.old_bytes <= cap && g.new_off + g.old_bytes <= cap) {
#ifndef MARIACHII_HOST_BUILD
                ssbo_pool_.FlushCpuRangeNoFence(g.old_off, g.old_bytes);
                inv_old = true;
#else
                if (!ssbo_pool_.IsCoherent()) ssbo_pool_.InvalidateCpuRange(g.old_off, g.old_bytes);
#endif
            }
        }
        if (inv_old) ssbo_pool_.FlushCpuFence();
        flushed = ApplyDeferredGwGrowthCopies(
            pool_base, cap, deferred_gw_growths_,
            [](size_t off, size_t len, void* u) {
                static_cast<ParallelRecorder*>(u)->ssbo_pool_.FlushCpuRangeNoFence(off, len);
            },
            this);
        if (flushed) ssbo_pool_.FlushCpuFence();
    }
    deferred_gw_growths_.clear();
}

void ParallelRecorder::CommitStagedSsboDeltas() {
    CommitDeferredGwGrowths();
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    bool flushed = false;
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        auto& sc = worker_ssbo_scratch_[w];
        if (sc.entry_count > 0u && sc.bytes != nullptr && pool_base != nullptr) {
            for (uint32_t i = 0; i < sc.entry_count; ++i) {
                const auto& d = sc.entries[i];
                if (d.host_off + d.size <= cap) {
                    std::memcpy(pool_base + d.host_off, sc.bytes + d.data_off, d.size);
                    ssbo_pool_.FlushCpuRangeNoFence(d.host_off, d.size);
                    flushed = true;
                }
            }
        }
        sc.entry_count = 0u;
        sc.byte_count = 0u;
    }
    if (flushed) ssbo_pool_.FlushCpuFence();
}

} // namespace mariachii::gpu
