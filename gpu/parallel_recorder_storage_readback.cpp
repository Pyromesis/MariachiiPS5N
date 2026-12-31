// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/geometry_plan.h"
#include "gpu/storage_span.h"
#include "gpu/word_diff.h"
#include "kernel/sync_trace.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mariachii::gpu {

void ParallelRecorder::DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                                          const uint8_t* fastmem_base,
                                                          uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                          void* user,
                                                          TranslateSpanWorkerFn translate_span_ts,
                                                          bool prof_log,
                                                          double fence_ms,
                                                          uint64_t guest_now_ns,
                                                          bool drain_ssbos,
                                                          bool concurrent_guest,
                                                          bool priority_only,
                                                          bool allow_parallel) {
    if (!initialized_ || !fastmem_base || !translate_va || slot >= kFramesInFlight) return;
    std::lock_guard<std::mutex> drain_lk(ssbo_drain_mtx_);
    // A storage enlargement can drain the previous slot during compute
    // resolution. Invalidate provisional geometry reads before mutating RAM.
    readback_revision_.fetch_add(1, std::memory_order_release);
    const uint64_t trb0 = prof_log ? platform::NowNs() : 0ull;
    uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
    // A completed writeback changes the guest's next index/vertex view.
    // The sealed dirty table remains visible as the next frame's predecessor; under concurrent_guest
    // Guest CPU Frame F+1 writes into live_dp = dirty_ring_[(cur_didx + 1) & 3].
    // Only treat CPU dirty bits from tables strictly AFTER `slot`'s own frame as newer post-slot
    // CPU writes: when async fence polling drains `slot` before the next frame seals, `cur_didx`
    // still equals `slot_dirty_ring_idx_[slot]` (which holds `slot`'s pre-dispatch CPU clears/inits).
    const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_acquire) & 3u;
    const uint32_t slot_didx = slot_dirty_ring_idx_[slot].load(std::memory_order_acquire);
    auto* written = use_dirty_ring_ ? dirty_ring_[cur_didx] : guest_dirty_pages_;
    const bool same_slot_dp = use_dirty_ring_ && (slot_didx == cur_didx);
    const uint8_t* post_dp0 = use_dirty_ring_
        ? (same_slot_dp ? nullptr : dirty_ring_[cur_didx])
        : guest_dirty_pages_;
    const uint8_t* post_dp1 = use_dirty_ring_
        ? dirty_ring_[(cur_didx + 1u) & 3u]
        : nullptr;
    auto is_page_cpu_dirty_post_prev = [&](uint64_t page) -> bool {
        const size_t idx_p = static_cast<size_t>(page & cpu::kDirtyPageMask);
        if (post_dp0 != nullptr &&
            (__atomic_load_n(&post_dp0[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        if (post_dp1 != nullptr && post_dp1 != post_dp0 &&
            (__atomic_load_n(&post_dp1[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        return false;
    };
    const bool full_gpu_rb_ready = !priority_only || PollSlotReadbacks(slot);
    if (full_gpu_rb_ready) {
        if (copy_readback_.MappedBase() != nullptr && !pending_copy_readback_[slot].empty()) {
            size_t cr_min_off = SIZE_MAX;
            size_t cr_max_end = 0u;
            for (const auto& cr : pending_copy_readback_[slot]) {
                const size_t cr_sz = static_cast<size_t>(cr.rows) * static_cast<size_t>(cr.row_bytes);
                if (cr.buf_off < cr_min_off) cr_min_off = cr.buf_off;
                if (static_cast<size_t>(cr.buf_off) + cr_sz > cr_max_end) {
                    cr_max_end = static_cast<size_t>(cr.buf_off) + cr_sz;
                }
            }
            if (cr_max_end > cr_min_off) {
                copy_readback_.InvalidateCpuRange(cr_min_off, cr_max_end - cr_min_off);
            }
            for (const auto& cr : pending_copy_readback_[slot]) {
                const uint8_t* src = copy_readback_.MappedBase() + cr.buf_off;
                auto mark_rb_pages = [&](uint64_t cpu_va, uint32_t bytes) {
                    if (cr.gpu_rb_mark_only != 0u) {
                        cpu::MarkGuestGpuReadbackPages(written, cpu_va, bytes);
                    } else {
                        cpu::MarkGuestDirtyPages(written, cpu_va, bytes);
                    }
                };
                if (cr.block_height > 0u) {
                    // Swizzle linear GPU readback pixels into Tegra/Switch 2 block-linear layout in guest RAM
                    // (writes only valid 16B texel sectors for y < cr.rows, preserving any tail/padding bytes).
                    const uint32_t bh = cr.block_height;
                    const uint32_t gobs_x = (cr.row_bytes + 63u) >> 6;
                    const size_t block_stride = static_cast<size_t>(bh) * 512u;
                    const bool mw_gob = (cr.maxwell_gob != 0u);
                    uint64_t cache_gva = 0ull, cache_end = 0ull, cache_cva = 0ull;
                    auto write_bl_bytes = [&](uint64_t dst_gva, const uint8_t* data, uint32_t len) {
                        uint32_t done = 0u;
                        while (done < len) {
                            const uint64_t cur_gva = dst_gva + done;
                            if (cur_gva < cache_gva || cur_gva >= cache_end) {
                                uint64_t contig = 0ull;
                                uint64_t c = 0ull;
                                if (translate_span_ts != nullptr) {
                                    c = translate_span_ts(cur_gva, &contig, 0u, user);
                                } else {
                                    c = translate_va(cur_gva, user);
                                    contig = 0x1000ull - (cur_gva & 0xFFFull);
                                }
                                if (c >= 0x100000ull && c < 0x4000000000ull && contig > 0ull) {
                                    const uint64_t max_c = 0x4000000000ull - c;
                                    cache_gva = cur_gva;
                                    cache_end = cur_gva + ((contig < max_c) ? contig : max_c);
                                    cache_cva = c;
                                } else {
                                    cache_gva = cur_gva;
                                    cache_end = (cur_gva & ~0xFFFull) + 0x1000ull;
                                    cache_cva = 0ull;
                                }
                            }
                            const uint64_t avail = cache_end - cur_gva;
                            const uint32_t rem = len - done;
                            const uint32_t chunk = (avail > 0ull && avail < rem) ? static_cast<uint32_t>(avail) : rem;
                            if (cache_cva != 0ull) {
                                const uint64_t c = cache_cva + (cur_gva - cache_gva);
                                std::memcpy(fastmem_mut + c, data + done, chunk);
                                mark_rb_pages(c, chunk);
                            }
                            done += (chunk > 0u) ? chunk : rem;
                        }
                    };
                    for (uint32_t y = 0u; y < cr.rows; ++y, src += cr.row_bytes) {
                        const uint32_t gob_y = y >> 3;
                        const uint32_t in_gob_y = y & 7u;
                        const uint32_t block_y = gob_y / bh;
                        const uint32_t in_block_y = gob_y % bh;
                        const size_t row_block_base =
                            static_cast<size_t>(block_y) * gobs_x * block_stride +
                            static_cast<size_t>(in_block_y) * 512u;
                        for (uint32_t x = 0u; x < cr.row_bytes; x += 16u) {
                            const uint32_t gob_x = x >> 6;
                            const uint32_t in_gob_x = x & 63u;
                            const size_t dst_off =
                                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                                TegraIntraGobOffset(in_gob_x, in_gob_y, mw_gob);
                            const uint32_t take = (cr.row_bytes - x < 16u) ? (cr.row_bytes - x) : 16u;
                            write_bl_bytes(cr.guest_va + dst_off, src + x, take);
                        }
                    }
                    continue;
                }
                for (uint32_t y = 0; y < cr.rows; ++y, src += cr.row_bytes) {
                    const int64_t row_delta = static_cast<int64_t>(y) * static_cast<int64_t>(cr.pitch);
                    uint64_t row_gva = cr.guest_va;
                    if (row_delta >= 0) {
                        if (UINT64_MAX - row_gva < static_cast<uint64_t>(row_delta)) continue;
                        row_gva += static_cast<uint64_t>(row_delta);
                    } else {
                        const uint64_t mag = static_cast<uint64_t>(-(row_delta + 1)) + 1ull;
                        if (row_gva < mag || row_gva - mag < 0x100000ull) continue;
                        row_gva -= mag;
                    }
                    uint32_t done = 0u;
                    while (done < cr.row_bytes) {
                        uint64_t contig = 0ull;
                        uint64_t c = 0ull;
                        if (translate_span_ts != nullptr) {
                            c = translate_span_ts(row_gva + done, &contig, 0u, user);
                        } else {
                            c = translate_va(row_gva + done, user);
                            contig = 0x1000ull - ((row_gva + done) & 0xFFFull);
                        }
                        const uint32_t rem = cr.row_bytes - done;
                        const uint32_t chunk = (contig > 0ull && contig < rem) ? static_cast<uint32_t>(contig) : rem;
                        if (c >= 0x100000ull && c < 0x4000000000ull &&
                            static_cast<uint64_t>(chunk) <= 0x4000000000ull - c) {
                            if (cr.d24_from_f32 != 0u && (done & 3u) == 0u && (chunk & 3u) == 0u) {
                                const uint32_t nw = chunk >> 2;
                                for (uint32_t wi = 0u; wi < nw; ++wi) {
                                    float fv = 0.0f;
                                    std::memcpy(&fv, src + done + static_cast<size_t>(wi) * 4u, 4u);
                                    double dv = static_cast<double>(fv);
                                    if (!(dv >= 0.0)) dv = 0.0;
                                    if (dv > 1.0) dv = 1.0;
                                    const uint32_t d24 = static_cast<uint32_t>(dv * 16777215.0 + 0.5) & 0xFFFFFFu;
                                    std::memcpy(fastmem_mut + c + static_cast<size_t>(wi) * 4u, &d24, 4u);
                                }
                            } else {
                                std::memcpy(fastmem_mut + c, src + done, chunk);
                            }
                            mark_rb_pages(c, chunk);
                        }
                        done += (chunk > 0u) ? chunk : rem;
                    }
                }
            }
        }
        pending_copy_readback_[slot].clear();
    }
    const bool drain_occ = full_gpu_rb_ready || slot_occ_ready_at_mid_rb_[slot].load(std::memory_order_acquire);
    if (drain_occ) {
        if (!pending_occ_queries_[slot].empty()) {
            const uint32_t inv_qslots = (slot_occ_qslots_[slot] > 0u && slot_occ_qslots_[slot] <= kMaxOccQueries)
                                            ? slot_occ_qslots_[slot]
                                            : kMaxOccQueries;
            const uint64_t ts_ns = (guest_now_ns != 0ull) ? guest_now_ns : platform::NowNs();
            const uint64_t* occ_pairs = nullptr;
            if (slot_occ_direct_pool_[slot] && full_gpu_rb_ready &&
                occ_query_pools_[slot] != VK_NULL_HANDLE && ctx_->GetQueryPoolResults != nullptr) {
                std::memset(occ_host_results_, 0, static_cast<size_t>(inv_qslots) * 16u);
                (void)ctx_->GetQueryPoolResults(
                    ctx_->device, occ_query_pools_[slot], 0u, inv_qslots,
                    static_cast<size_t>(inv_qslots) * 16u, occ_host_results_, 16u,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                occ_pairs = occ_host_results_;
            } else {
                occ_readback_buf_.InvalidateCpuRange(
                    static_cast<size_t>(slot) * kOccReadbackSlotBytes,
                    static_cast<size_t>(inv_qslots) * 16u);
                const uint8_t* occ_base = occ_readback_buf_.MappedBase();
                occ_pairs = (occ_base != nullptr)
                                ? reinterpret_cast<const uint64_t*>(
                                      occ_base + static_cast<size_t>(slot) * kOccReadbackSlotBytes)
                                : nullptr;
            }
            uint32_t occ_nz = 0u, occ_z = 0u, occ_qslots = 0u, occ_fb = 0u;
#ifdef MARIACHII_HOST_BUILD
            const char* dump_occ_str = std::getenv("MARIACHII_DUMP_OCC");
            const bool dump_occ_env = (dump_occ_str != nullptr);
            const bool dump_occ_all = (dump_occ_str != nullptr && dump_occ_str[0] == 'a');
            uint32_t dump_occ_idx = 0u;
#endif
            uint64_t last_occ_pg_gva = UINT64_MAX;
            uint64_t last_occ_pg_cpu = 0ull;
            uint64_t last_occ_dp_pg = UINT64_MAX;
            for (const auto& q : pending_occ_queries_[slot]) {
                uint64_t total = 0ull;
                if (q.overflow) {
                    total = q.span_count;
                    ++occ_fb;
                } else if (q.slot_count > 0u && occ_pairs != nullptr) {
                    occ_qslots += q.slot_count;
                    bool any_unavail = false;
                    for (uint32_t k = 0u; k < q.slot_count; ++k) {
                        const uint32_t qs = q.first_slot + k;
                        if (qs >= kMaxOccQueries || occ_qslot_valid_[slot][qs] == 0u ||
                            occ_pairs[qs * 2u + 1u] == 0ull) {
                            any_unavail = true;
                            total += 1ull;
                        } else {
                            total += occ_pairs[qs * 2u];
                        }
                    }
                    if (any_unavail) {
                        ++occ_fb;
                    }
                }
                if (total > 0ull) ++occ_nz;
                else ++occ_z;
#ifdef MARIACHII_HOST_BUILD
                if (dump_occ_env && (dump_occ_all || dump_occ_idx < 48u || (total == 0ull && q.slot_count > 0u && dump_occ_idx < 120u))) {
                    const uint64_t raw_c = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u] : 0ull;
                    const uint64_t raw_a = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u + 1u] : 0ull;
                    platform::Log("DUMP_OCC q[%u] va=0x%llx qslot=%u+%u sp=%u ovf=%u raw=(%llu,a=%llu) total=%llu",
                                  dump_occ_idx, static_cast<unsigned long long>(q.guest_va),
                                  q.first_slot, q.slot_count, q.span_count, q.overflow ? 1u : 0u,
                                  static_cast<unsigned long long>(raw_c),
                                  static_cast<unsigned long long>(raw_a),
                                  static_cast<unsigned long long>(total));
                }
                ++dump_occ_idx;
#endif
                const uint64_t q_pg = q.guest_va & ~0xFFFull;
                const uint64_t q_off = q.guest_va & 0xFFFull;
                uint64_t c = 0ull;
                if (q_pg == last_occ_pg_gva && last_occ_pg_cpu != 0ull) {
                    c = last_occ_pg_cpu + q_off;
                } else {
                    c = translate_va(q.guest_va, user);
                    if (c >= 0x100000ull && c < 0x4000000000ull && (c & 0xFFFull) == q_off) {
                        last_occ_pg_gva = q_pg;
                        last_occ_pg_cpu = c - q_off;
                    }
                }
                if (c >= 0x100000ull && c < 0x4000000000ull) {
                    const uint32_t q_len = q.long_report ? 16u : 4u;
                    const uint64_t dp0 = c >> cpu::kDirtyPageShift;
                    const uint64_t dp1 = (c + q_len - 1u) >> cpu::kDirtyPageShift;
                    if (dp0 != last_occ_dp_pg || dp1 != dp0) {
                        cpu::MarkGuestDirtyPages(written, c, q_len);
                        last_occ_dp_pg = dp1;
                    }
                    if (q.long_report) {
                        const uint64_t rep[2] = {total, ts_ns};
                        std::memcpy(fastmem_mut + c, rep, sizeof(rep));
                    } else {
                        const uint32_t v32 = static_cast<uint32_t>(total);
                        std::memcpy(fastmem_mut + c, &v32, sizeof(v32));
                    }
                }
            }
            if (prof_log
#ifdef MARIACHII_HOST_BUILD
                || dump_occ_env
#endif
            ) {
                platform::Log("PROF_LIVE_OCC f=%llu: queries=%zu qslots=%u nonzero=%u zero=%u fallback=%u",
                              static_cast<unsigned long long>(wsi_frames_presented_),
                              pending_occ_queries_[slot].size(), occ_qslots, occ_nz, occ_z, occ_fb);
            }
            pending_occ_queries_[slot].clear();
        }
        slot_occ_qslots_[slot] = 0u;
        slot_occ_ready_at_mid_rb_[slot].store(false, std::memory_order_release);
        slot_occ_direct_pool_[slot] = false;
    }
    if (!drain_ssbos) {
        return;
    }
    bool force_flush_all_deferred = false;
    if (!priority_only) {
        ReclaimCompletedSlotMemory(slot);
        if (capture_reads_ != nullptr || flush_deferred_gpu_only_) {
            force_flush_all_deferred = true;
            flush_deferred_gpu_only_ = false;
            EnqueueDeferredGpuOnlyReadbacks(slot);
        }
    }
    auto& rb_list = pending_ssbo_readback_[slot];
    if (rb_list.empty()) {
        pending_ssbo_has_cpu_visible_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
        if (priority_only) {
            ReclaimCompletedSlotMemory(slot);
        }
        last_rb_hash_skipped_blocks_ = 0u;
        last_rb_hash_checked_blocks_ = 0u;
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (n=0 kb=0 dirty_e=0 dirty_w=0) gw_ranges=%zu bloom_all=%d",
                          fence_ms, gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    if (priority_only && !pending_ssbo_has_cpu_visible_[slot] &&
        !pending_ssbo_has_prev_frame_read_[slot] && !pending_ssbo_has_dma_rb_[slot]) {
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (priority_skip n=%zu) gw_ranges=%zu bloom_all=%d",
                          fence_ms, rb_list.size(), gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    const bool map_epoch_changed =
        (pending_rb_map_epoch_[slot] != 0u &&
         pending_rb_map_epoch_[slot] != static_cast<uint32_t>(cur_tlb_epoch_));
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t n_rb = rb_list.size();
    // Mid-frame priority_only drains run before end-of-frame ssbo_hash_pipe_ completes.
    const bool use_gpu_hash = (!priority_only &&
                               ssbo_hash_job_count_[slot] > 0u &&
                               ssbo_hash_meta_[slot].size() == n_rb &&
                               ssbo_hash_buf_.MappedBase() != nullptr);
    if (use_gpu_hash) {
        ssbo_hash_buf_.InvalidateCpuRange(
            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase,
            static_cast<size_t>(ssbo_hash_job_count_[slot]) * 16u);
    }
    const uint32_t* hash_digests = use_gpu_hash
        ? reinterpret_cast<const uint32_t*>(ssbo_hash_buf_.MappedBase() +
                                            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase)
        : nullptr;
    auto is_cpu_visible_entry = [&](const PersistentSsboEntry& e) -> bool {
        return e.gpu_written && e.host_va[0] != 0 && !e.cpu_no_access && e.last_eff_vis_cpu_visible;
    };
    const uint32_t mid_max_cs =
        (priority_only && slot_has_mid_frame_cpu_rb_[slot].load(std::memory_order_acquire))
            ? slot_mid_rb_max_cs_[slot]
            : UINT32_MAX;
    auto is_priority_entry = [&](uint32_t idx) -> bool {
        if (idx >= ssbo_entries_.size()) return false;
        const auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.cpu_no_access) return false;
        // Explicit GPU->CPU DmaBufferCopy readbacks must never drain mid-frame before the copy
        // finishes, and must ALWAYS drain once full_gpu_rb_ready is true before any NVN fence
        // semaphore is signaled to the guest CPU.
        if ((e.dma_rb_pending_slots & static_cast<uint8_t>(1u << slot)) != 0u) {
            return full_gpu_rb_ready;
        }
        const bool prev_frame_entry = (e.cpu_read_tier & SsboReadWatcher::kTierPrevFrame) != 0u;
        if ((e.last_eff_vis_cpu_visible || prev_frame_entry) &&
            (full_gpu_rb_ready || (!e.UsesLargeShadow() && e.size <= 65536u))) {
            return true;
        }
        if (e.UsesLargeShadow()) {
            return full_gpu_rb_ready && e.tex_alias_sync && e.tex_alias_hi_off > e.tex_alias_lo_off;
        }
        // When a mid-frame CPU-visible readback cut is active, also drain all small (<= 16 KiB)
        // compute-written SSBOs whose last GPU write already completed before the mid-frame event cut.
        if (mid_max_cs != UINT32_MAX && e.size <= 16384u && !e.xfb_only &&
            e.last_gpu_write_cs_idx != UINT32_MAX && e.last_gpu_write_cs_idx <= mid_max_cs) {
            return true;
        }
        return false;
    };
    auto resolve_deferred_rb = [&](uint32_t idx, size_t cur_off, uint32_t cur_nw,
                                   size_t* out_off, uint32_t* out_nw) {
        *out_off = cur_off;
        *out_nw = cur_nw;
        if (deferred_gw_growths_.empty()) return;
        for (const auto& dg : deferred_gw_growths_) {
            if (dg.entry_idx == idx && !dg.is_absorbed_copy) {
                *out_off = dg.old_off;
                if (dg.old_words < cur_nw) *out_nw = dg.old_words;
                return;
            }
        }
    };
    uint64_t total_words = 0;
    uint64_t dirty_chunk_words = 0;
    uint64_t checked_blocks = 0;
    uint64_t skipped_blocks = 0;
    uint64_t lazy_pg_skipped_blocks = 0;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    rb_chunks_.clear();
    constexpr uint32_t kRbChunkWords = 8192u; // 32 KiB chunks aligned to 64B shadow_flags lines
    for (uint32_t rpos = 0; rpos < static_cast<uint32_t>(n_rb); ++rpos) {
        const uint32_t idx = rb_list[rpos];
        if (idx >= ssbo_entries_.size()) continue;
        if (priority_only && !is_priority_entry(idx)) continue;
        auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0) continue;
        // Guard copy-back against guest VA remap/unmap since submission (including older deferred
        // GPU-only entries enqueued on a newer slot): never read or write unmapped/remapped fastmem!
        const bool entry_epoch_stale =
            map_epoch_changed || (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch != cur_tlb_epoch_);
        const auto& writer = e.writer_map;
        if (writer.bytes) {
            if (!(e.writer_slots & (1u << slot))) continue;
            if (e.cached_meta_epoch != cur_tlb_epoch_) {
                auto current = [&](uint64_t va, uint64_t* n) {
                    return translate_span_ts ? translate_span_ts(va, n, 0u, user) : translate_va(va, user);
                };
                uint64_t span = 0ull;
                const uint64_t cpu = current(e.guest_va, &span);
                if (DescribeSsboWriter(e.guest_va, writer.bytes, cpu, span, current) != writer) continue;
            }
        } else if (entry_epoch_stale && e.cached_cpu_va != 0ull &&
                   translate_va(e.guest_va, user) != e.cached_cpu_va) {
            continue;
        }
        if (e.tex_alias_sync && e.tex_alias_last_frame != 0u &&
            cur_frame > e.tex_alias_last_frame + 60u) {
            e.tex_alias_sync = false;
            e.tex_alias_lo_off = UINT32_MAX;
            e.tex_alias_hi_off = 0u;
        }
        const bool is_dormant_flush =
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 60u < cur_frame);
        const bool large_subrange_alias =
            e.UsesLargeShadow() && e.tex_alias_sync && e.tex_alias_hi_off > e.tex_alias_lo_off;
        const bool lazy_page_skip =
            !force_flush_all_deferred && !is_dormant_flush && (!priority_only || large_subrange_alias) &&
            IsLazyGpuOnlyPageSkipEligible(LazyGpuOnlyState{
                .read_watcher_active = HasActiveReadWatcher(),
                .allow_passive_ovl = passive_overlap_active_,
                .capture_active = capture_reads_ != nullptr,
                .sync_mode = frame_hot_cfg_.sync_mode,
                .readback_preempt = frame_hot_cfg_.readback_preempt,
                .gpu_written = e.gpu_written,
                .host_va0 = e.host_va[0],
                .cpu_no_access = e.cpu_no_access,
                .last_eff_vis_cpu_visible = e.last_eff_vis_cpu_visible,
                .feedback_osc_locked = e.feedback_osc_locked,
                .cpu_read_tier = e.cpu_read_tier,
                .tex_alias_sync = large_subrange_alias ? false : e.tex_alias_sync,
                .last_dma_copy_rb_frame = e.last_dma_copy_rb_frame,
                .size = e.size,
                .gw_drain_count = e.gw_drain_count,
                .last_cpu_write_frame = 0u,
                .cur_frame = cur_frame,
            });
        auto page_is_tex_aliased = [&](uint32_t page_idx) -> bool {
            if (!large_subrange_alias) return false;
            const uint32_t pg_lo = page_idx << kLargeSsboPageShift;
            const uint32_t pg_hi = pg_lo + kLargeSsboPageBytes;
            return pg_hi > e.tex_alias_lo_off && pg_lo < e.tex_alias_hi_off;
        };
        if (e.UsesLargeShadow()) {
            if (!e.large_shadow) continue;
            const uint32_t total_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            const uint32_t entry_total_words = e.size / 4u;
            if (use_gpu_hash) {
                const auto& hm = ssbo_hash_meta_[slot][rpos];
                if (hm.entry_idx == idx && hm.host_off == e.host_off[0] &&
                    hm.word_count == UINT32_MAX - 1u && hm.block_count == total_pages &&
                    hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                    size_t pcur = 0u;
                    for (uint32_t p = 0u; p < total_pages; ++p) {
                        const uint32_t woff = p << kSsboHashBlockShift;
                        if (woff >= entry_total_words) break;
                        const uint32_t wcnt = (entry_total_words - woff < kLargeSsboPageWords)
                                                  ? (entry_total_words - woff) : kLargeSsboPageWords;
                        if (wcnt == 0u) continue;
                        if ((lazy_page_skip || (priority_only && large_subrange_alias)) &&
                            !page_is_tex_aliased(p) &&
                            (!e.IsPage16kRecentlyCpuDirty(p >> 2u, cur_frame) || priority_only)) {
                            __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                            ++lazy_pg_skipped_blocks;
                            continue;
                        }
                        const uint32_t job_i = hm.first_job + p;
                        const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                        ++checked_blocks;
                        LargeSsboPageShadow* pg = nullptr;
                        while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                            ++pcur;
                        }
                        if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                            pg = e.large_shadow->pages[pcur].get();
                            ++pcur;
                        }
                        if (pg != nullptr) {
                            total_words += pg->word_count;
                            const auto& bh = pg->block_hash;
                            if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                                bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                                ++skipped_blocks;
                                continue;
                            }
                            rb_chunks_.push_back({idx, rpos, woff, pg->word_count, job_i, 0u, e.host_off[0]});
                            dirty_chunk_words += pg->word_count;
                        } else {
                            const bool have_pg_hash = (p < e.large_shadow->page_gpu_hashes.size());
                            if (have_pg_hash) {
                                const auto& ph = e.large_shadow->page_gpu_hashes[p];
                                if (ph.valid && ph.h[0] == gh[0] && ph.h[1] == gh[1] &&
                                    ph.h[2] == gh[2] && ph.h[3] == gh[3]) {
                                    ++skipped_blocks;
                                    continue;
                                }
                            }
                            const uint32_t len_b = wcnt * 4u;
                            const SsboBlockDigest zero_dg = ZeroPageSsboBlockDigest(wcnt);
                            const bool known_zero_init =
                                e.large_shadow->HasInitPageHash(p) &&
                                e.large_shadow->init_page_hashes[p] == ZeroPageInitHash(len_b) &&
                                have_pg_hash && e.large_shadow->page_gpu_hashes[p].valid &&
                                e.large_shadow->page_gpu_hashes[p].h[0] == zero_dg.h[0] &&
                                e.large_shadow->page_gpu_hashes[p].h[1] == zero_dg.h[1] &&
                                e.large_shadow->page_gpu_hashes[p].h[2] == zero_dg.h[2] &&
                                e.large_shadow->page_gpu_hashes[p].h[3] == zero_dg.h[3];
                            bool created = false;
                            if (known_zero_init) {
                                pg = e.large_shadow->EnsurePage(p, entry_total_words, nullptr, &created,
                                                                cur_frame, nullptr);
                            } else {
                                alignas(16) uint8_t guest_pg[kLargeSsboPageBytes];
                                std::memset(guest_pg, 0, sizeof(guest_pg));
                                if (fastmem_base != nullptr && (translate_span_ts != nullptr || translate_va != nullptr)) {
                                    auto read_span_rb = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                                        if (translate_span_ts != nullptr) return translate_span_ts(g, out_c, 0u, user);
                                        *out_c = 0x1000ull - (g & 0xFFFull);
                                        return translate_va(g, user);
                                    };
                                    (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span_rb, guest_pg);
                                }
                                pg = e.large_shadow->EnsurePage(p, entry_total_words, nullptr, &created,
                                                                cur_frame, guest_pg);
                            }
                            if (created) ++pcur;
                            if (pg != nullptr && pg->word_count > 0u) {
                                total_words += pg->word_count;
                                rb_chunks_.push_back({idx, rpos, woff, pg->word_count, job_i, 0u, e.host_off[0]});
                                dirty_chunk_words += pg->word_count;
                            }
                        }
                    }
                    continue;
                }
            }
            if (e.large_shadow->pages.empty()) continue;
            const auto& pages = e.large_shadow->pages;
            const uint32_t npages = static_cast<uint32_t>(pages.size());
            bool hash_ok = false;
            uint32_t first_job = 0u;
            if (use_gpu_hash) {
                const auto& hm = ssbo_hash_meta_[slot][rpos];
                if (hm.entry_idx == idx && hm.host_off == e.host_off[0] &&
                    hm.word_count == UINT32_MAX && hm.block_count == npages &&
                    hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                    hash_ok = true;
                    first_job = hm.first_job;
                }
            }
            for (uint32_t pi = 0u; pi < npages; ++pi) {
                const auto* pg = pages[pi].get();
                if (!pg || pg->word_count == 0u) continue;
                if ((lazy_page_skip || (priority_only && large_subrange_alias)) &&
                    !page_is_tex_aliased(pg->page_idx) &&
                    (!e.IsPage16kRecentlyCpuDirty(pg->page_idx >> 2u, cur_frame) || priority_only)) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                    ++lazy_pg_skipped_blocks;
                    continue;
                }
                total_words += pg->word_count;
                uint32_t job_i = UINT32_MAX;
                if (hash_ok) {
                    job_i = first_job + pi;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = pg->block_hash;
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                }
                rb_chunks_.push_back({idx, rpos, pg->page_idx << kSsboHashBlockShift, pg->word_count, job_i, 0u, e.host_off[0]});
                dirty_chunk_words += pg->word_count;
            }
            continue;
        }
        if (e.shadow_words.empty()) continue;
        const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
        if (e.gpu_words.size() != nwords) {
            e.gpu_words = e.shadow_words;
            e.block_hashes.clear();
        }
        if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
        size_t rb_host_off = e.host_off[0];
        uint32_t rb_nwords = nwords;
        resolve_deferred_rb(idx, e.host_off[0], nwords, &rb_host_off, &rb_nwords);
        total_words += rb_nwords;
        const bool entry_is_dma_copy_rb =
            (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame + 1u >= cur_frame);
        uint64_t edited_pages = 0;
        // A split writer has no common CPU base. For those rare dormant
        // drains collect at most one physical page per guest 4 KiB fragment.
        uint32_t split_edits[1 + (StorageSpan::kMaxShadow >> kLargeSsboPageShift)];
        uint32_t split_count = 0;
        if (is_dormant_flush && !entry_is_dma_copy_rb && rb_nwords > 0u) {
            // The flat shadow covers at most 512 KiB (33 CPU dirty pages
            // including misalignment). An edit can explain a dirty bit in
            // another 4 KiB block, but only on the very same backing page.
            const uint64_t cpu_base = writer.Base();
            const bool linear = writer.Linear() && cpu_base && writer.bytes / 4u >= rb_nwords;
            uint64_t last_fragment = UINT64_MAX;
            const uint32_t* d_host_w = reinterpret_cast<const uint32_t*>(pool_base + rb_host_off);
            uint32_t d_col = 0u;
            bool replaced = false;
            uint64_t d_sg = 0ull, d_se = 0ull, d_sc = 0ull;
            for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                const uint8_t fl = e.shadow_flags[wi];
                if ((fl & kSsboWordForceDmaReadback) != 0u) continue;
                // Mapping changes were checked above. Reuse inside a still-live
                // mapping needs a writer conflict, not a count of edited words.
                if ((fl & kSsboWordDeferredReuse) != 0u) {
                    replaced = true;
                    break;
                }
                if (fl & kSsboWordDeferredCpuWrote) {
                    if (linear) {
                        const uint64_t page = (cpu_base + 4ull * wi) >> cpu::kDirtyPageShift;
                        edited_pages |= 1ull << (page - (cpu_base >> cpu::kDirtyPageShift));
                    } else if (!writer.Linear() && wi < writer.bytes / 4u) {
                        const uint64_t va = e.guest_va + 4ull * wi;
                        const uint64_t fragment = va >> kLargeSsboPageShift;
                        if (fragment != last_fragment && split_count < std::size(split_edits)) {
                            last_fragment = fragment;
                            const uint64_t cpu_va = translate_va(va, user);
                            if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                                split_edits[split_count++] = static_cast<uint32_t>(cpu_va >> cpu::kDirtyPageShift);
                            }
                        }
                    }
                }
                if (d_host_w[wi] != e.gpu_words[wi]) {
                    if ((fl & kSsboWordCpuWrote) != 0u) {
                        ++d_col;
                    } else {
                        const uint64_t gva = e.guest_va + static_cast<uint64_t>(wi) * 4ull;
                        if (gva < d_sg || gva + 4ull > d_se) {
                            if (translate_span_ts != nullptr) {
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(gva, &cg, 0u, user);
                                if (c >= 0x100000ull && c < 0x4000000000ull && cg >= 4ull) {
                                    d_sg = gva;
                                    d_se = gva + cg;
                                    d_sc = c;
                                } else {
                                    d_sg = gva;
                                    d_se = (gva & ~0xFFFull) + 0x1000ull;
                                    d_sc = 0ull;
                                }
                            } else {
                                const uint64_t pg = gva & ~0xFFFull;
                                const uint64_t c = translate_va(pg, user);
                                d_sg = pg;
                                d_se = pg + 0x1000ull;
                                d_sc = (c >= 0x100000ull && c < 0x4000000000ull) ? (c & ~0xFFFull) : 0ull;
                            }
                        }
                        if (d_sc != 0ull) {
                            uint32_t cg = 0u;
                            std::memcpy(&cg, fastmem_mut + d_sc + (gva - d_sg), 4u);
                            if (cg != e.shadow_words[wi] && cg != d_host_w[wi]) {
                                ++d_col;
                            }
                        }
                    }
                }
                if (d_col >= 4u) break;
            }
            if (replaced || d_col) {
                edited_pages = 0;
                split_count = 0;
            }
            if (replaced || d_col >= 4u) {
                bool d_has_force = false;
                for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                    if ((e.shadow_flags[wi] & kSsboWordForceDmaReadback) != 0u) {
                        d_has_force = true;
                        break;
                    }
                }
                if (!d_has_force) {
                    std::memcpy(e.gpu_words.data(), d_host_w, static_cast<size_t>(rb_nwords) * 4u);
                    for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                        e.shadow_flags[wi] &= static_cast<uint8_t>(
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboDeferredMask));
                    }
                    e.block_hashes.clear();
                    e.rb_from_deferred = 0u;
                    continue;
                }
            }
        }
        auto enqueue_flat = [&](uint32_t off, uint32_t count, uint32_t job) {
            uint32_t mask = 0;
            if (edited_pages) {
                const uint64_t base = writer.Base();
                const uint64_t start = (base + 4ull * off) >> cpu::kDirtyPageShift;
                mask = static_cast<uint32_t>(edited_pages >> (start - (base >> cpu::kDirtyPageShift)));
            } else if (split_count) {
                // Resolve once before dispatching workers. Neighbouring fragments
                // can map far apart, or onto the same dirty page in reverse order.
                static_assert((kRbChunkWords * 4u >> kLargeSsboPageShift) + 1u <= 32u);
                const uint64_t start = e.guest_va + 4ull * off;
                const uint64_t limit = e.guest_va + std::min((off + count) * 4u, writer.bytes);
                uint32_t bit = 1;
                for (uint64_t va = start; va < limit; bit <<= 1) {
                    const uint64_t next = std::min<uint64_t>(
                        limit, (va | (kLargeSsboPageBytes - 1u)) + 1u);
                    const uint64_t cpu_va = translate_va(va, user);
                    if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                        const uint32_t page = static_cast<uint32_t>(cpu_va >> cpu::kDirtyPageShift);
                        if (std::find(split_edits, split_edits + split_count, page) != split_edits + split_count &&
                            (translate_va(next - 1u, user) >> cpu::kDirtyPageShift) == page) mask |= bit;
                    }
                    va = next;
                }
            }
            rb_chunks_.push_back({idx, rpos, off, count, job, mask, rb_host_off});
        };
        if (use_gpu_hash) {
            const auto& hm = ssbo_hash_meta_[slot][rpos];
            if (hm.entry_idx == idx && hm.host_off == rb_host_off &&
                hm.word_count == rb_nwords && hm.block_count > 0u &&
                hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                if (e.block_hashes.size() != hm.block_count) {
                    e.block_hashes.assign(hm.block_count, SsboBlockDigest{});
                }
                for (uint32_t b = 0u; b < hm.block_count; ++b) {
                    if (lazy_page_skip && !e.IsPage16kRecentlyCpuDirty(b >> 2u, cur_frame)) {
                        __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                        ++lazy_pg_skipped_blocks;
                        continue;
                    }
                    const uint32_t job_i = hm.first_job + b;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = e.block_hashes[b];
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                    const uint32_t off = b << kSsboHashBlockShift;
                    const uint32_t cnt = (rb_nwords - off < kSsboHashBlockWords) ? (rb_nwords - off) : kSsboHashBlockWords;
                    enqueue_flat(off, cnt, job_i);
                    dirty_chunk_words += cnt;
                }
                continue;
            }
        }
        if (!e.block_hashes.empty()) e.block_hashes.clear();
        if (lazy_page_skip) {
            constexpr uint32_t kPg16Words = 4096u;
            for (uint32_t off = 0u; off < rb_nwords; off += kPg16Words) {
                if (!e.IsPage16kRecentlyCpuDirty(off >> 12u, cur_frame)) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                    lazy_pg_skipped_blocks += 4u;
                    continue;
                }
                const uint32_t cnt = (rb_nwords - off < kPg16Words) ? (rb_nwords - off) : kPg16Words;
                enqueue_flat(off, cnt, UINT32_MAX);
                dirty_chunk_words += cnt;
            }
        } else {
            for (uint32_t off = 0; off < rb_nwords; off += kRbChunkWords) {
                const uint32_t cnt = (rb_nwords - off < kRbChunkWords) ? (rb_nwords - off) : kRbChunkWords;
                enqueue_flat(off, cnt, UINT32_MAX);
                dirty_chunk_words += cnt;
            }
        }
    }
    last_rb_hash_checked_blocks_ = checked_blocks;
    last_rb_hash_skipped_blocks_ = skipped_blocks;
    const bool trace_rb = sync_trace::Active();
    const bool track_rb_stats = prof_log || trace_rb;
    std::vector<uint8_t> prof_dirty_flags;
    if (track_rb_stats) prof_dirty_flags.assign(n_rb, 0u);
    std::atomic<uint32_t> prof_dirty_w{0};

    const uint64_t tlb_ep_rb = cur_tlb_epoch_;
    struct WorkerTexDirty {
        uint32_t entry_idx;
        uint32_t lo;
        uint32_t hi;
    };
    std::vector<WorkerTexDirty> worker_tex_dirty[kMaxWorkers];
    auto process_chunk = [&](const RbChunk& ch, uint32_t wid, bool use_ts) {
        auto& e = ssbo_entries_[ch.entry_idx];
        const uint32_t* host_w = reinterpret_cast<const uint32_t*>(pool_base + ch.host_off) + ch.word_off;
        uint32_t* gpu_w = nullptr;
        uint32_t* shad_w = nullptr;
        uint8_t* flags_w = nullptr;
        LargeSsboPageShadow* lpg = nullptr;
        if (e.UsesLargeShadow()) {
            lpg = e.large_shadow ? e.large_shadow->FindPage(ch.word_off >> kSsboHashBlockShift) : nullptr;
            if (!lpg || ch.word_cnt > lpg->word_count) return;
            gpu_w = lpg->gpu_words;
            shad_w = lpg->shadow_words;
            flags_w = lpg->shadow_flags;
        } else {
            gpu_w = e.gpu_words.data() + ch.word_off;
            shad_w = e.shadow_words.data() + ch.word_off;
            flags_w = e.shadow_flags.data() + ch.word_off;
        }
        const uint64_t chunk_base_gva = e.guest_va + static_cast<uint64_t>(ch.word_off) * 4ull;
        // Recognize both single-buffered (period 1) and N-buffered (double/triple/quad-slot)
        // recurring GPU->CPU readback rings so coarse 16 KiB page false-sharing with adjacent
        // buffers does not drop active readbacks, while keeping one-shot / transient buffers
        // (prev == 0 or period > 4) under full post-slot CPU ABA overwrite protection.
        const bool recurring_gw =
            (e.prev_rb_enqueued_frame > 0u &&
             e.last_rb_enqueued_frame > e.prev_rb_enqueued_frame &&
             (e.last_rb_enqueued_frame - e.prev_rb_enqueued_frame) <= 4u);
        // When draining the just-submitted slot before Frame F+1 resolves (same_slot_dp),
        // gpu_submit_seq_ was just incremented to slot's submit frame (cur_frame - 1).
        // Under !concurrent_guest, entries written on this slot are safe from post-slot CPU ABA;
        // under concurrent_guest, keep full ABA protection on non-zero->zero overwrites (Frame K3)
        // while allowing 0->non-zero live GPU writebacks (e.g. initial BVH build on a shared 16 KiB
        // page, Frame K5) via per-word CAS 0->val.
        const bool same_slot_live =
            same_slot_dp && (e.last_gpu_write_frame != 0u) &&
            (e.last_gpu_write_frame >= static_cast<uint32_t>(gpu_submit_seq_));
        const bool drained_this_frame = !concurrent_guest && same_slot_live;
        const bool active_this_frame = (e.last_used_frame >= cur_frame) || drained_this_frame || recurring_gw;
        const bool gpu_active_this_frame = (e.last_gpu_write_frame >= cur_frame) || drained_this_frame || recurring_gw;
        const bool is_dma_copy_rb =
            (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame + 1u >= cur_frame);
        const bool entry_dormant_rb =
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 60u < cur_frame);
        const bool stale_deferred_rb =
            entry_dormant_rb ||
            (e.rb_from_deferred != 0u) ||
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 2u < cur_frame);
        bool cur_sub_hits_shader = false;
        // Even a single shadow block may cross a CPU page boundary.
        // Keep the fallback evidence for each backing page separate.
        uint64_t local_edits[2]{};
        auto disjoint_on_page = [&](uint64_t page, uint64_t gva) {
            if (local_edits[0] == page || local_edits[1] == page) return true;
            if (!ch.edited_pages) return false;
            const uint64_t bit = e.writer_map.Linear()
                ? page - ((e.writer_map.Base() + 4ull * ch.word_off) >> cpu::kDirtyPageShift)
                : (gva >> kLargeSsboPageShift) - (chunk_base_gva >> kLargeSsboPageShift);
            return bit < 32u && (ch.edited_pages & (1u << bit));
        };
        uint64_t span_gva = 0;
        uint64_t span_end = 0;
        uint64_t span_cpu = 0;
        if (tlb_ep_rb != 0ull && e.cached_tlb_epoch == tlb_ep_rb &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            e.cached_contig >= 4ull) {
            span_gva = e.guest_va;
            span_end = e.guest_va + e.cached_contig;
            span_cpu = e.cached_cpu_va;
        }
        uint32_t dirty_w_local = 0;
        uint32_t chunk_gpu_min_w = UINT32_MAX;
        uint32_t chunk_gpu_max_w = 0u;
        uint64_t marked_page = UINT64_MAX;
        auto ensure_span = [&](uint64_t gva, uint32_t len) {
            if (gva >= span_gva && gva + len <= span_end) return;
            if (use_ts) {
                uint64_t contig = 0;
                const uint64_t c = translate_span_ts(gva, &contig, wid, user);
                if (c >= 0x100000ull && c < 0x4000000000ull && contig >= 4ull) {
                    span_gva = gva;
                    span_end = gva + contig;
                    span_cpu = c;
                } else {
                    span_gva = gva;
                    span_end = (gva & ~0xFFFull) + 0x1000ull;
                    span_cpu = 0ull;
                }
            } else {
                const uint64_t pg_gva = gva & ~0xFFFull;
                const uint64_t c = translate_va(pg_gva, user);
                span_gva = pg_gva;
                span_end = pg_gva + 0x1000ull;
                span_cpu = (c >= 0x100000ull && c < 0x4000000000ull) ? (c & ~0xFFFull) : 0ull;
            }
        };
        auto process_word = [&](uint32_t lw) {
            if (lw < chunk_gpu_min_w) chunk_gpu_min_w = lw;
            if (lw + 1u > chunk_gpu_max_w) chunk_gpu_max_w = lw + 1u;
            const uint32_t val = host_w[lw];
            const bool force_dma = (flags_w[lw] & kSsboWordForceDmaReadback) != 0u;
            flags_w[lw] |= kSsboWordGpuWrote;
            gpu_w[lw] = val;
            const bool cpu_wrote = (flags_w[lw] & kSsboWordCpuWrote) != 0u;
            const bool cpu_zero = (flags_w[lw] & kSsboWordCpuZeroReset) != 0u;
            flags_w[lw] &= static_cast<uint8_t>(
                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordForceDmaReadback | kSsboDeferredMask));
            if (force_dma || (!cpu_wrote && (!cpu_zero || active_this_frame))) {
                const uint64_t gva = chunk_base_gva + static_cast<uint64_t>(lw) * 4ull;
                if (!force_dma && cur_sub_hits_shader && OverlapsExactShaderSpan(gva, gva + 4ull)) {
                    return;
                }
                ensure_span(gva, 4u);
                if (span_cpu != 0ull) {
                    const uint64_t address = span_cpu + (gva - span_gva);
                    if (force_dma || is_dma_copy_rb) {
                        ++dirty_w_local;
                        shad_w[lw] = val;
                        std::memcpy(fastmem_mut + address, &val, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        if (page != marked_page) {
                            cpu::MarkGuestGpuReadbackPages(written, address, 4);
                            marked_page = page;
                        }
                    } else if (concurrent_guest && (address & 3ull) == 0ull) {
                        // Never overwrite a Guest CPU Frame F/F+1 write (including 0-resets or transient
                        // buffer reuse such as 1.0f -> GPU 0.0f -> CPU 1.0f) on a page dirtied after
                        // prev_s when the GPU is no longer writing this entry in Frame F; keep
                        // gpu_active_this_frame buffers draining normally so every-frame GPU readbacks
                        // (e.g. luminance/exposure) never lose updates.
                        uint32_t expected = shad_w[lw];
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        // One-shot CPU-visible / first-drain 0->non-zero GPU writes (e.g. BVH compactedSize
                        // query headers sharing a 16 KiB dirty page with heap/allocator metadata) MUST still
                        // drain via atomic CAS 0->val even if Frame F+1 already rotated cur_dirty_ring_idx_
                        // (same_slot_dp == false) before prev_slot's fence completed: the deferred completion
                        // semaphore/syncpoint has not signaled yet, and atomic CAS still preserves any
                        // concurrent non-zero Guest CPU write to the same word.
                        const bool zero_to_nz_live =
                            (!entry_dormant_rb || disjoint_on_page(page, gva)) &&
                            (same_slot_live || e.last_eff_vis_cpu_visible || e.gw_drain_count == 0u ||
                             (!HasActiveReadWatcher() && e.size <= 65536u)) &&
                            (expected == 0u) && (val != 0u);
                        const bool cpu_dirty_new =
                            is_page_cpu_dirty_post_prev(page) &&
                            ((expected == 0u && val != 0u && !active_this_frame && !zero_to_nz_live) ||
                             (expected != 0u && val == 0u && !gpu_active_this_frame));
                        if (!cpu_dirty_new &&
                            __atomic_compare_exchange_n(reinterpret_cast<uint32_t*>(fastmem_mut + address),
                                                        &expected, val, false,
                                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (expected == val) {
                            // Mid-frame inline marker drain already wrote `val` into guest RAM; keep shadow synced.
                            shad_w[lw] = val;
                        }
                    } else {
                        uint32_t cur_guest = 0;
                        std::memcpy(&cur_guest, fastmem_mut + address, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        const bool zero_to_nz_live_nc =
                            (!entry_dormant_rb || disjoint_on_page(page, gva)) &&
                            (same_slot_live || e.last_eff_vis_cpu_visible || e.gw_drain_count == 0u ||
                             (!HasActiveReadWatcher() && e.size <= 65536u)) &&
                            (shad_w[lw] == 0u) && (val != 0u);
                        const bool cpu_dirty_new =
                            is_page_cpu_dirty_post_prev(page) &&
                            ((shad_w[lw] == 0u && val != 0u && !active_this_frame && !zero_to_nz_live_nc) ||
                             (shad_w[lw] != 0u && val == 0u && !gpu_active_this_frame));
                        if (!cpu_dirty_new && cur_guest == shad_w[lw]) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            std::memcpy(fastmem_mut + address, &val, 4);
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (cur_guest == val) {
                            shad_w[lw] = val;
                        }
                    }
                }
            }
        };
        // Diff post-GPU ssbo_pool_ against exact pre-GPU state (gpu_words): only words actually modified
        // by this completed frame's GPU work are candidates for readback, and Guest CPU non-zero writes
        // or freed/reused VA regions are never clobbered.
#ifdef __AVX2__
        auto process_vec8 = [&](uint32_t base, __m256i hv, unsigned diff_mask) {
            if (!cur_sub_hits_shader && diff_mask == 0xFFu) {
                if (base < chunk_gpu_min_w) chunk_gpu_min_w = base;
                if (base + 8u > chunk_gpu_max_w) chunk_gpu_max_w = base + 8u;
                uint64_t f8 = 0;
                std::memcpy(&f8, flags_w + base, 8);
                const bool all_force = ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull);
                const bool any_force = ((f8 & 0x0808080808080808ull) != 0ull);
                if (all_force || (!any_force && (f8 & 0x0606060606060606ull) == 0ull)) {
                    const bool force_vec = all_force || is_dma_copy_rb;
                    const uint64_t gva0 = chunk_base_gva + static_cast<uint64_t>(base) * 4ull;
                    ensure_span(gva0, 32u);
                    if (span_cpu != 0ull && gva0 >= span_gva && gva0 + 32ull <= span_end) {
                        const uint64_t addr0 = span_cpu + (gva0 - span_gva);
                        const uint64_t p0_chk = addr0 >> cpu::kDirtyPageShift;
                        const uint64_t p1_chk = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                        const bool page_cpu_dirty = !force_vec && !gpu_active_this_frame &&
                            (is_page_cpu_dirty_post_prev(p0_chk) ||
                             (p1_chk != p0_chk && is_page_cpu_dirty_post_prev(p1_chk)));
                        if (page_cpu_dirty) {
                            // Fall through to scalar process_word so cpu_dirty_new guards 0-resets!
                        } else if (!concurrent_guest || force_vec) {
                            bool ok_write = force_vec;
                            if (!ok_write) {
                                const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                                const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                                const unsigned eq = static_cast<unsigned>(
                                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                                ok_write = (eq == 0xFFu);
                            }
                            if (ok_write) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(shad_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(fastmem_mut + addr0), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                dirty_w_local += 8u;
                                const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                if (p0 != marked_page || p1 != marked_page) {
                                    cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                    marked_page = p1;
                                }
                                return;
                            }
                        } else if ((addr0 & 7ull) == 0ull) {
                            // AVX2 pre-filter + 4x 64-bit CAS avoids scalar 32-bit LOCK traffic
                            // while remaining 100% race-safe against concurrent Guest CPU writes.
                            const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                            const unsigned eq = static_cast<unsigned>(
                                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                            if (eq == 0u) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                return;
                            }
                            if (eq == 0xFFu) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                uint64_t hq[4], sq[4];
                                std::memcpy(hq, host_w + base, 32u);
                                std::memcpy(sq, shad_w + base, 32u);
                                auto* dst64 = reinterpret_cast<uint64_t*>(fastmem_mut + addr0);
                                uint32_t ok_words = 0u;
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    uint64_t exp64 = sq[qi];
                                    if (__atomic_compare_exchange_n(dst64 + qi, &exp64, hq[qi], false,
                                                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                        std::memcpy(shad_w + base + qi * 2u, &hq[qi], 8u);
                                        ok_words += 2u;
                                    } else {
                                        // Partial 64-bit contention: fall back to 32-bit CAS for these 2 words.
                                        auto* dst32 = reinterpret_cast<uint32_t*>(dst64 + qi);
                                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                            const uint32_t lw = base + qi * 2u + sub;
                                            uint32_t exp32 = shad_w[lw];
                                            if (__atomic_compare_exchange_n(dst32 + sub, &exp32, host_w[lw], false,
                                                                            __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                                shad_w[lw] = host_w[lw];
                                                ++ok_words;
                                            }
                                        }
                                    }
                                }
                                if (ok_words > 0u) {
                                    dirty_w_local += ok_words;
                                    const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                    const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                    if (p0 != marked_page || p1 != marked_page) {
                                        cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                        marked_page = p1;
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            for (unsigned m = diff_mask; m; m &= m - 1u) {
                process_word(base + static_cast<uint32_t>(__builtin_ctz(m)));
            }
        };
        auto flags8_force_mask = [](uint64_t f8) -> unsigned {
            if ((f8 & 0x0808080808080808ull) == 0ull) return 0u;
            if ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull) return 0xFFu;
            unsigned m = 0u;
            for (unsigned b = 0; b < 8u; ++b) {
                if (((f8 >> (b * 8u)) & kSsboWordForceDmaReadback) != 0u) m |= (1u << b);
            }
            return m;
        };
#endif
        for (uint32_t sub_w0 = 0u; sub_w0 < ch.word_cnt; sub_w0 += 1024u) {
            const uint32_t sub_w1 = (ch.word_cnt - sub_w0 < 1024u) ? ch.word_cnt : (sub_w0 + 1024u);
            const uint64_t sub_gva0 = chunk_base_gva + static_cast<uint64_t>(sub_w0) * 4ull;
            const uint64_t sub_gva1 = chunk_base_gva + static_cast<uint64_t>(sub_w1) * 4ull;
            cur_sub_hits_shader = OverlapsExactShaderSpan(sub_gva0, sub_gva1);
            bool sub_post_dirty = false;
            if (!is_dma_copy_rb && !stale_deferred_rb && HasDirtyPageTracking()) {
                ensure_span(sub_gva0, 4u);
                if (span_cpu != 0ull) {
                    const uint64_t a0 = span_cpu + (sub_gva0 - span_gva);
                    const uint64_t p0 = a0 >> cpu::kDirtyPageShift;
                    sub_post_dirty = is_page_cpu_dirty_post_prev(p0);
                    if (!sub_post_dirty && (sub_gva1 - sub_gva0) > 4ull) {
                        const uint64_t last_g = sub_gva1 - 4ull;
                        ensure_span(last_g, 4u);
                        if (span_cpu != 0ull) {
                            const uint64_t p1 = (span_cpu + (last_g - span_gva)) >> cpu::kDirtyPageShift;
                            if (p1 != p0) sub_post_dirty = is_page_cpu_dirty_post_prev(p1);
                        }
                    }
                }
            }
            local_edits[0] = local_edits[1] = 0;
            bool deferred_edit = false;
            if (!is_dma_copy_rb && (stale_deferred_rb || sub_post_dirty)) {
                uint32_t cpu_gpu_collisions = 0u;
                bool replaced = false;
                for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                    const uint8_t fl = flags_w[lw];
                    if ((fl & kSsboWordForceDmaReadback) != 0u) continue;
                    if (stale_deferred_rb && (fl & kSsboDeferredMask)) {
                        if (fl & kSsboWordDeferredReuse) {
                            replaced = true;
                            break;
                        }
                        deferred_edit = true;
                        if (entry_dormant_rb && !ch.edited_pages) {
                            const uint64_t va = sub_gva0 + 4ull * (lw - sub_w0);
                            ensure_span(va, 4u);
                            if (span_cpu) {
                                const uint64_t page = (span_cpu + (va - span_gva)) >> cpu::kDirtyPageShift;
                                if (!local_edits[0]) local_edits[0] = page;
                                else if (local_edits[0] != page) local_edits[1] = page;
                            }
                        }
                    }
                    if (host_w[lw] != gpu_w[lw]) {
                        if ((fl & kSsboWordCpuWrote) != 0u) {
                            if (++cpu_gpu_collisions >= 4u) break;
                        } else {
                            const uint64_t gva = chunk_base_gva + static_cast<uint64_t>(lw) * 4ull;
                            ensure_span(gva, 4u);
                            if (span_cpu != 0ull) {
                                uint32_t cg = 0u;
                                std::memcpy(&cg, fastmem_mut + span_cpu + (gva - span_gva), 4u);
                                if (cg != shad_w[lw] && cg != host_w[lw]) {
                                    if (++cpu_gpu_collisions >= 4u) break;
                                }
                            }
                        }
                    }
                }
                // CPU runs can bracket the GPU payload without touching it.
                // In that case a dirty page alone must not veto the per-word
                // compare/exchange, even on a late drain.
                if (cpu_gpu_collisions) local_edits[0] = local_edits[1] = 0;
                if (replaced || cpu_gpu_collisions >= 4u) {
                    for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                        if ((flags_w[lw] & kSsboWordForceDmaReadback) != 0u) {
                            process_word(lw);
                        } else {
                            gpu_w[lw] = host_w[lw];
                            flags_w[lw] &= static_cast<uint8_t>(
                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboDeferredMask));
                        }
                    }
                    continue;
                }
            }
            uint32_t wi = sub_w0;
#ifdef __AVX2__
            for (; sub_w1 - wi >= 16u; wi += 16u) {
                if (wi + 64u < sub_w1) {
                    _mm_prefetch(reinterpret_cast<const char*>(host_w + wi + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(gpu_w + wi + 64u), _MM_HINT_T0);
                }
                uint64_t f0 = 0, f1 = 0;
                std::memcpy(&f0, flags_w + wi, 8);
                std::memcpy(&f1, flags_w + wi + 8u, 8);
                const bool any_force = (((f0 | f1) & 0x0808080808080808ull) != 0ull);
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi + 8u));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi + 8u));
                const __m256i x01 = _mm256_or_si256(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
                if (!any_force && _mm256_testz_si256(x01, x01)) continue;
                const unsigned d0 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a0, b0))))) |
                                    (any_force ? flags8_force_mask(f0) : 0u);
                const unsigned d1 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))))) |
                                    (any_force ? flags8_force_mask(f1) : 0u);
                if (d0 != 0u) process_vec8(wi, a0, d0);
                if (d1 != 0u) process_vec8(wi + 8u, a1, d1);
            }
#endif
            for (; wi < sub_w1; ++wi) {
                if (host_w[wi] != gpu_w[wi] || (flags_w[wi] & kSsboWordForceDmaReadback) != 0u) {
                    process_word(wi);
                }
            }
            if (deferred_edit) {
                for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                    flags_w[lw] &= static_cast<uint8_t>(~kSsboDeferredMask);
                }
            }
        }
        if (ch.hash_job_idx != UINT32_MAX && hash_digests != nullptr) {
            const uint32_t* gh = hash_digests + static_cast<size_t>(ch.hash_job_idx) * 4u;
            if (lpg != nullptr) {
                lpg->block_hash.h[0] = gh[0];
                lpg->block_hash.h[1] = gh[1];
                lpg->block_hash.h[2] = gh[2];
                lpg->block_hash.h[3] = gh[3];
                lpg->block_hash.valid = true;
                if (e.large_shadow && lpg->page_idx < e.large_shadow->page_gpu_hashes.size()) {
                    e.large_shadow->page_gpu_hashes[lpg->page_idx] = lpg->block_hash;
                }
            } else {
                const uint32_t blk = ch.word_off >> kSsboHashBlockShift;
                if (blk < e.block_hashes.size()) {
                    auto& bh = e.block_hashes[blk];
                    bh.h[0] = gh[0];
                    bh.h[1] = gh[1];
                    bh.h[2] = gh[2];
                    bh.h[3] = gh[3];
                    bh.valid = true;
                }
            }
        }
        if (chunk_gpu_min_w < chunk_gpu_max_w) {
            const uint32_t min_b = (ch.word_off + chunk_gpu_min_w) * 4u;
            const uint32_t max_b = (ch.word_off + chunk_gpu_max_w) * 4u;
            if (e.tex_alias_sync) {
                worker_tex_dirty[wid & 3u].push_back({ch.entry_idx, min_b, max_b});
            }
            uint32_t cur_min = __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED);
            while (min_b < cur_min &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_min_off, &cur_min, min_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            uint32_t cur_max = __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED);
            while (max_b > cur_max &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_max_off, &cur_max, max_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        }
        if (track_rb_stats && dirty_w_local > 0u) {
            __atomic_store_n(&prof_dirty_flags[ch.rb_pos], 1u, __ATOMIC_RELAXED);
            prof_dirty_w.fetch_add(dirty_w_local, std::memory_order_relaxed);
        }
    };

    const uint32_t n_chunks = static_cast<uint32_t>(rb_chunks_.size());
    if (allow_parallel && dirty_chunk_words >= 4096ull && n_chunks >= 2u && translate_span_ts != nullptr) {
        struct RbCtx {
            const RbChunk* chunks;
            uint32_t count;
            uint32_t batch;
            std::atomic<uint32_t> next{0};
            decltype(&process_chunk) fn;
        } rctx{rb_chunks_.data(), n_chunks, (n_chunks >= 32u) ? 4u : 1u, {0}, &process_chunk};
        RunParallelFor(
            16u,
            [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                auto* c = static_cast<RbCtx*>(u);
                const uint32_t w = wid & 3u;
                const uint32_t bsz = c->batch;
                for (;;) {
                    const uint32_t c0 = c->next.fetch_add(bsz, std::memory_order_relaxed);
                    if (c0 >= c->count) break;
                    const uint32_t c1 = (c0 + bsz < c->count) ? (c0 + bsz) : c->count;
                    for (uint32_t ci = c0; ci < c1; ++ci) {
                        (*c->fn)(c->chunks[ci], w, true);
                    }
                }
            },
            &rctx);
    } else {
        for (const auto& ch : rb_chunks_) {
            process_chunk(ch, 0u, false);
        }
    }
    uint32_t dirty_e = 0u;
    if (track_rb_stats) {
        for (uint8_t f : prof_dirty_flags) dirty_e += f;
    }
    if (prof_log) {
        const double rb_ms = static_cast<double>(platform::NowNs() - trb0) / 1e6;
        platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=%.2f ms (n=%zu kb=%llu dirty_e=%u dirty_w=%u hash_skip=%llu/%llu lazy_pg=%llu) gw_ranges=%zu bloom_all=%d",
                      fence_ms, rb_ms, n_rb,
                      static_cast<unsigned long long>((total_words * 4ull) >> 10),
                      dirty_e,
                      prof_dirty_w.load(std::memory_order_relaxed),
                      static_cast<unsigned long long>(skipped_blocks),
                      static_cast<unsigned long long>(checked_blocks),
                      static_cast<unsigned long long>(lazy_pg_skipped_blocks),
                      gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
    }
    if (trace_rb) {
        sync_trace::Record(
            sync_trace::Kind::ReadbackPublished, gpu_submit_seq_, 0ull, static_cast<uint32_t>(n_rb),
            static_cast<uint32_t>(slot_gen_[slot]), slot,
            sync_trace::PackSpScope(0u, static_cast<uint8_t>(concurrent_guest ? 1u : 0u), 0u, 0u),
            static_cast<uint32_t>((total_words * 4ull) >> 10),
            prof_dirty_w.load(std::memory_order_relaxed),
            dirty_e,
            static_cast<uint32_t>((skipped_blocks & 0xFFFFu) | ((checked_blocks & 0xFFFFu) << 16)));
    }
    auto check_feedback_osc = [&](uint32_t idx, PersistentSsboEntry& pe) {
        if (!passive_overlap_active_) return;
        if (pe.feedback_osc_locked || pe.UsesLargeShadow() || pe.size > 16384u || pe.host_va[0] == 0) return;
        const uint32_t df = pe.last_rb_enqueued_frame - pe.prev_rb_enqueued_frame;
        if (pe.last_rb_enqueued_frame == 0u || df == 0u || df > 4u) return;
        size_t osc_off = pe.host_off[0];
        uint32_t osc_nw = pe.size / 4u;
        resolve_deferred_rb(idx, pe.host_off[0], osc_nw, &osc_off, &osc_nw);
        const uint32_t osc_bytes = osc_nw * 4u;
        const uint32_t g_min = __atomic_load_n(&pe.gpu_dirty_min_off, __ATOMIC_RELAXED);
        const uint32_t g_max = __atomic_load_n(&pe.gpu_dirty_max_off, __ATOMIC_RELAXED);
        if (g_min >= g_max || g_max > osc_bytes) return;
        const uint32_t w0 = g_min >> 2;
        const uint32_t w1 = std::min<uint32_t>(g_max >> 2, w0 + 4u);
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(pool_base + osc_off);
        double cur_sig = 0.0;
        uint32_t n_floats = 0u;
        for (uint32_t w = w0; w < w1; ++w) {
            float fv = 0.0f;
            std::memcpy(&fv, &hw[w], 4);
            if (std::isfinite(fv)) {
                const float afv = std::fabs(fv);
                if (afv >= 1e-4f && afv <= 1e5f) {
                    cur_sig += static_cast<double>(fv);
                    ++n_floats;
                }
            }
        }
        if (n_floats == 0u) return;
        // Skip locking pure single integer-valued GPU counters (e.g. 48.0 -> 96.0 indirect/culling counts)
        // that were never observed read by the guest CPU via SsboReadWatcher.
        if (n_floats == 1u && pe.cpu_read_tier == 0u &&
            cur_sig == std::floor(cur_sig) && pe.prev_drain_sig == std::floor(pe.prev_drain_sig)) {
            pe.osc_streak = 0u;
            pe.prev_drain_dir = 0;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
            return;
        }
        const double delta = cur_sig - pe.prev_drain_sig;
        const double ap = std::fabs(pe.prev_drain_sig);
        const double ac = std::fabs(cur_sig);
        const double scale = std::max(ap, ac);
        if (ap > 0.5 && ac > 0.5 && std::fabs(delta) > scale * 0.20) {
            const int8_t dir = (delta > 0.0) ? 1 : -1;
            const bool ret_ok = (pe.osc_streak == 0u) ||
                                (std::fabs(cur_sig - pe.prev2_drain_sig) <= std::fabs(delta) * 0.55);
            if (pe.prev_drain_dir != 0 && dir == -pe.prev_drain_dir && ret_ok) {
                const double min_sig = std::min(ap, ac);
                const bool strong_p2 = (min_sig > 0.5 && (scale / min_sig) >= 1.75 &&
                                        std::fabs(cur_sig - pe.prev2_drain_sig) <= std::fabs(delta) * 0.25);
                const uint32_t lock_streak = strong_p2 ? 2u : 4u;
                if (++pe.osc_streak >= lock_streak) {
                    const uint64_t wcs = pe.last_writer_cs_va;
                    if (wcs != 0ull) {
                        uint32_t total_writer_entries = 0u;
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            const auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.UsesLargeShadow() &&
                                sib.size <= 16384u && sib.last_writer_cs_va == wcs) {
                                ++total_writer_entries;
                            }
                        }
                        if (total_writer_entries > 16u) {
                            pe.osc_streak = 0u;
                            pe.prev_drain_dir = dir;
                            pe.prev2_drain_sig = pe.prev_drain_sig;
                            pe.prev_drain_sig = cur_sig;
                            return;
                        }
                    }
                    pe.feedback_osc_locked = true;
                    uint32_t siblings = 0u;
                    if (wcs != 0ull) {
                        if (!IsFeedbackOscCsVa(wcs, pe.size) && feedback_osc_cs_cnt_ < 16u) {
                            feedback_osc_cs_vas_[feedback_osc_cs_cnt_] = wcs;
                            feedback_osc_cs_sz_[feedback_osc_cs_cnt_] = pe.size;
                            ++feedback_osc_cs_cnt_;
                        }
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.feedback_osc_locked &&
                                !sib.UsesLargeShadow() && sib.size == pe.size &&
                                sib.last_writer_cs_va == wcs) {
                                sib.feedback_osc_locked = true;
                                ++siblings;
                            }
                        }
                    }
                    platform::Log("gpu_read_watch: LOCKED period-2 feedback SSBO gva=0x%llx cs=0x%llx (+%u siblings, streak=%u sig=%.4f->%.4f)",
                                  static_cast<unsigned long long>(pe.guest_va),
                                  static_cast<unsigned long long>(wcs),
                                  siblings,
                                  static_cast<unsigned>(pe.osc_streak), pe.prev_drain_sig, cur_sig);
                }
            } else {
                pe.osc_streak = 0u;
            }
            pe.prev_drain_dir = dir;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        } else {
            pe.osc_streak = 0u;
            pe.prev_drain_dir = 0;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        }
    };
    std::vector<std::pair<uint32_t, uint32_t>> tex_dirty_spans;
    std::vector<std::pair<uint64_t, uint64_t>> tex_inval_ranges;
    auto invalidate_tex_alias_spans = [&](uint32_t idx, const PersistentSsboEntry& pe) {
        if (!pe.tex_alias_sync) return;
        tex_dirty_spans.clear();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const auto& d : worker_tex_dirty[w]) {
                if (d.entry_idx == idx && d.lo < d.hi && d.hi <= pe.size) {
                    tex_dirty_spans.emplace_back(d.lo, d.hi);
                }
            }
        }
        tex_inval_ranges.clear();
        if (!tex_dirty_spans.empty()) {
            std::sort(tex_dirty_spans.begin(), tex_dirty_spans.end());
            uint32_t cur_lo = tex_dirty_spans[0].first;
            uint32_t cur_hi = tex_dirty_spans[0].second;
            for (size_t si = 1u; si < tex_dirty_spans.size(); ++si) {
                if (tex_dirty_spans[si].first <= cur_hi + 64u) {
                    if (tex_dirty_spans[si].second > cur_hi) cur_hi = tex_dirty_spans[si].second;
                } else {
                    tex_inval_ranges.emplace_back(pe.guest_va + cur_lo, static_cast<uint64_t>(cur_hi - cur_lo));
                    cur_lo = tex_dirty_spans[si].first;
                    cur_hi = tex_dirty_spans[si].second;
                }
            }
            tex_inval_ranges.emplace_back(pe.guest_va + cur_lo, static_cast<uint64_t>(cur_hi - cur_lo));
        } else {
            const uint32_t gmin = __atomic_load_n(&pe.gpu_dirty_min_off, __ATOMIC_RELAXED);
            const uint32_t gmax = __atomic_load_n(&pe.gpu_dirty_max_off, __ATOMIC_RELAXED);
            if (gmin < gmax && gmax <= pe.size) {
                tex_inval_ranges.emplace_back(pe.guest_va + gmin, static_cast<uint64_t>(gmax - gmin));
            }
        }
        if (!tex_inval_ranges.empty()) {
            if (tex_cache_.InvalidateRanges(tex_inval_ranges.data(), tex_inval_ranges.size(),
                                            /*keep_dirty_pitch_r8=*/true) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
        }
    };
    if (priority_only) {
        size_t keep_w = 0u;
        const bool compact_hash = (ssbo_hash_meta_[slot].size() == n_rb);
        const bool had_cpu_vis = pending_ssbo_has_cpu_visible_[slot];
        const uint8_t slot_bit = static_cast<uint8_t>(1u << slot);
        bool any_cpu_vis_remaining = false;
        bool any_dma_rb_remaining = false;
        for (size_t rpos = 0u; rpos < n_rb; ++rpos) {
            const uint32_t idx = rb_list[rpos];
            if (idx >= ssbo_entries_.size()) continue;
            if (is_priority_entry(idx)) {
                auto& pe = ssbo_entries_[idx];
                pe.dma_rb_pending_slots &= static_cast<uint8_t>(~slot_bit);
                pe.rb_from_deferred = 0u;
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                invalidate_tex_alias_spans(idx, pe);
                check_feedback_osc(idx, pe);
                continue;
            }
            rb_list[keep_w] = idx;
            if (compact_hash) {
                ssbo_hash_meta_[slot][keep_w] = ssbo_hash_meta_[slot][rpos];
            }
            if (had_cpu_vis && is_cpu_visible_entry(ssbo_entries_[idx])) {
                any_cpu_vis_remaining = true;
            }
            if ((ssbo_entries_[idx].dma_rb_pending_slots & slot_bit) != 0u) {
                any_dma_rb_remaining = true;
            }
            ++keep_w;
        }
        rb_list.resize(keep_w);
        if (compact_hash) {
            ssbo_hash_meta_[slot].resize(keep_w);
        }
        pending_ssbo_has_cpu_visible_[slot] = had_cpu_vis && any_cpu_vis_remaining;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = any_dma_rb_remaining;
        if (keep_w == 0u) {
            ssbo_hash_meta_[slot].clear();
            ssbo_hash_job_count_[slot] = 0u;
            // Never reclaim slot GPU allocations during mid-frame priority_only drain;
            // the full-frame fence completion will safely call ReclaimCompletedSlotMemory(slot).
        }
    } else {
        const uint8_t slot_bit = static_cast<uint8_t>(1u << slot);
        for (const uint32_t idx : rb_list) {
            if (idx < ssbo_entries_.size()) {
                auto& pe = ssbo_entries_[idx];
                pe.dma_rb_pending_slots &= static_cast<uint8_t>(~slot_bit);
                pe.rb_from_deferred = 0u;
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                invalidate_tex_alias_spans(idx, pe);
                check_feedback_osc(idx, pe);
            }
        }
        pending_ssbo_readback_[slot].clear();
        pending_ssbo_has_cpu_visible_[slot] = false;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
    }
}

void ParallelRecorder::DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                                   uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                   void* user,
                                                   TranslateSpanWorkerFn translate_span_ts,
                                                   bool prof_log,
                                                   double fence_ms,
                                                   uint64_t guest_now_ns) {
    DrainCompletedSsboReadbacksForSlot(cur_slot_, fastmem_base, translate_va, user,
                                       translate_span_ts, prof_log, fence_ms, guest_now_ns);
}

void ParallelRecorder::FinalizeOccQuerySlots() {
    if (total_occ_qslots_ == 0u || occ_query_pool_ == VK_NULL_HANDLE) return;
    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
        if (chunk_submitted_[ci] == 0u || chunk_occ_cnt_[ci] == 0u) continue;
        const uint32_t f0 = chunk_occ_first_[ci];
        const uint32_t cnt = chunk_occ_cnt_[ci];
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t qs = chunk_occ_spans_[f0 + k].qslot;
            if (qs >= total_occ_qslots_) continue;
            const uint8_t st = occ_qslot_state_[qs].load(std::memory_order_acquire);
            if ((st & 1u) != 0u) {
                occ_qslot_valid_[cur_slot_][qs] = ((st & 2u) == 0u) ? 1u : 0u;
            }
        }
    }
}

bool ParallelRecorder::EmitOccQueryResultsCopy() {
    if (total_occ_qslots_ == 0u || occ_query_pool_ == VK_NULL_HANDLE ||
        ctx_->CmdCopyQueryPoolResults == nullptr || occ_readback_buf_.Handle() == VK_NULL_HANDLE) {
        return false;
    }
    uint8_t qexec[kMaxOccQueries]{};
    uint32_t exec_cnt = 0u;
    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
        if (chunk_submitted_[ci] == 0u || chunk_occ_cnt_[ci] == 0u) continue;
        const uint32_t f0 = chunk_occ_first_[ci];
        const uint32_t cnt = chunk_occ_cnt_[ci];
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t qs = chunk_occ_spans_[f0 + k].qslot;
            if (qs >= total_occ_qslots_) continue;
            const uint8_t st = occ_qslot_state_[qs].load(std::memory_order_acquire);
            if ((st & 1u) != 0u) {
                qexec[qs] = 1u;
                ++exec_cnt;
                // Mark valid for exact 0-pixel culling only when zero draws in the span were skipped.
                occ_qslot_valid_[cur_slot_][qs] = ((st & 2u) == 0u) ? 1u : 0u;
            }
        }
    }
    if (exec_cnt == 0u) return false;
    VkMemoryBarrier omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &omb, 0, nullptr, 0, nullptr);
    const VkDeviceSize slot_off = static_cast<VkDeviceSize>(cur_slot_) * kOccReadbackSlotBytes;
    uint32_t qs = 0u;
    while (qs < total_occ_qslots_) {
        if (qexec[qs] == 0u) { ++qs; continue; }
        uint32_t qe = qs + 1u;
        while (qe < total_occ_qslots_ && qexec[qe] != 0u) ++qe;
        ctx_->CmdCopyQueryPoolResults(
            primary_cb_, occ_query_pool_, qs, qe - qs,
            occ_readback_buf_.Handle(),
            slot_off + static_cast<VkDeviceSize>(qs) * 16u,
            16u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        qs = qe;
    }
    VkMemoryBarrier post_omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_HOST_READ_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &post_omb, 0, nullptr, 0, nullptr);
    return true;
}

void ParallelRecorder::TrimIdleUboChunks() {
    ubo_ring_.ReapCompletedChunks();
    if (!deferred_ubo_trim_pending_) return;
    deferred_ubo_trim_pending_ = false;
    const size_t ubo_slice = UboSliceSize();
    auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
        const size_t sl = *static_cast<const size_t*>(u);
        for (uint32_t k = 1u; k < kUboSlots; ++k) {
            const size_t base = static_cast<size_t>(k) * sl;
            if (base >= off && base < off + sz) return false;
        }
        return true;
    };
    (void)ubo_ring_.TrimIdleChunks(completed_submit_serial_, deferred_ubo_trim_idle_ms_, 1u,
                                   can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
}

} // namespace mariachii::gpu
