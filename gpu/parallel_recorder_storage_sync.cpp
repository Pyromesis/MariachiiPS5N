// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_buffers_inl.h"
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

void ParallelRecorder::SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                                           uint64_t (*translate_va)(uint64_t, void*), void* user,
                                           TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    if (e.cpu_no_access) {
        e.last_presync_frame = cur_frame;
        return;
    }
    const uint8_t* pool_entry_base = ssbo_pool_.MappedBase() + e.host_off[0];
    const bool is_large = e.UsesLargeShadow();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const bool use_dp = HasDirtyPageTracking() && (e.last_presync_frame != 0u) &&
                        (e.last_presync_frame + dp_win >= cur_frame);
    const bool can_gpu_patch = (ctx_->CmdUpdateBuffer != nullptr);
    uint32_t* host_w = reinterpret_cast<uint32_t*>(ssbo_pool_.MappedBase() + e.host_off[0]);

    if (is_large) {
        const bool mark_gw0 = (e.last_gpu_write_frame != 0u) &&
                              (!e.large_shadow || !e.large_shadow->HasInitPageHash(0u));
        e.EnsureLargeShadowPage(0u, pool_entry_base, nullptr, cur_frame, mark_gw0);
        if (!e.large_shadow) return;
        const bool pending_init_only = (e.last_presync_frame == cur_frame);
        if (pending_init_only && !e.large_shadow->has_pending_init_sync) return;
        const uint32_t total_words = e.size / 4u;
        const bool has_dp_loc = HasDirtyPageTracking();
        auto read_span_sync = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
            if (translate_span != nullptr) return translate_span(g, out_c, user);
            *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
            return translate_va(g, user);
        };
        auto emit_large_patch = [&](LargeSsboPageShadow* pg, uint32_t lw, uint32_t wi, uint32_t val) {
            if (can_gpu_patch) {
                pending_cpu_ssbo_patches_.Add(
                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, val, eidx, wi});
            } else {
                host_w[wi] = val;
                if (pg != nullptr) {
                    pg->gpu_words[lw] = val;
                    pg->block_hash.valid = false;
                }
            }
        };
        auto sync_large_page_bytes = [&](LargeSsboPageShadow* pg, uint32_t page_idx, const uint8_t* page_bytes,
                                         bool pg_created) {
            const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
            const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
            const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
            const bool guard_untracked_gpu =
                (pg_created || (pg != nullptr && pg->created_frame == cur_frame)) &&
                (e.last_gpu_write_frame != 0u) &&
                (e.last_gpu_write_frame + 4u >= cur_frame);
            if (!pg) {
                const uint32_t* epw = reinterpret_cast<const uint32_t*>(pool_entry_base) + page_base_w;
                for (uint32_t j = 0u; j < page_wc; ++j) {
                    uint32_t gv = 0u;
                    std::memcpy(&gv, page_bytes + static_cast<size_t>(j) * 4u, 4);
                    const uint32_t pv = epw[j];
                    if (gv != pv && (gv != 0u || !guard_untracked_gpu)) {
                        emit_large_patch(nullptr, j, page_base_w + j, gv);
                    }
                }
                return;
            }
            const uint32_t wc = pg->word_count;
            if (std::memcmp(page_bytes, pg->shadow_words, static_cast<size_t>(wc) * 4u) == 0) return;
            for (uint32_t lw = 0u; lw < wc; ++lw) {
                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0u;
                std::memcpy(&gv, page_bytes + static_cast<size_t>(lw) * 4u, 4);
                const uint32_t pv = pg->shadow_words[lw];
                if (gv == pv) continue;
                if (guard_untracked_gpu && pv != 0u && gv == 0u) {
                    uint64_t cg = 0ull;
                    const uint64_t caddr = read_span_sync(e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull, &cg);
                    const bool cpu_cur = has_dp_loc && caddr >= 0x100000ull && caddr < 0x4000000000ull &&
                                         IsCpuDirtyPageCurFrame(caddr);
                    if (!cpu_cur) {
                        pg->shadow_words[lw] = gv;
                        pg->gpu_words[lw] = pv;
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                        continue;
                    }
                }
                pg->shadow_words[lw] = gv;
                if (gv != 0u) {
                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                        (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                } else {
                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                }
                emit_large_patch(pg, lw, page_base_w + lw, gv);
            }
        };
        if (e.large_shadow->has_pending_init_sync) {
            alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
            for (const auto& pg_ptr : e.large_shadow->pages) {
                LargeSsboPageShadow* pg = pg_ptr.get();
                if (!pg || !pg->needs_init_sync || pg->word_count == 0u) continue;
                (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, pg->page_idx, fastmem_base,
                                                 read_span_sync, page_tmp);
                sync_large_page_bytes(pg, pg->page_idx, page_tmp, false);
                pg->needs_init_sync = false;
            }
            e.large_shadow->has_pending_init_sync = false;
            if (pending_init_only) return;
        }
        if (use_dp) {
            uint32_t last_clean_page = UINT32_MAX;
            uint32_t w = 0;
            while (w < total_words) {
                const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva, &contig, user);
                } else {
                    cpu = translate_va(gva, user);
                    contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                if (!IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                uint32_t k = 0;
                while (k < run_w) {
                    const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                    const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    uint32_t pg_w = pg_rem_b >> 2;
                    if (pg_w == 0u) pg_w = 1u;
                    if (pg_w > run_w - k) pg_w = run_w - k;
                    const bool cpu_touched =
                        IsCpuDirtyPage(caddr) || (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull));
                    if (!cpu_touched) {
                        const uint32_t dp_rem_w =
                            (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                        const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                        k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                        continue;
                    }
                    const uint32_t wi_base = w + k;
                    const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                    const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                    const uint32_t lrem = kLargeSsboPageWords - lw0;
                    const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                    if (page_idx == last_clean_page) {
                        k += chunk_w;
                        continue;
                    }
                    const uint32_t cur_f_guard = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                    bool pg_created = false;
                    LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                    bool has_init_hash = false;
                    uint64_t cur_page_hash = 0ull;
                    if (!pg && e.large_shadow->HasInitPageHash(page_idx)) {
                        has_init_hash = true;
                        cur_page_hash = HashGuestLargeSsboPageImpl(
                            e.guest_va, e.size, page_idx, fastmem_base, read_span_sync, nullptr);
                        if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                            last_clean_page = page_idx;
                            k += chunk_w;
                            continue;
                        }
                    }
                    if (!pg) {
                        pg = e.large_shadow->EnsurePage(page_idx, total_words, pool_entry_base,
                                                        &pg_created, cur_f_guard);
                    }
                    const bool cpu_touched_cur =
                        IsCpuDirtyPageCurFrame(caddr) || (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull));
                    const uint8_t* pptr = fastmem_base + caddr;
                    if (!pg) {
                        // kMaxLargeShadowPages cap hit: still propagate verified CPU writes into ssbo_pool_
                        // so writes past 16 MiB of dirty shadow pages are never silently dropped.
                        const uint32_t* epw = reinterpret_cast<const uint32_t*>(pool_entry_base) + wi_base;
                        for (uint32_t j = 0; j < chunk_w; ++j) {
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            const uint32_t pv = epw[j];
                            if (gv != pv && (gv != 0u || cpu_touched_cur)) {
                                const uint32_t wi = wi_base + j;
                                if (ctx_->CmdUpdateBuffer != nullptr) {
                                    pending_cpu_ssbo_patches_.Add(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                                } else {
                                    const size_t poff = e.host_off[0] + static_cast<size_t>(wi) * 4u;
                                    std::memcpy(ssbo_pool_.MappedBase() + poff, &gv, 4);
                                    ssbo_pool_.FlushCpuRange(poff, 4u);
                                }
                            }
                        }
                        const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                        const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                        const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                        if (has_init_hash && lw0 + chunk_w >= page_wc) {
                            e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                        }
                        if (page_idx < e.large_shadow->page_gpu_hashes.size()) {
                            e.large_shadow->page_gpu_hashes[page_idx].valid = false;
                        }
                        k += chunk_w;
                        continue;
                    }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == cur_f_guard) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= cur_f_guard);
                            for (uint32_t j = 0; j < chunk_w; ++j) {
                                const uint32_t lw = lw0 + j;
                                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t wi = wi_base + j;
                                if (gv != pg->shadow_words[lw]) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                        continue;
                                    }
                                    pg->shadow_words[lw] = gv;
                                    if (gv != 0u) {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                    } else {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    }
                                    emit_large_patch(pg, lw, wi, gv);
                                } else if (cpu_touched_cur && gv == 0u &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != 0u) {
                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    emit_large_patch(pg, lw, wi, 0u);
                                }
                            }
                    k += chunk_w;
                }
                w += run_w;
            }
        } else {
            for (const auto& pg_ptr : e.large_shadow->pages) {
                LargeSsboPageShadow* pg = pg_ptr.get();
                if (!pg || pg->word_count == 0u) continue;
                pg->needs_init_sync = false;
                const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                uint32_t lw = 0;
                while (lw < pg->word_count) {
                    const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                    uint64_t contig = 0;
                    uint64_t cpu = 0;
                    if (translate_span != nullptr) {
                        cpu = translate_span(gva, &contig, user);
                    } else {
                        cpu = translate_va(gva, user);
                        contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                    }
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                        const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                        lw += (skip_w > 0u) ? skip_w : 1u;
                        continue;
                    }
                    const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                    const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                    const uint8_t* pptr = fastmem_base + cpu;
                    const bool guard_untracked_gpu =
                        (pg->created_frame == cur_frame) &&
                        (e.last_gpu_write_frame != 0u) &&
                        (e.last_gpu_write_frame + 4u >= cur_frame);
                    if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                        for (uint32_t j = 0; j < run_w; ++j) {
                            const uint32_t cur_lw = lw + j;
                            if ((pg->shadow_flags[cur_lw] & kSsboWordForceDmaReadback) != 0u) continue;
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            const uint32_t pv = pg->shadow_words[cur_lw];
                            if (gv != pv) {
                                if ((guard_untracked_gpu ||
                                     (pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u) &&
                                    pv != 0u && gv == 0u && !has_dp_loc) {
                                    pg->shadow_words[cur_lw] = 0u;
                                    pg->gpu_words[cur_lw] = pv;
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                        ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    continue;
                                }
                                pg->shadow_words[cur_lw] = gv;
                                if (gv != 0u) {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                } else {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                }
                                emit_large_patch(pg, cur_lw, page_base_w + cur_lw, gv);
                            }
                        }
                    }
                    lw += run_w;
                }
            }
            if (!e.large_shadow->init_page_hashes.empty()) {
                const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                size_t pcur = 0u;
                for (uint32_t p = 0u; p < num_pages; ++p) {
                    while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                        ++pcur;
                    }
                    if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                        ++pcur;
                        continue;
                    }
                    if (!e.large_shadow->HasInitPageHash(p)) continue;
                    const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                        e.guest_va, e.size, p, fastmem_base, read_span_sync, page_tmp);
                    if (cur_h == e.large_shadow->init_page_hashes[p]) continue;
                    bool pg_created = false;
                    LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(
                        p, total_words, pool_entry_base, &pg_created, cur_frame);
                    sync_large_page_bytes(pg, p, page_tmp, pg_created);
                    if (!pg) {
                        e.large_shadow->init_page_hashes[p] = cur_h;
                        if (p < e.large_shadow->page_gpu_hashes.size()) {
                            e.large_shadow->page_gpu_hashes[p].valid = false;
                        }
                    }
                }
            }
            e.large_shadow->has_pending_init_sync = false;
        }
        e.last_presync_frame = cur_frame;
        return;
    }

    const uint32_t shad_bytes = e.size;
    if (e.shadow_words.empty()) {
        const uint32_t nw = shad_bytes / 4u;
        e.shadow_words.resize(nw);
        std::memcpy(e.shadow_words.data(), pool_entry_base, nw * 4u);
        e.gpu_words = e.shadow_words;
        e.shadow_flags.assign(nw, 0u);
    } else if (e.gpu_words.size() != e.shadow_words.size()) {
        e.gpu_words = e.shadow_words;
    }
    if (e.last_presync_frame == cur_frame) return;
    const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
    if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
    uint32_t* shad_w = e.shadow_words.data();
    uint8_t* flags_w = e.shadow_flags.data();
    auto emit_patch = [&](uint32_t word_idx, uint32_t val) {
        if (can_gpu_patch) {
            pending_cpu_ssbo_patches_.Add(
                {e.host_off[0] + static_cast<size_t>(word_idx) * 4u, val, eidx, word_idx});
        } else {
            host_w[word_idx] = val;
            if (word_idx < e.gpu_words.size()) {
                e.gpu_words[word_idx] = val;
                e.InvalidateBlockHash(word_idx);
            }
        }
    };

    uint32_t w = 0;
    while (w < nwords) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (nwords - w < avail_w) ? (nwords - w) : avail_w;
        if (use_dp && !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        uint32_t k = 0;
        uint32_t forced_deferred_pg16_s = UINT32_MAX;
        while (k < run_w) {
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
            uint32_t pg_w = pg_rem_b >> 2;
            if (pg_w == 0u) pg_w = 1u;
            if (pg_w > run_w - k) pg_w = run_w - k;
            const bool cpu_touched = HasDirtyPageTracking() &&
                (IsCpuDirtyPage(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull)));
            const bool cpu_touched_cur = HasDirtyPageTracking() &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull)));
            if (use_dp && !cpu_touched) {
                const uint32_t dp_rem_w = (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                continue;
            }
            const uint8_t* pptr = fastmem_base + caddr;
            e.EnsureCpuDirtyPageFrame16k();
            const uint32_t pg16_s = (w + k) >> 12u;
            const bool entry_deferred_s = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
            const bool was_deferred_s =
                entry_deferred_s &&
                (pg16_s == forced_deferred_pg16_s || !e.IsPage16kRecentlyCpuDirty(pg16_s, cur_frame));
            if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                k += pg_w;
                continue;
            }
            if (was_deferred_s && cpu_touched) {
                forced_deferred_pg16_s = pg16_s;
                e.MarkPage16kCpuDirtyAtomic(pg16_s, cur_frame);
                __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
            }
            bool deferred_page_reused_s = false;
            if (entry_deferred_s && cpu_touched_cur && e.last_gpu_write_frame + 1u < cur_frame &&
                host_w != nullptr && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) != 0) {
                uint32_t page_diffs = 0u;
                for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                    uint32_t cgv = 0u;
                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                    if (cgv != shad_w[w + k + cj] && ++page_diffs >= 4u) break;
                }
                if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                    ssbo_pool_.InvalidateCpuRange(e.host_off[0] + static_cast<size_t>(w + k) * 4u,
                                                  static_cast<size_t>(pg_w) * 4u);
#endif
                    uint32_t cpu_gpu_col = 0u;
                    for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                        const uint32_t cwi = w + k + cj;
                        uint32_t cgv = 0u;
                        std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                        if (cgv != shad_w[cwi] && host_w[cwi] != e.gpu_words[cwi] && cgv != host_w[cwi]) {
                            if (++cpu_gpu_col >= 4u) {
                                deferred_page_reused_s = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (uint32_t j = 0; j < pg_w; ++j) {
                const uint32_t wi = w + k + j;
                if ((flags_w[wi] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                const bool def_cpu_reset =
                    cpu_touched_cur && gv == 0u &&
                    ((was_deferred_s && (flags_w[wi] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                     (deferred_page_reused_s && host_w != nullptr && host_w[wi] != 0u));
                const bool guard_untracked_gpu_c =
                    (!HasDirtyPageTracking()) && (e.last_gpu_write_frame != 0u) &&
                    (e.last_gpu_write_frame + 4u >= cur_frame);
                if (gv != shad_w[wi] || def_cpu_reset) {
                    const uint32_t pv = shad_w[wi];
                    if (!was_deferred_s && !deferred_page_reused_s && guard_untracked_gpu_c && pv != 0u && gv == 0u && !cpu_touched_cur) {
                        shad_w[wi] = 0u;
                        e.gpu_words[wi] = pv;
                        flags_w[wi] = static_cast<uint8_t>(
                            (flags_w[wi] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                    } else {
                        shad_w[wi] = gv;
                        const uint8_t def_bit = deferred_page_reused_s ? kSsboWordDeferredReuse :
                            (entry_deferred_s ? kSsboWordDeferredCpuWrote : 0u);
                        if (gv != 0u) {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote | def_bit) & ~kSsboWordCpuZeroReset);
                        } else {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset | def_bit) & ~kSsboWordCpuWrote);
                        }
                        e.MarkPage16kCpuDirtyAtomic(wi >> 12u, cur_frame);
                        __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                        emit_patch(wi, gv);
                    }
                } else if (cpu_touched_cur && gv == 0u && (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                           (wi >= e.gpu_words.size() || e.gpu_words[wi] != 0u)) {
                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    e.MarkPage16kCpuDirtyAtomic(wi >> 12u, cur_frame);
                    __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                    emit_patch(wi, 0u);
                }
            }
            k += pg_w;
        }
        w += run_w;
    }
    e.last_presync_frame = cur_frame;
}

void ParallelRecorder::PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                    TranslateSpanFn translate_span,
                                                    TranslateSpanWorkerFn translate_span_ts) {
    prof_presync_cnt_ = 0;
    prof_presync_kb_ = 0;
    prof_presync_dirty_ = 0;
    if (!fastmem_base || !translate_va || gpu_written_ssbo_indices_.empty()) return;
    const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const uint32_t n_gw = static_cast<uint32_t>(gpu_written_ssbo_indices_.size());

    if (translate_span_ts == nullptr || ctx_->CmdUpdateBuffer == nullptr) {
        uint64_t total_shad_bytes = 0;
        uint32_t active_cnt = 0;
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[gidx];
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            const bool need_init_sync = e.UsesLargeShadow() && e.large_shadow && e.large_shadow->has_pending_init_sync;
            if (e.last_presync_frame == cf && !need_init_sync) continue;
            if (need_init_sync || e.last_used_frame + 16u >= cf) {
                const uint64_t shad_bytes = e.UsesLargeShadow()
                    ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                    : static_cast<uint64_t>(e.size);
                total_shad_bytes += shad_bytes;
                ++active_cnt;
                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
            }
        }
        prof_presync_cnt_ = active_cnt;
        prof_presync_kb_ = static_cast<uint32_t>(total_shad_bytes >> 10);
        return;
    }

    const bool has_dp = HasDirtyPageTracking();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    psync_chunks_.clear();
    uint32_t active_cnt = 0;
    uint64_t active_bytes = 0;
    size_t large_insert_pos = 0;
    constexpr uint32_t kPreSyncChunkWords = 16384u; // 64 KiB chunks -> zero multi-MiB worker stragglers

    uint32_t evicted_dormant = 0u;
    for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) psync_need_idx_[wi].clear();
    bool used_par_prescan = false;
    if (n_gw >= 64u) {
        struct PreScanCtx {
            ParallelRecorder* self;
            const uint32_t* gw_indices;
            TranslateSpanWorkerFn tspan_ts;
            void* user;
            uint64_t tlb_ep;
            uint32_t cf;
            uint32_t dp_win;
            bool has_dp;
            std::vector<uint32_t>* need;
            uint32_t active_cnt[kMaxWorkers]{};
            uint64_t active_bytes[kMaxWorkers]{};
        } sctx{this, gpu_written_ssbo_indices_.data(), translate_span_ts, user, tlb_ep, cf, dp_win, has_dp,
               psync_need_idx_};
        RunParallelExact(
            n_gw, kMaxWorkers,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* sc = static_cast<PreScanCtx*>(u);
                const uint32_t widx = wid & 3u;
                auto& need = sc->need[widx];
                auto* self = sc->self;
                const uint32_t cf = sc->cf;
                const uint64_t tlb_ep = sc->tlb_ep;
                const uint32_t dp_win = sc->dp_win;
                const bool has_dp = sc->has_dp;
                SpanCache1 span_cache{};
                auto check_dirty = [&](uint64_t gva, uint32_t sz, uint64_t* out_cpu0, uint64_t* out_contig0) -> bool {
                    return IsDiscontinuousRangeCpuDirty(
                        gva, sz,
                        [&](uint64_t g, uint64_t* cg) -> uint64_t {
                            return sc->tspan_ts(g, cg, widx, sc->user);
                        },
                        [&](uint64_t c, uint64_t len) -> bool {
                            return self->IsCpuDirtyPageRange(c, len);
                        },
                        span_cache, out_cpu0, out_contig0);
                };
                uint32_t loc_act = 0u;
                uint64_t loc_bytes = 0ull;
                const size_t n_entries = self->ssbo_entries_.size();
                for (uint32_t i = begin; i < end; ++i) {
                    if (i + 8u < end) {
                        const uint32_t pgidx = sc->gw_indices[i + 8u];
                        if (pgidx < n_entries) {
                            const char* pe = reinterpret_cast<const char*>(&self->ssbo_entries_[pgidx]);
                            __builtin_prefetch(pe, 1, 1);
                            __builtin_prefetch(pe + 64, 0, 1);
                        }
                    }
                    const uint32_t gidx = sc->gw_indices[i];
                    if (gidx >= n_entries) continue;
                    auto& e = self->ssbo_entries_[gidx];
                    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
                    if (e.cpu_no_access) {
                        e.last_presync_frame = cf;
                        continue;
                    }
                    const bool is_large = e.UsesLargeShadow();
                    const bool need_init_sync = is_large && e.large_shadow && e.large_shadow->has_pending_init_sync;
                    if (e.last_presync_frame == cf && !need_init_sync) continue;
                    if (need_init_sync) {
                        need.push_back(i);
                        continue;
                    }
                    if (e.last_used_frame + 16u < cf) {
                        if (e.last_gpu_write_frame + 16u < cf) {
                            if (has_dp) {
                                bool dirty = false;
                                if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                                    e.cached_contig >= e.size &&
                                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                                    dirty = self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                                } else {
                                    uint64_t cpu0 = 0ull, contig0 = 0ull;
                                    dirty = check_dirty(e.guest_va, e.size, &cpu0, &contig0);
                                    if (tlb_ep != 0ull) {
                                        e.cached_cpu_va = cpu0;
                                        e.cached_contig = contig0;
                                        e.cached_tlb_epoch = tlb_ep;
                                    }
                                }
                                if (!dirty) {
                                    e.last_presync_frame = cf;
                                    continue;
                                }
                                need.push_back(i);
                            } else {
                                if (e.last_dormant_verify_frame != 0u && e.last_dormant_verify_frame + 4u > cf) {
                                    continue;
                                }
                                need.push_back(i);
                            }
                        }
                        continue;
                    }
                    const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                                        (e.last_presync_frame + dp_win >= cf);
                    if (use_dp && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty())) {
                        bool dirty = false;
                        if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                            e.cached_contig >= e.size &&
                            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                            dirty = self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                        } else {
                            uint64_t cpu0 = 0ull, contig0 = 0ull;
                            dirty = check_dirty(e.guest_va, e.size, &cpu0, &contig0);
                            if (tlb_ep != 0ull) {
                                e.cached_cpu_va = cpu0;
                                e.cached_contig = contig0;
                                e.cached_tlb_epoch = tlb_ep;
                            }
                        }
                        if (!dirty) {
                            e.last_presync_frame = cf;
                            ++loc_act;
                            loc_bytes += is_large
                                ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                                : static_cast<uint64_t>(e.size);
                            continue;
                        }
                    }
                    need.push_back(i);
                }
                sc->active_cnt[widx] = loc_act;
                sc->active_bytes[widx] = loc_bytes;
            },
            &sctx);
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            active_cnt += sctx.active_cnt[w];
            active_bytes += sctx.active_bytes[w];
        }
        used_par_prescan = true;
    }

    auto process_presync_idx = [&](uint32_t i) {
        const uint32_t gidx = gpu_written_ssbo_indices_[i];
        if (gidx >= ssbo_entries_.size()) return;
        auto& e = ssbo_entries_[gidx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
        if (e.cpu_no_access) {
            e.last_presync_frame = cf;
            return;
        }
        const bool is_large = e.UsesLargeShadow();
        const bool need_init_sync = is_large && e.large_shadow && e.large_shadow->has_pending_init_sync;
        if (e.last_presync_frame == cf) {
            if (!need_init_sync) return;
            ++active_cnt;
            active_bytes += static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes;
            psync_chunks_.insert(psync_chunks_.begin() + static_cast<ptrdiff_t>(large_insert_pos++),
                                 PreSyncChunk{gidx, 0u, e.size / 4u, 1u, 2u});
            return;
        }
        if (e.last_used_frame + 16u < cf) {
            if (e.last_gpu_write_frame + 16u < cf) {
                bool cpu_dirty_dormant = !has_dp;
                if (has_dp) {
                    if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
                        e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                        cpu_dirty_dormant = IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                    } else {
                        uint64_t off = 0ull;
                        while (off < e.size) {
                            uint64_t contig = 0ull;
                            const uint64_t cva = translate_span_ts(e.guest_va + off, &contig, 0u, user);
                            if (off == 0ull && tlb_ep != 0ull) {
                                e.cached_cpu_va = cva;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = tlb_ep;
                            }
                            const uint64_t step = (contig > 0ull)
                                ? ((e.size - off < contig) ? (e.size - off) : contig)
                                : (0x1000ull - ((e.guest_va + off) & 0xFFFull));
                            if (cva >= 0x100000ull && cva < 0x4000000000ull && contig > 0ull &&
                                IsCpuDirtyPageRange(cva, step)) {
                                cpu_dirty_dormant = true;
                                break;
                            }
                            off += (step > 0ull) ? step : 0x1000ull;
                        }
                    }
                } else if (e.last_dormant_verify_frame != 0u && e.last_dormant_verify_frame + 4u > cf) {
                    return;
                }
                if (cpu_dirty_dormant) {
                    bool has_rb = false;
                    for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                        for (const uint32_t rbi : pending_ssbo_readback_[sl]) {
                            if (rbi == gidx) { has_rb = true; break; }
                        }
                        if (has_rb) break;
                    }
                    if (!has_rb) {
                        // Verify guest RAM inside this stale buffer actually changed (never evict a live
                        // GPU-written scene/terrain buffer due to a coarse 16 KiB shared-page dirty hit).
                        bool actually_modified = false;
                        auto read_span_d = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                            return translate_span_ts(g, out_c, 0u, user);
                        };
                        if (e.UsesLargeShadow() && e.large_shadow) {
                            const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                            for (uint32_t p = 0u; p < num_pages && !actually_modified; ++p) {
                                const uint64_t poff = static_cast<uint64_t>(p) << kLargeSsboPageShift;
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + poff, &cg, 0u, user);
                                const uint32_t rem_b = e.size - static_cast<uint32_t>(poff);
                                const uint32_t len_b = ((rem_b < kLargeSsboPageBytes) ? rem_b : kLargeSsboPageBytes) & ~3u;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) continue;
                                if (has_dp && !IsCpuDirtyPageRange(c, (len_b < cg) ? len_b : cg)) continue;
                                if (auto* pg = e.large_shadow->FindPage(p)) {
                                    alignas(16) uint8_t tmp[kLargeSsboPageBytes];
                                    (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span_d, tmp);
                                    if (std::memcmp(tmp, pg->shadow_words, static_cast<size_t>(pg->word_count) * 4u) != 0) {
                                        actually_modified = true;
                                    }
                                } else if (e.large_shadow->HasInitPageHash(p)) {
                                    const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                                        e.guest_va, e.size, p, fastmem_base, read_span_d, nullptr);
                                    if (cur_h != e.large_shadow->init_page_hashes[p]) {
                                        actually_modified = true;
                                    }
                                } else {
                                    actually_modified = true;
                                }
                            }
                        } else if (!e.shadow_words.empty()) {
                            const uint32_t total_b = static_cast<uint32_t>(e.shadow_words.size()) * 4u;
                            uint32_t off_b = 0u;
                            while (off_b < total_b && !actually_modified) {
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + off_b, &cg, 0u, user);
                                const uint32_t need = total_b - off_b;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) {
                                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>((e.guest_va + off_b) & 0xFFFu);
                                    off_b += (need < pg_rem) ? need : pg_rem;
                                    continue;
                                }
                                const uint32_t take = (need < cg) ? need : static_cast<uint32_t>(cg);
                                if ((!has_dp || IsCpuDirtyPageRange(c, take)) &&
                                    std::memcmp(fastmem_base + c,
                                                reinterpret_cast<const uint8_t*>(e.shadow_words.data()) + off_b,
                                                take) != 0) {
                                    actually_modified = true;
                                }
                                off_b += take;
                            }
                        } else {
                            actually_modified = true;
                        }
                        if (actually_modified) {
                            if (e.pool_sz > 0u) {
                                retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cf});
                                if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cf});
                            }
                            RetireSsboVersion(e);
                            e = {};
                            free_ssbo_entry_slots_.push_back(gidx);
                            ++evicted_dormant;
                            return;
                        } else {
                            e.last_dormant_verify_frame = cf;
                        }
                    }
                }
            }
            return;
        }
        ++active_cnt;
        active_bytes += is_large
            ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
            : static_cast<uint64_t>(e.size);
        const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                            (e.last_presync_frame + dp_win >= cf);
        if (use_dp && !need_init_sync && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty()) &&
            tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
            e.last_presync_frame = cf;
            return;
        }
        e.last_presync_frame = cf;
        if (is_large) {
            const bool mark_gw0 = (e.last_gpu_write_frame != 0u) &&
                                  (!e.large_shadow || !e.large_shadow->HasInitPageHash(0u));
            e.EnsureLargeShadowPage(0u, pool_base + e.host_off[0], nullptr, cf, mark_gw0);
            if (!e.large_shadow) return;
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && !need_init_sync && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            e.EnsureCpuDirtyPageFrame16k();
            // Place large entries first so workers begin long scans immediately.
            psync_chunks_.insert(psync_chunks_.begin() + static_cast<ptrdiff_t>(large_insert_pos++),
                                 PreSyncChunk{gidx, 0u, e.size / 4u, 1u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
        } else {
            const uint32_t nw = e.size / 4u;
            if (e.shadow_words.empty()) {
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), pool_base + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else {
                if (e.gpu_words.size() != e.shadow_words.size()) e.gpu_words = e.shadow_words;
                if (e.shadow_flags.size() < e.shadow_words.size()) e.shadow_flags.resize(e.shadow_words.size(), 0u);
            }
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            e.EnsureCpuDirtyPageFrame16k();
            const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
            if (nwords <= kPreSyncChunkWords) {
                psync_chunks_.push_back(PreSyncChunk{gidx, 0u, nwords, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
            } else {
                for (uint32_t w0 = 0u; w0 < nwords; w0 += kPreSyncChunkWords) {
                    const uint32_t w1 = (w0 + kPreSyncChunkWords < nwords) ? (w0 + kPreSyncChunkWords) : nwords;
                    psync_chunks_.push_back(PreSyncChunk{gidx, w0, w1, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
                }
            }
        }
    };
    if (used_par_prescan) {
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const uint32_t i : psync_need_idx_[w]) process_presync_idx(i);
        }
    } else {
        for (uint32_t i = 0; i < n_gw; ++i) process_presync_idx(i);
    }

    if (evicted_dormant > 0u) {
        size_t gw_w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[gw_w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(gw_w);
        RebuildSsboHash();
        MarkGpuWrittenDirty();
        RefreshGpuWrittenRanges();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    }

    prof_presync_cnt_ = active_cnt;
    prof_presync_kb_ = static_cast<uint32_t>(active_bytes >> 10);
    if (psync_chunks_.empty()) return;

    for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) psync_patches_[wi].clear();

    struct PreSyncCtx {
        ParallelRecorder* self;
        const PreSyncChunk* chunks;
        uint32_t n_chunks;
        uint32_t large_count;
        const uint8_t* fastmem;
        TranslateSpanWorkerFn tspan_ts;
        void* user;
        uint64_t tlb_ep;
        uint32_t cur_frame;
        std::atomic<uint32_t> next_chunk{0};
        std::atomic<uint32_t> dirty_cnt{0};
    } pctx{this, psync_chunks_.data(), static_cast<uint32_t>(psync_chunks_.size()),
           static_cast<uint32_t>(large_insert_pos),
           fastmem_base, translate_span_ts, user, tlb_ep, cf, {0}, {0}};

    auto worker_body = [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
        auto* c = static_cast<PreSyncCtx*>(u);
        const uint32_t widx = wid & 3u;
        auto& out_patches = c->self->psync_patches_[widx];
        const bool has_dp_loc = c->self->HasDirtyPageTracking();
        const uint8_t* pool = c->self->ssbo_pool_.MappedBase();
        const uint64_t ep = c->tlb_ep;
        uint32_t local_dirty = 0;
        uint32_t batch_cur = 0u;
        uint32_t batch_end = 0u;
        for (;;) {
            uint32_t ci;
            if (batch_cur < batch_end) {
                ci = batch_cur++;
            } else {
                const uint32_t peek = c->next_chunk.load(std::memory_order_relaxed);
                if (peek >= c->n_chunks) break;
                const uint32_t step = (peek < c->large_count) ? 1u : 2u;
                const uint32_t base = c->next_chunk.fetch_add(step, std::memory_order_relaxed);
                if (base >= c->n_chunks) break;
                ci = base;
                batch_cur = base + 1u;
                batch_end = (base + step < c->n_chunks) ? (base + step) : c->n_chunks;
            }
            const auto& ch = c->chunks[ci];
            const uint32_t gidx = ch.gidx;
            auto& e = c->self->ssbo_entries_[gidx];
            const bool use_dp = ((ch.use_dp & 1u) != 0u);
            const bool init_sync_only = ((ch.use_dp & 2u) != 0u);
            if (ch.is_large != 0u) {
                const uint8_t* entry_pool = pool + e.host_off[0];
                const uint32_t total_words = ch.w_end;
                bool entry_dirty = false;
                auto read_span_w = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                    return c->tspan_ts(g, out_c, widx, c->user);
                };
                auto sync_large_page_bytes_w = [&](LargeSsboPageShadow* pg, uint32_t page_idx,
                                                   const uint8_t* page_bytes, bool pg_created) {
                    const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                    const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                    const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                    const bool guard_untracked_gpu =
                        (pg_created || (pg != nullptr && pg->created_frame == c->cur_frame)) &&
                        (e.last_gpu_write_frame != 0u) &&
                        (e.last_gpu_write_frame + 4u >= c->cur_frame);
                    if (!pg) {
                        const uint32_t* epw = reinterpret_cast<const uint32_t*>(entry_pool) + page_base_w;
                        for (uint32_t j = 0u; j < page_wc; ++j) {
                            uint32_t gv = 0u;
                            std::memcpy(&gv, page_bytes + static_cast<size_t>(j) * 4u, 4);
                            if (gv != epw[j] && (gv != 0u || !guard_untracked_gpu)) {
                                const uint32_t wi = page_base_w + j;
                                out_patches.Add(
                                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                entry_dirty = true;
                            }
                        }
                        return;
                    }
                    const uint32_t wc = pg->word_count;
                    if (std::memcmp(page_bytes, pg->shadow_words, static_cast<size_t>(wc) * 4u) == 0) return;
                    for (uint32_t cur_lw = 0u; cur_lw < wc; ++cur_lw) {
                        if ((pg->shadow_flags[cur_lw] & kSsboWordForceDmaReadback) != 0u) continue;
                        uint32_t gv = 0u;
                        std::memcpy(&gv, page_bytes + static_cast<size_t>(cur_lw) * 4u, 4);
                        const uint32_t pv = pg->shadow_words[cur_lw];
                        if (gv == pv) continue;
                        if (guard_untracked_gpu && pv != 0u && gv == 0u) {
                            uint64_t cg = 0ull;
                            const uint64_t caddr = read_span_w(
                                e.guest_va + static_cast<uint64_t>(page_base_w + cur_lw) * 4ull, &cg);
                            const bool cpu_cur = has_dp_loc && caddr >= 0x100000ull && caddr < 0x4000000000ull &&
                                                 c->self->IsCpuDirtyPageCurFrame(caddr);
                            if (!cpu_cur) {
                                pg->shadow_words[cur_lw] = gv;
                                pg->gpu_words[cur_lw] = pv;
                                pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                    (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                continue;
                            }
                        }
                        pg->shadow_words[cur_lw] = gv;
                        if (gv != 0u) {
                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                        } else {
                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                        }
                        const uint32_t wi = page_base_w + cur_lw;
                        out_patches.Add(
                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                        entry_dirty = true;
                    }
                };
                if (e.large_shadow->has_pending_init_sync) {
                    alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                    for (const auto& pg_ptr : e.large_shadow->pages) {
                        LargeSsboPageShadow* pg = pg_ptr.get();
                        if (!pg || !pg->needs_init_sync || pg->word_count == 0u) continue;
                        (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, pg->page_idx, c->fastmem,
                                                         read_span_w, page_tmp);
                        sync_large_page_bytes_w(pg, pg->page_idx, page_tmp, false);
                        pg->needs_init_sync = false;
                    }
                    e.large_shadow->has_pending_init_sync = false;
                    if (init_sync_only) {
                        if (entry_dirty) ++local_dirty;
                        continue;
                    }
                }
                if (!use_dp) {
                    for (const auto& pg_ptr : e.large_shadow->pages) {
                        LargeSsboPageShadow* pg = pg_ptr.get();
                        if (!pg || pg->word_count == 0u) continue;
                        pg->needs_init_sync = false;
                        const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                        uint32_t lw = 0;
                        while (lw < pg->word_count) {
                            const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                            uint64_t contig = 0;
                            const uint64_t cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                                const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                                lw += (skip_w > 0u) ? skip_w : 1u;
                                continue;
                            }
                            const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                            const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                            const uint8_t* pptr = c->fastmem + cpu;
                            const bool guard_untracked_gpu =
                                (pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                                for (uint32_t j = 0; j < run_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    const uint32_t cur_lw = lw + j;
                                    const uint32_t wi = page_base_w + cur_lw;
                                    const uint32_t pv = pg->shadow_words[cur_lw];
                                    if (gv != pv) {
                                        const uint64_t caddr_j = cpu + static_cast<uint64_t>(j) * 4ull;
                                        const bool cpu_touched_j = !has_dp_loc || c->self->IsCpuDirtyPage(caddr_j);
                                        const bool cpu_touched_cur_j =
                                            has_dp_loc && c->self->IsCpuDirtyPageCurFrame(caddr_j);
                                        if (!cpu_touched_j &&
                                            ((pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u ||
                                             (guard_untracked_gpu && pv != 0u))) {
                                            continue;
                                        }
                                        if ((guard_untracked_gpu ||
                                             (pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u) &&
                                            pv != 0u && gv == 0u && !cpu_touched_cur_j) {
                                            pg->shadow_words[cur_lw] = gv;
                                            pg->gpu_words[cur_lw] = pv;
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                            continue;
                                        }
                                        pg->shadow_words[cur_lw] = gv;
                                        if (gv != 0u) {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                        }
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                            }
                            lw += run_w;
                        }
                    }
                    if (!e.large_shadow->init_page_hashes.empty()) {
                        const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                        alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                        size_t pcur = 0u;
                        for (uint32_t p = 0u; p < num_pages; ++p) {
                            while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                                ++pcur;
                            }
                            if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                                ++pcur;
                                continue;
                            }
                            if (!e.large_shadow->HasInitPageHash(p)) continue;
                            const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                                e.guest_va, e.size, p, c->fastmem, read_span_w, page_tmp);
                            if (cur_h == e.large_shadow->init_page_hashes[p]) continue;
                            bool pg_created = false;
                            LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(
                                p, total_words, entry_pool, &pg_created, c->cur_frame);
                            sync_large_page_bytes_w(pg, p, page_tmp, pg_created);
                            if (!pg) {
                                e.large_shadow->init_page_hashes[p] = cur_h;
                                if (p < e.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[p].valid = false;
                                }
                            }
                        }
                    }
                }
                if (use_dp || has_dp_loc) {
                    uint32_t last_clean_page = UINT32_MAX;
                    uint32_t forced_deferred_pg16_l = UINT32_MAX;
                    uint32_t w = 0;
                    while (w < total_words) {
                        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                        uint64_t contig = 0;
                        uint64_t cpu = 0;
                        if (w == 0u && ep != 0ull && e.cached_tlb_epoch == ep) {
                            cpu = e.cached_cpu_va;
                            contig = e.cached_contig;
                        } else {
                            cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (w == 0u && ep != 0ull) {
                                e.cached_cpu_va = cpu;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = ep;
                            }
                        }
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                            w += (skip_w > 0u) ? skip_w : 1u;
                            continue;
                        }
                        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                        const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                        if (!c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                            w += run_w;
                            continue;
                        }
                        uint32_t k = 0;
                        while (k < run_w) {
                            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                            uint32_t pg_w = pg_rem_b >> 2;
                            if (pg_w == 0u) pg_w = 1u;
                            if (pg_w > run_w - k) pg_w = run_w - k;
                            const bool cpu_touched =
                                c->self->IsCpuDirtyPage(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull));
                            if (!cpu_touched) {
                                const uint32_t dp_rem_w =
                                    (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                                continue;
                            }
                            const uint32_t wi_base = w + k;
                            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                            const uint32_t lrem = kLargeSsboPageWords - lw0;
                            const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                            if (page_idx == last_clean_page) {
                                k += chunk_w;
                                continue;
                            }
                            const uint32_t pg16_l = page_idx >> 2u;
                            const bool entry_deferred_l = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
                            const bool was_deferred_l =
                                entry_deferred_l &&
                                (pg16_l == forced_deferred_pg16_l || !e.IsPage16kRecentlyCpuDirty(pg16_l, c->cur_frame));
                            if (was_deferred_l) {
                                forced_deferred_pg16_l = pg16_l;
                                e.MarkPage16kCpuDirtyAtomic(pg16_l, c->cur_frame);
                                __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                            }
                            bool pg_created = false;
                            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                            bool has_init_hash = false;
                            uint64_t cur_page_hash = 0ull;
                            if (!pg && !was_deferred_l && e.large_shadow->HasInitPageHash(page_idx)) {
                                has_init_hash = true;
                                cur_page_hash = HashGuestLargeSsboPageImpl(
                                    e.guest_va, e.size, page_idx, c->fastmem, read_span_w, nullptr);
                                if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                                    last_clean_page = page_idx;
                                    k += chunk_w;
                                    continue;
                                }
                            }
                            if (!pg) {
                                pg = e.large_shadow->EnsurePage(page_idx, total_words, entry_pool,
                                                                &pg_created, c->cur_frame);
                            }
                            const bool cpu_touched_cur =
                                c->self->IsCpuDirtyPageCurFrame(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull));
                            const uint8_t* pptr = c->fastmem + caddr;
                            if (!pg) {
                                const uint32_t* epw = reinterpret_cast<const uint32_t*>(entry_pool) + wi_base;
                                for (uint32_t j = 0; j < chunk_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    if (gv != epw[j] && (gv != 0u || cpu_touched_cur)) {
                                        const uint32_t wi = wi_base + j;
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                                const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                                const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                                const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                                if (has_init_hash && lw0 + chunk_w >= page_wc) {
                                    e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                                }
                                if (page_idx < e.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[page_idx].valid = false;
                                }
                                k += chunk_w;
                                continue;
                            }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            const uint32_t* epw_l = reinterpret_cast<const uint32_t*>(entry_pool) + wi_base;
                            bool deferred_page_reused_l = false;
                            if (entry_deferred_l && cpu_touched_cur && e.last_gpu_write_frame + 1u < c->cur_frame &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) != 0) {
                                uint32_t page_diffs = 0u;
                                for (uint32_t cj = 0u; cj < chunk_w; ++cj) {
                                    uint32_t cgv = 0u;
                                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                    if (cgv != pg->shadow_words[lw0 + cj] && ++page_diffs >= 4u) break;
                                }
                                if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                                    c->self->ssbo_pool_.InvalidateCpuRange(
                                        e.host_off[0] + static_cast<size_t>(wi_base) * 4u,
                                        static_cast<size_t>(chunk_w) * 4u);
#endif
                                    uint32_t cpu_gpu_col = 0u;
                                    for (uint32_t cj = 0u; cj < chunk_w; ++cj) {
                                        const uint32_t clw = lw0 + cj;
                                        uint32_t cgv = 0u;
                                        std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                        if (cgv != pg->shadow_words[clw] && epw_l[cj] != pg->gpu_words[clw] && cgv != epw_l[cj]) {
                                            if (++cpu_gpu_col >= 4u) {
                                                deferred_page_reused_l = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            for (uint32_t j = 0; j < chunk_w;) {
                                if (!was_deferred_l && !deferred_page_reused_l && j + 8u <= chunk_w) {
#ifdef __AVX2__
                                    const __m256i vg = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                                    const __m256i vs = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pg->shadow_words + lw0 + j));
                                    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                        if (!cpu_touched_cur ||
                                            _mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, _mm256_setzero_si256())) == 0) {
                                            j += 8u;
                                            continue;
                                        }
                                        const __m256i vgpu = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i*>(pg->gpu_words + lw0 + j));
                                        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                            j += 8u;
                                            continue;
                                        }
                                        uint64_t f8 = 0;
                                        std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                        if ((f8 & 0x0101010101010101ull) == 0ull) {
                                            j += 8u;
                                            continue;
                                        }
                                    }
#else
                                    uint64_t f8 = 0;
                                    if (cpu_touched_cur) std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                    if ((!cpu_touched_cur || (f8 & 0x0101010101010101ull) == 0ull) &&
                                        std::memcmp(pptr + static_cast<size_t>(j) * 4u, pg->shadow_words + lw0 + j, 32u) == 0) {
                                        j += 8u;
                                        continue;
                                    }
#endif
                                }
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t lw = lw0 + j;
                                const uint32_t wi = wi_base + j;
                                const bool def_cpu_reset_l =
                                    cpu_touched_cur && gv == 0u &&
                                    ((was_deferred_l && (pg->shadow_flags[lw] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                                     (deferred_page_reused_l && epw_l[j] != 0u));
                                if (gv != pg->shadow_words[lw] || def_cpu_reset_l) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (!was_deferred_l && !deferred_page_reused_l && guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    } else {
                                        pg->shadow_words[lw] = gv;
                                        const uint8_t def_bit_l = deferred_page_reused_l ? kSsboWordDeferredReuse :
                                            (entry_deferred_l ? kSsboWordDeferredCpuWrote : 0u);
                                        if (gv != 0u) {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuWrote | def_bit_l) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuZeroReset | def_bit_l) & ~kSsboWordCpuWrote);
                                        }
                                        e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                } else if (cpu_touched_cur && gv == 0u &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != 0u) {
                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                    out_patches.Add(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, 0u, gidx, wi});
                                    entry_dirty = true;
                                }
                                ++j;
                            }
                            k += chunk_w;
                        }
                        w += run_w;
                    }
                }
                if (entry_dirty) {
                    __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                    ++local_dirty;
                }
                continue;
            }

            uint32_t* shad_w = e.shadow_words.data();
            const uint32_t* gpu_w = e.gpu_words.data();
            uint8_t* flags_w = e.shadow_flags.data();
            bool chunk_dirty = false;
            uint32_t w = ch.w_begin;
            const uint32_t w_end = ch.w_end;
            while (w < w_end) {
                const uint64_t byte_off = static_cast<uint64_t>(w) * 4ull;
                const uint64_t gva = e.guest_va + byte_off;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (w == ch.w_begin && ep != 0ull && e.cached_tlb_epoch == ep &&
                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                    byte_off + 4ull <= e.cached_contig) {
                    cpu = e.cached_cpu_va + byte_off;
                    contig = e.cached_contig - byte_off;
                } else {
                    cpu = c->tspan_ts(gva, &contig, widx, c->user);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (w_end - w < avail_w) ? (w_end - w) : avail_w;
                if (use_dp && !c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                    uint32_t k = 0;
                    uint32_t forced_deferred_pg16_c = UINT32_MAX;
                    while (k < run_w) {
                        const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                        const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                        uint32_t pg_w = pg_rem_b >> 2;
                        if (pg_w == 0u) pg_w = 1u;
                        if (pg_w > run_w - k) pg_w = run_w - k;
                        const bool cpu_touched = has_dp_loc &&
                            (c->self->IsCpuDirtyPage(caddr) ||
                             (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull)));
                        const bool cpu_touched_cur = has_dp_loc &&
                            (c->self->IsCpuDirtyPageCurFrame(caddr) ||
                             (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull)));
                        if (use_dp && !cpu_touched) {
                            const uint32_t dp_rem_w =
                                (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                            const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                            k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                            continue;
                        }
                        const uint8_t* pptr = c->fastmem + caddr;
                        const uint32_t pg16_c = (w + k) >> 12u;
                        const bool entry_deferred_c = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
                        const bool was_deferred_c =
                            entry_deferred_c &&
                            (pg16_c == forced_deferred_pg16_c || !e.IsPage16kRecentlyCpuDirty(pg16_c, c->cur_frame));
                        if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                            k += pg_w;
                            continue;
                        }
                        if (was_deferred_c && cpu_touched) {
                            forced_deferred_pg16_c = pg16_c;
                            e.MarkPage16kCpuDirtyAtomic(pg16_c, c->cur_frame);
                            __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                        }
                        const uint32_t* pool_w_c = pool ? (reinterpret_cast<const uint32_t*>(pool + e.host_off[0]) + w + k) : nullptr;
                        bool deferred_page_reused_c = false;
                        if (entry_deferred_c && cpu_touched_cur && e.last_gpu_write_frame + 1u < c->cur_frame &&
                            pool_w_c != nullptr && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) != 0) {
                            uint32_t page_diffs = 0u;
                            for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                                uint32_t cgv = 0u;
                                std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                if (cgv != shad_w[w + k + cj] && ++page_diffs >= 4u) break;
                            }
                            if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                                c->self->ssbo_pool_.InvalidateCpuRange(
                                    e.host_off[0] + static_cast<size_t>(w + k) * 4u,
                                    static_cast<size_t>(pg_w) * 4u);
#endif
                                uint32_t cpu_gpu_col = 0u;
                                for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                                    const uint32_t cwi = w + k + cj;
                                    uint32_t cgv = 0u;
                                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                    if (cgv != shad_w[cwi] && pool_w_c[cj] != gpu_w[cwi] && cgv != pool_w_c[cj]) {
                                        if (++cpu_gpu_col >= 4u) {
                                            deferred_page_reused_c = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    for (uint32_t j = 0; j < pg_w;) {
                        if (!was_deferred_c && !deferred_page_reused_c && j + 8u <= pg_w) {
#ifdef __AVX2__
                            const __m256i vg = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                            const __m256i vs = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(shad_w + w + k + j));
                            if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                if (!cpu_touched_cur ||
                                    _mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, _mm256_setzero_si256())) == 0) {
                                    j += 8u;
                                    continue;
                                }
                                const __m256i vgpu = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(gpu_w + w + k + j));
                                if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                    j += 8u;
                                    continue;
                                }
                                uint64_t f8 = 0;
                                std::memcpy(&f8, flags_w + w + k + j, 8);
                                if ((f8 & 0x0101010101010101ull) == 0ull) {
                                    j += 8u;
                                    continue;
                                }
                            }
#else
                            uint64_t f8 = 0;
                            if (cpu_touched_cur) std::memcpy(&f8, flags_w + w + k + j, 8);
                            if ((!cpu_touched_cur || (f8 & 0x0101010101010101ull) == 0ull) &&
                                std::memcmp(pptr + static_cast<size_t>(j) * 4u, shad_w + w + k + j, 32u) == 0) {
                                j += 8u;
                                continue;
                            }
#endif
                        }
                        uint32_t gv = 0;
                        std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                        const uint32_t wi = w + k + j;
                        const bool def_cpu_reset_c =
                            cpu_touched_cur && gv == 0u &&
                            ((was_deferred_c && (flags_w[wi] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                             (deferred_page_reused_c && pool_w_c != nullptr && pool_w_c[j] != 0u));
                        const bool guard_untracked_gpu_c =
                            (!has_dp_loc) && (e.last_gpu_write_frame != 0u) &&
                            (e.last_gpu_write_frame + 4u >= c->cur_frame);
                        if (gv != shad_w[wi] || def_cpu_reset_c) {
                            const uint32_t pv = shad_w[wi];
                            if (!was_deferred_c && !deferred_page_reused_c && guard_untracked_gpu_c && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                shad_w[wi] = gv;
                                e.gpu_words[wi] = pv;
                                flags_w[wi] = static_cast<uint8_t>(
                                    (flags_w[wi] | kSsboWordGpuWrote) &
                                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                            } else {
                                shad_w[wi] = gv;
                                const uint8_t def_bit_c = deferred_page_reused_c ? kSsboWordDeferredReuse :
                                    (entry_deferred_c ? kSsboWordDeferredCpuWrote : 0u);
                                if (gv != 0u) {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote | def_bit_c) & ~kSsboWordCpuZeroReset);
                                } else {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset | def_bit_c) & ~kSsboWordCpuWrote);
                                }
                                e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                out_patches.Add(
                                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                chunk_dirty = true;
                            }
                        } else if (cpu_touched_cur && gv == 0u &&
                                   (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                                   gpu_w[wi] != 0u) {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                            e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                            out_patches.Add(
                                {e.host_off[0] + static_cast<size_t>(wi) * 4u, 0u, gidx, wi});
                            chunk_dirty = true;
                        }
                        ++j;
                    }
                    k += pg_w;
                }
                w += run_w;
            }
            if (chunk_dirty) {
                __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                ++local_dirty;
            }
        }
        if (local_dirty) c->dirty_cnt.fetch_add(local_dirty, std::memory_order_relaxed);
    };

    if (pctx.n_chunks >= 8u) {
        RunParallelFor(pctx.n_chunks, worker_body, &pctx);
    } else {
        worker_body(0u, 1u, 0u, &pctx);
    }

    prof_presync_dirty_ = pctx.dirty_cnt.load(std::memory_order_relaxed);
    for (auto& updates : psync_patches_) pending_cpu_ssbo_patches_.Append(updates);
}

void ParallelRecorder::SyncLargeShadowSubRange(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                               const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t, void*), void* user,
                                               TranslateSpanFn translate_span, uint32_t cur_frame) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va || byte_len < 4u) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || !e.large_shadow || e.host_va[0] == 0 || byte_off >= e.size) return;
    if (e.last_presync_frame == cur_frame && !e.large_shadow->has_pending_init_sync) return;
    const bool use_dp = HasDirtyPageTracking();
    const uint64_t end_b = std::min<uint64_t>(e.size, byte_off + byte_len);
    const uint32_t w0 = static_cast<uint32_t>(byte_off >> 2);
    const uint32_t w1 = static_cast<uint32_t>(end_b >> 2);
    uint32_t w = w0;
    while (w < w1) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (w1 - w < avail_w) ? (w1 - w) : avail_w;
        if (use_dp && !e.large_shadow->has_pending_init_sync &&
            !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        const uint8_t* pptr = fastmem_base + cpu;
        uint32_t k = 0;
        while (k < run_w) {
            const uint32_t wi_base = w + k;
            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
            const uint32_t lrem = kLargeSsboPageWords - lw0;
            const uint32_t chunk_w = (run_w - k < lrem) ? (run_w - k) : lrem;
            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
            if (!pg) {
                k += chunk_w;
                continue;
            }
            const bool force_init = pg->needs_init_sync;
            if (e.last_presync_frame == cur_frame && !force_init) {
                k += chunk_w;
                continue;
            }
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const bool cpu_touched = use_dp &&
                (IsCpuDirtyPage(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPage(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            if (use_dp && !force_init && !cpu_touched) {
                k += chunk_w;
                continue;
            }
            // Without dirty-page tracking (e.g. host .mframe replay or post-grow), a freshly seeded
            // sparse shadow page without init_page_hashes holds live ssbo_pool_ bytes; never clobber
            // it with stale/uncaptured guest RAM.
            if (!use_dp && !force_init && pg->created_frame == cur_frame && !e.large_shadow->HasInitPageHash(page_idx)) {
                k += chunk_w;
                continue;
            }
            const bool cpu_touched_cur = use_dp &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPageCurFrame(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            const bool guard_untracked_gpu =
                (pg->created_frame == cur_frame) &&
                (e.last_gpu_write_frame != 0u) &&
                (e.last_gpu_write_frame + 4u >= cur_frame);
            bool chunk_has_nonzero_cpu = false;
            if (guard_untracked_gpu && !cpu_touched_cur) {
                for (uint32_t j = 0; j < chunk_w; ++j) {
                    const uint32_t lw = lw0 + j;
                    if (lw >= pg->word_count) break;
                    uint32_t gv = 0;
                    std::memcpy(&gv, pptr + static_cast<size_t>(k + j) * 4u, 4);
                    if (gv != 0u && gv != pg->shadow_words[lw]) {
                        chunk_has_nonzero_cpu = true;
                        break;
                    }
                }
            }
            for (uint32_t j = 0; j < chunk_w; ++j) {
                const uint32_t lw = lw0 + j;
                if (lw >= pg->word_count) break;
                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(k + j) * 4u, 4);
                if (gv != pg->shadow_words[lw]) {
                    const uint32_t pv = pg->shadow_words[lw];
                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur && !chunk_has_nonzero_cpu) {
                        pg->shadow_words[lw] = gv;
                        pg->gpu_words[lw] = pv;
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                        continue;
                    }
                    const uint32_t wi = wi_base + j;
                    pg->shadow_words[lw] = gv;
                    if (gv != 0u) {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                    } else {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    }
                    if (ctx_ && ctx_->CmdUpdateBuffer != nullptr) {
                        pending_cpu_ssbo_patches_.Add(
                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                    } else {
                        const size_t poff = e.host_off[0] + static_cast<size_t>(wi) * 4u;
                        std::memcpy(ssbo_pool_.MappedBase() + poff, &gv, 4);
                        ssbo_pool_.FlushCpuRange(poff, 4u);
                        pg->gpu_words[lw] = gv;
                        pg->block_hash.valid = false;
                    }
                }
            }
            if (force_init && lw0 == 0u && chunk_w >= pg->word_count) {
                pg->needs_init_sync = false;
            }
            k += chunk_w;
        }
        w += run_w;
    }
    if (e.large_shadow->has_pending_init_sync) {
        bool any_left = false;
        for (const auto& pg_ptr : e.large_shadow->pages) {
            if (pg_ptr && pg_ptr->needs_init_sync) {
                any_left = true;
                break;
            }
        }
        e.large_shadow->has_pending_init_sync = any_left;
    }
}

} // namespace mariachii::gpu
