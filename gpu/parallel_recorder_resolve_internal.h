// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "gpu/guest_span_read.h"
#include "gpu/parallel_recorder_internal.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

namespace mariachii::gpu::resolve_internal {

struct BatchTransferRange {
    uint64_t lo = 0;
    uint64_t hi = 0;
};
struct BatchTransferUploadSrc {
    uint64_t dst_gva = 0;
    uint64_t dst_hva = 0;
    uint64_t bytes = 0;
};
struct BatchTransferDeferredFill {
    uint32_t pass_index = 0;
    uint32_t before_cs_index = UINT32_MAX;
    uint32_t first_region = 0;
    uint32_t region_count = 0;
    bool src_in_ssbo = false;
};
struct BatchTransferScratch {
    std::vector<BatchTransferRange> upload_dsts;
    std::vector<BatchTransferUploadSrc> upload_srcs;
    std::vector<BatchTransferDeferredFill> deferred_fills;
    std::vector<VkBufferCopy> deferred_regions;
    std::vector<uint32_t> batch_cs_indices;
    void Clear() {
        upload_dsts.clear();
        upload_srcs.clear();
        deferred_fills.clear();
        deferred_regions.clear();
        batch_cs_indices.clear();
    }
};

extern BatchTransferScratch g_bt_scratch;

struct BdaTableCacheEntry {
    const ParallelRecorder* self = nullptr;
    uint64_t tbl_gva = 0ull;
    uint64_t tbl_sz_hint = 0ull;
    uint64_t shadow_hva = 0ull;
    uint32_t shadow_sz = 0u;
    uint32_t frame = 0u;
};
constexpr size_t kMaxBdaTableCache = 32u;

extern std::mutex g_bda_tbl_mtx;
extern BdaTableCacheEntry g_bda_tbl_cache[kMaxBdaTableCache];
extern uint32_t g_bda_tbl_cache_cnt;

void StoreBdaTableCache(const ParallelRecorder* self, uint64_t tbl_gva, uint64_t hint,
                        uint64_t shva, uint32_t ssz, uint32_t frame);

template <class RemapFn>
inline void RelocateBdaShadowTables(const ParallelRecorder* self, uint32_t frame,
                                    DeviceBumpBuffer& ubo_ring,
                                    const std::vector<ComputeDispatchPacket>* computes,
                                    const shader::PipelineCache& pipelines,
                                    const RemapFn& remap_va_sz) {
    uint8_t* const ubo_cpu = ubo_ring.MappedBase();
    const uint64_t ubo_gpu = ubo_ring.GpuBase();
    const uint64_t ubo_cap = static_cast<uint64_t>(ubo_ring.Capacity());
    if (ubo_cpu == nullptr || ubo_gpu == 0ull || ubo_cap < 16ull) return;

    // 1) Relocate Wave 24B BDA buffer shadow tables (16-byte {ehva, out_sz, epad} entries).
    struct ShadowSlice { uint64_t hva; uint32_t sz; };
    ShadowSlice bda_tables[kMaxBdaTableCache]{};
    uint32_t bda_tbl_cnt = 0u;
    {
        std::lock_guard<std::mutex> lk(g_bda_tbl_mtx);
        for (uint32_t i = 0u; i < g_bda_tbl_cache_cnt; ++i) {
            const auto& e = g_bda_tbl_cache[i];
            if (e.self == self && e.frame == frame && e.shadow_hva >= ubo_gpu &&
                e.shadow_sz >= 16u && (e.shadow_hva - ubo_gpu) <= ubo_cap &&
                e.shadow_sz <= ubo_cap - (e.shadow_hva - ubo_gpu)) {
                bda_tables[bda_tbl_cnt++] = {e.shadow_hva, e.shadow_sz};
            }
        }
    }
    for (uint32_t ti = 0u; ti < bda_tbl_cnt; ++ti) {
        const uint64_t rel = bda_tables[ti].hva - ubo_gpu;
        const uint32_t bytes = bda_tables[ti].sz & ~15u;
        uint8_t* const dst = ubo_cpu + rel;
        bool dirty = false;
        for (uint32_t off = 0u; off < bytes; off += 16u) {
            uint64_t ehva = 0ull;
            uint32_t out_sz = 0u;
            std::memcpy(&ehva, dst + off, 8u);
            std::memcpy(&out_sz, dst + off + 8u, 4u);
            if (ehva == 0ull || out_sz == 0u) continue;
            const uint64_t orig_va = ehva;
            const uint32_t orig_sz = out_sz;
            remap_va_sz(ehva, out_sz);
            if (ehva != orig_va || out_sz != orig_sz) {
                std::memcpy(dst + off, &ehva, 8u);
                std::memcpy(dst + off + 8u, &out_sz, 4u);
                dirty = true;
            }
        }
        if (dirty) ubo_ring.FlushCpuRange(static_cast<size_t>(rel), bytes);
    }

    // 2) Relocate Wave 25 compute BDA span tables (16B header + span_cnt * 32B {gva, gend, bda, flags}).
    if (computes == nullptr) return;
    uint64_t seen_span_va[16]{};
    uint32_t seen_cnt = 0u;
    for (const auto& c : *computes) {
        const auto* cp = c.pipeline_id ? pipelines.FindById(c.pipeline_id) : nullptr;
        if (!cp) continue;
        for (uint8_t bi : cp->resolve_binding_indices) {
            if (bi >= cp->bindings.size() || bi >= kMaxShaderBindings) continue;
            if (!shader::IsBdaSpanTableBinding(cp->bindings[bi])) continue;
            const uint64_t thva = c.bound_ssbo_va[bi];
            if (thva < ubo_gpu || (thva - ubo_gpu) + 16ull > ubo_cap) continue;
            bool dup = false;
            for (uint32_t s = 0u; s < seen_cnt; ++s) {
                if (seen_span_va[s] == thva) { dup = true; break; }
            }
            if (dup) continue;
            if (seen_cnt < 16u) seen_span_va[seen_cnt++] = thva;
            const uint64_t rel = thva - ubo_gpu;
            uint8_t* const tbl = ubo_cpu + rel;
            uint64_t span_cnt64 = 0ull;
            std::memcpy(&span_cnt64, tbl, 8u);
            const uint64_t max_cnt = (ubo_cap - rel - 16ull) / 32ull;
            const uint32_t span_cnt = static_cast<uint32_t>(std::min<uint64_t>(span_cnt64, max_cnt));
            bool dirty = false;
            for (uint32_t si = 0u; si < span_cnt; ++si) {
                uint8_t* const rec = tbl + 16u + static_cast<size_t>(si) * 32u;
                uint64_t gva = 0ull, gend = 0ull, bda = 0ull;
                std::memcpy(&gva, rec + 0u, 8u);
                std::memcpy(&gend, rec + 8u, 8u);
                std::memcpy(&bda, rec + 16u, 8u);
                if (bda == 0ull || gend <= gva) continue;
                uint32_t span_sz = static_cast<uint32_t>(std::min<uint64_t>(gend - gva, UINT32_MAX));
                const uint64_t orig_bda = bda;
                remap_va_sz(bda, span_sz);
                if (bda != orig_bda) {
                    std::memcpy(rec + 16u, &bda, 8u);
                    dirty = true;
                }
            }
            if (dirty) {
                ubo_ring.FlushCpuRange(static_cast<size_t>(rel),
                                       16u + static_cast<size_t>(span_cnt) * 32u);
            }
        }
    }
}

inline uint64_t TexProfNowNs() {
    return platform::NowNs();
}

template<class Relocate>
inline void RelocateComputeBindings(std::vector<ComputeDispatchPacket>& computes,
                                    const shader::PipelineCache& pipelines, const Relocate& relocate) {
    for (auto& c : computes) {
        const auto* cp = c.pipeline_id ? pipelines.FindById(c.pipeline_id) : nullptr;
        if (!cp) continue;
        for (uint8_t bi : cp->resolve_binding_indices) {
            if (c.bound_ssbo_va[bi]) relocate(c.bound_ssbo_va[bi], c.bound_ssbo_sz[bi]);
        }
    }
}

// Canonical GPU-written SSBO range-overlap check shared by parallel worker,
// serial resolve, and capture paths (zero allocations, zero locks).
inline bool GwRangeOverlaps(uint64_t a_va, uint64_t a_sz,
                            uint64_t b_va, uint64_t b_sz) noexcept {
    if (a_sz == 0ull || b_sz == 0ull) return false;
    const uint64_t a_end = (UINT64_MAX - a_va < a_sz) ? UINT64_MAX : (a_va + a_sz);
    const uint64_t b_end = (UINT64_MAX - b_va < b_sz) ? UINT64_MAX : (b_va + b_sz);
    return a_va < b_end && b_va < a_end;
}

inline bool GwPointInRange(uint64_t va, uint64_t base, uint64_t size) noexcept {
    return size != 0ull && va >= base && (va - base) < size;
}

using BdaSpanEntry = mariachii::gpu::BdaSpanEntry;
using BdaMergeEvent = mariachii::gpu::BdaMergeEvent;
using BdaMergeScratch = mariachii::gpu::BdaMergeScratch;

inline void MergePriorityBdaSpans(std::vector<BdaSpanEntry>& raw_spans,
                                  size_t max_spans,
                                  std::vector<BdaSpanEntry>& out,
                                  BdaMergeScratch& scratch) {
    out.clear();
    if (raw_spans.empty() || max_spans == 0u) return;
    std::sort(raw_spans.begin(), raw_spans.end(), [](const BdaSpanEntry& a, const BdaSpanEntry& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        if (a.gva != b.gva) return a.gva < b.gva;
        if ((a.gend - a.gva) != (b.gend - b.gva)) return (a.gend - a.gva) > (b.gend - b.gva);
        return a.bda < b.bda;
    });
    const size_t n = raw_spans.size();
    auto& events = scratch.events;
    events.clear();
    if (events.capacity() < n * 2u) events.reserve(n * 2u);
    for (size_t i = 0u; i < n; ++i) {
        if (raw_spans[i].gva >= raw_spans[i].gend) continue;
        events.push_back({raw_spans[i].gva, static_cast<uint32_t>(i), 1u});
        events.push_back({raw_spans[i].gend, static_cast<uint32_t>(i), 0u});
    }
    if (events.empty()) return;
    std::sort(events.begin(), events.end(), [](const BdaMergeEvent& a, const BdaMergeEvent& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.is_start < b.is_start;
    });
    auto& closed = scratch.closed;
    closed.assign(n, 0u);
    auto& heap = scratch.heap;
    heap.clear();
    if (heap.capacity() < 64u) heap.reserve(64u);
    auto heap_push = [&](uint32_t r) {
        heap.push_back(r);
        std::push_heap(heap.begin(), heap.end(), std::greater<uint32_t>{});
    };
    auto heap_top = [&]() -> uint32_t {
        while (!heap.empty() && closed[heap.front()]) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<uint32_t>{});
            heap.pop_back();
        }
        return heap.empty() ? UINT32_MAX : heap.front();
    };
    if (out.capacity() < std::min(n, max_spans)) out.reserve(std::min(n, max_spans));
    size_t ei = 0u;
    uint64_t cur_x = events[0].x;
    while (ei < events.size()) {
        while (ei < events.size() && events[ei].x == cur_x) {
            const BdaMergeEvent ev = events[ei++];
            if (ev.is_start) {
                heap_push(ev.rank);
            } else {
                closed[ev.rank] = 1u;
            }
        }
        if (ei >= events.size()) break;
        const uint64_t next_x = events[ei].x;
        if (next_x > cur_x) {
            const uint32_t best = heap_top();
            if (best != UINT32_MAX) {
                const auto& sp = raw_spans[best];
                const uint64_t bda = sp.bda + (cur_x - sp.gva);
                if (!out.empty() && out.back().gend == cur_x && out.back().prio == sp.prio &&
                    out.back().bda + (cur_x - out.back().gva) == bda) {
                    out.back().gend = next_x;
                } else {
                    out.push_back({cur_x, next_x, bda, sp.prio});
                }
            }
        }
        cur_x = next_x;
    }
    if (out.size() > max_spans) {
        size_t cnt[3]{};
        for (const auto& sp : out) {
            const uint32_t p = (sp.prio <= 2u) ? sp.prio : 2u;
            ++cnt[p];
        }
        size_t rem = max_spans;
        size_t keep[3]{};
        for (int p = 2; p >= 0; --p) {
            const size_t take = std::min(cnt[p], rem);
            keep[p] = take;
            rem -= take;
        }
        size_t w = 0u;
        for (size_t i = 0u; i < out.size(); ++i) {
            const uint32_t p = (out[i].prio <= 2u) ? out[i].prio : 2u;
            if (keep[p] > 0u) {
                --keep[p];
                out[w++] = out[i];
            }
        }
        out.resize(w);
    }
}

inline void MergePriorityBdaSpans(std::vector<BdaSpanEntry>& raw_spans,
                                  size_t max_spans,
                                  std::vector<BdaSpanEntry>& out) {
    BdaMergeScratch scratch;
    MergePriorityBdaSpans(raw_spans, max_spans, out, scratch);
}

// Fast O(N + M) overlay of a pre-merged, sorted, disjoint priority-2 base list over a pre-merged,
// sorted, disjoint priority<=1 extra list. Produces the exact same output as MergePriorityBdaSpans
// on the union of both input sets.
inline void OverlayPriorityBdaBase(const std::vector<BdaSpanEntry>& base,
                                   const std::vector<BdaSpanEntry>& extra,
                                   size_t max_spans,
                                   std::vector<BdaSpanEntry>& out) {
    out.clear();
    if (max_spans == 0u || (base.empty() && extra.empty())) return;
    const size_t want = base.size() + extra.size();
    if (out.capacity() < std::min(want, max_spans + 64u)) {
        out.reserve(std::min(want, max_spans + 64u));
    }
    auto emit = [&](uint64_t gva, uint64_t gend, uint64_t bda, uint8_t prio) {
        if (gva >= gend) return;
        if (!out.empty() && out.back().gend == gva && out.back().prio == prio &&
            out.back().bda + (gva - out.back().gva) == bda) {
            out.back().gend = gend;
        } else {
            out.push_back({gva, gend, bda, prio});
        }
    };
    size_t i = 0u;
    size_t j = 0u;
    uint64_t emitted_end = 0ull;
    while (j < extra.size()) {
        const auto& ex = extra[j];
        uint64_t cur = (ex.gva > emitted_end) ? ex.gva : emitted_end;
        if (cur >= ex.gend) {
            ++j;
            continue;
        }
        while (cur < ex.gend) {
            while (i < base.size() && base[i].gend <= cur) {
                emit(base[i].gva, base[i].gend, base[i].bda, base[i].prio);
                if (base[i].gend > emitted_end) emitted_end = base[i].gend;
                ++i;
            }
            if (i < base.size() && base[i].gva < ex.gend) {
                if (cur < base[i].gva) {
                    emit(cur, base[i].gva, ex.bda + (cur - ex.gva), ex.prio);
                }
                emit(base[i].gva, base[i].gend, base[i].bda, base[i].prio);
                if (base[i].gend > emitted_end) emitted_end = base[i].gend;
                cur = emitted_end;
                ++i;
            } else {
                emit(cur, ex.gend, ex.bda + (cur - ex.gva), ex.prio);
                if (ex.gend > emitted_end) emitted_end = ex.gend;
                cur = ex.gend;
            }
        }
        ++j;
    }
    while (i < base.size()) {
        emit(base[i].gva, base[i].gend, base[i].bda, base[i].prio);
        ++i;
    }
    if (out.size() > max_spans) {
        size_t cnt[3]{};
        for (const auto& sp : out) {
            const uint32_t p = (sp.prio <= 2u) ? sp.prio : 2u;
            ++cnt[p];
        }
        size_t rem = max_spans;
        size_t keep[3]{};
        for (int p = 2; p >= 0; --p) {
            const size_t take = std::min(cnt[p], rem);
            keep[p] = take;
            rem -= take;
        }
        size_t w = 0u;
        for (size_t idx = 0u; idx < out.size(); ++idx) {
            const uint32_t p = (out[idx].prio <= 2u) ? out[idx].prio : 2u;
            if (keep[p] > 0u) {
                --keep[p];
                out[w++] = out[idx];
            }
        }
        out.resize(w);
    }
}

} // namespace mariachii::gpu::resolve_internal
