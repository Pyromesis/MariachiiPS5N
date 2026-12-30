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

inline size_t StorageBucket(uint64_t gva, size_t mask) {
    const uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
    return static_cast<size_t>(h ^ (h >> 33)) & mask;
}

// Only an exact resident writer can prove coverage. Collisions, subranges
// and partially active allocations still go through the interval index.
template<class Entries>
inline bool ExactWriterCovers(const std::vector<int32_t>& buckets, const Entries& entries,
                              uint64_t gva, uint32_t size) {
    if (buckets.empty() || !size) return false;
    const auto idx = static_cast<size_t>(buckets[StorageBucket(gva, buckets.size() - 1)]);
    if (idx >= entries.size()) return false;
    const auto& e = entries[idx];
    return e.guest_va == gva && e.gpu_written && e.host_va[0] && size <= e.size &&
           (!e.gw_active_size || size <= e.gw_active_size);
}

// Only immutable UBO descriptors can be proved during the owner pass.
// The caller excludes splices and leaves all GPU-backed and indirect
// sources for the ordered check after alias resolution.
template<class Pipeline, class MapUbo, class Covers>
inline bool DirectWritersCovered(const Pipeline& pipeline, const DrawCbufBlock& block,
                                 MapUbo map_ubo, Covers covers) {
    for (uint8_t i : pipeline.ssbo_binding_indices) {
        const auto& b = pipeline.bindings[i];
        if (!b.is_written) continue;
        if (b.indirect_offset != UINT32_MAX || b.cbuf_index >= 18u || b.count != 1u ||
            b.is_bare_pointer) return false;
        const uint32_t st = shader::StageMaskToCbufStage(b.stage_mask);
        const uint32_t bit = 1u << b.cbuf_index;
        if (st >= 3 || !(block.valid_mask[st] & block.present_mask[st] & bit)) return false;
        const auto& ce = block.Entry(st, b.cbuf_index);
        if (ce.size < 16 || b.cbuf_offset > ce.size - 16) return false;
        const auto* ptr = map_ubo(ce.host_va, b.cbuf_offset);
        if (!ptr) return false;
        uint64_t desc[2];
        std::memcpy(desc, ptr, sizeof(desc));
        const uint64_t va = desc[0] & 0xfffffffff0ull;
        const uint64_t size = desc[1];
        if (va < 0x100000ull || size < 4 || size > 64u * 1024u * 1024u || (size & 3u) ||
            !covers(va, static_cast<uint32_t>(size))) return false;
    }
    return true;
}

inline bool SharesWriterCheck(const DrawPacket* draws, const DrawResources* resources, uint32_t di) {
    const auto& dr = resources[di];
    const auto* block = dr.cbufs;
    if (!block || dr.tess || block->owner_draw >= di) return false;
    const uint32_t owner = block->owner_draw;
    return resources[owner].cbufs == block && !resources[owner].tess &&
           draws[owner].pipeline_id == draws[di].pipeline_id;
}

// Slice the logical concatenation without copying any draw IDs. Producer
// chunks may have very different numbers of shader writes.
template<size_t N, class Fn>
inline void VisitWriteCandidates(const std::vector<uint32_t> (&lists)[N], uint32_t begin,
                                 uint32_t end, Fn visit) {
    for (const auto& list : lists) {
        if (begin >= end) break;
        const uint32_t n = static_cast<uint32_t>(list.size());
        if (begin < n) visit(list.data() + begin, std::min(end, n) - begin);
        if (end <= n) break;
        end -= n;
        begin = begin > n ? begin - n : 0u;
    }
}

using BdaSpanEntry = mariachii::gpu::BdaSpanEntry;
using BdaMergeScratch = mariachii::gpu::BdaMergeScratch;

inline void LimitBdaSpans(std::vector<BdaSpanEntry>& out, size_t max_spans) {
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

// Overlay a disjoint, ordered list above an ordered lower-priority list.
inline void OverlayPriorityBdaBase(const std::vector<BdaSpanEntry>& base,
                                   const std::vector<BdaSpanEntry>& extra,
                                   size_t max_spans,
                                   std::vector<BdaSpanEntry>& out) {
    out.clear();
    if (max_spans == 0u || (base.empty() && extra.empty())) return;
    const size_t want = base.size() + extra.size();
    if (out.capacity() < want) out.reserve(want);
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
    LimitBdaSpans(out, max_spans);
}

// For a common start and priority the longest span covers every shorter
// contender. Equal lengths pick the smaller BDA, just as in the final sort.
inline bool EarlierBdaSpan(const BdaSpanEntry& a, const BdaSpanEntry& b) {
    if (a.prio != b.prio) return a.prio > b.prio;
    if (a.gva != b.gva) return a.gva < b.gva;
    if (a.gend != b.gend) return a.gend > b.gend;
    return a.bda < b.bda;
}

inline void AddCbufSpan(std::vector<BdaSpanEntry>& spans, BdaSpanDedupSlot* table,
                        uint32_t mask, uint32_t epoch, const BdaSpanEntry& span) {
    uint64_t h = (span.gva >> 4) * 0x9e3779b97f4a7c15ull;
    const uint32_t slot = static_cast<uint32_t>(h ^ (h >> 32));
    for (uint32_t probe = 0; probe < 4; ++probe) {
        auto& key = table[(slot + probe) & mask];
        if (key.epoch != epoch) {
            key = {span.gva, static_cast<uint32_t>(spans.size()), epoch};
            break;
        }
        if (key.gva == span.gva) {
            auto& best = spans[key.index];
            if (EarlierBdaSpan(span, best)) best = span;
            return;
        }
    }
    spans.push_back(span);
}

inline void MergePriorityBdaSpans(std::vector<BdaSpanEntry>& raw_spans,
                                  size_t max_spans,
                                  std::vector<BdaSpanEntry>& out,
                                  BdaMergeScratch& scratch) {
    out.clear();
    if (raw_spans.empty() || !max_spans) return;
    if (!std::is_sorted(raw_spans.begin(), raw_spans.end(), EarlierBdaSpan))
        std::sort(raw_spans.begin(), raw_spans.end(), EarlierBdaSpan);

    // Within a priority, earlier starts always win. Only an uncovered suffix
    // can contribute. Finish a whole priority before overlaying the next one,
    // so neither fragmentation nor an output cap changes who owns a byte.
    size_t i = 0;
    while (i < raw_spans.size()) {
        const auto prio = raw_spans[i].prio;
        const bool first = out.empty();
        auto& layer = first ? out : scratch.layer;
        layer.clear();
        while (i < raw_spans.size() && raw_spans[i].prio == prio) {
            const auto& s = raw_spans[i++];
            if (s.gend <= s.gva) continue;
            uint64_t lo = s.gva;
            if (!layer.empty()) {
                auto& prev = layer.back();
                lo = std::max(lo, prev.gend);
                if (lo >= s.gend) continue;
                if (lo == prev.gend && prev.bda + (lo - prev.gva) == s.bda + (lo - s.gva)) {
                    prev.gend = s.gend;
                    continue;
                }
            }
            layer.push_back({lo, s.gend, s.bda + (lo - s.gva), prio});
        }
        if (!first && !layer.empty()) {
            OverlayPriorityBdaBase(out, layer, SIZE_MAX, scratch.combined);
            out.swap(scratch.combined);
        }
    }
    LimitBdaSpans(out, max_spans);
}

inline void MergePriorityBdaSpans(std::vector<BdaSpanEntry>& raw_spans, size_t max_spans,
                                  std::vector<BdaSpanEntry>& out) {
    BdaMergeScratch scratch;
    MergePriorityBdaSpans(raw_spans, max_spans, out, scratch);
}

} // namespace mariachii::gpu::resolve_internal
