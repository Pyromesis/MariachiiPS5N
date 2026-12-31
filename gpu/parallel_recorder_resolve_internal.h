// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "gpu/guest_span_read.h"
#include "gpu/resolve_ranges.h"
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

} // namespace mariachii::gpu::resolve_internal
