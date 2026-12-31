// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/draw_packet.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// Computes the exact guest byte span required to upload a vertex stream.
// Instanced streams depend strictly on instance count (never max vertex index).
inline uint64_t ComputeStreamUploadBytes(uint32_t stride,
                                       bool is_instanced,
                                       uint32_t divisor,
                                       uint64_t first_instance,
                                       uint64_t instance_count,
                                       uint64_t mv,
                                       uint64_t bias_elems,
                                       uint64_t vertex_count,
                                       bool is_indirect,
                                       uint32_t vblim,
                                       uint64_t zero_stride_bytes) noexcept {
    if (stride == 0u) {
        const uint64_t bias_bytes = bias_elems * stride;
        const uint64_t vblim_eff = (vblim > bias_bytes) ? (static_cast<uint64_t>(vblim) - bias_bytes) : 0ull;
        uint64_t vbytes = zero_stride_bytes;
        if (vblim_eff > 0u && vbytes > vblim_eff) vbytes = vblim_eff;
        return vbytes;
    }
    const uint64_t bias_bytes = bias_elems * stride;
    const uint64_t vblim_eff = (vblim > bias_bytes) ? (static_cast<uint64_t>(vblim) - bias_bytes) : 0ull;
    uint64_t elem_cnt = 0ull;
    if (is_instanced) {
        uint64_t inst_cnt = first_instance + instance_count;
        if (divisor == 0u) {
            inst_cnt = first_instance + 1ull;
        } else if (divisor > 1u) {
            inst_cnt = first_instance + ((instance_count + static_cast<uint64_t>(divisor) - 1ull) /
                                         static_cast<uint64_t>(divisor));
        }
        if (is_indirect && vblim == 0u) {
            const uint64_t min_ind_inst = first_instance + 2048ull;
            if (min_ind_inst > inst_cnt) inst_cnt = min_ind_inst;
        }
        elem_cnt = (inst_cnt > 0ull) ? inst_cnt : 1ull;
    } else {
        elem_cnt = (mv > bias_elems) ? (mv - bias_elems) : 0ull;
    }
    uint64_t vbytes = static_cast<uint64_t>(stride) * elem_cnt;
    if (is_indirect) {
        if (vblim > 0u) {
            vbytes = vblim_eff;
        } else {
            if (vertex_count == 0u) vbytes = 0ull;
            if (!is_instanced && vbytes < 65536ull) vbytes = 65536ull;
            if (is_instanced && vbytes > 262144ull) vbytes = 262144ull;
        }
    } else {
        if (vblim > 0u && vbytes > vblim_eff) {
            vbytes = vblim_eff;
        }
        if (vbytes == 0ull) {
            vbytes = static_cast<uint64_t>(stride) * 64ull;
        }
    }
    return vbytes;
}

// One per preflight lane and invocation. Timestamps preserve MRU order
// without shifting whole spans as a draw alternates between streams.
class VertexSpanCache {
    struct Span {
        uint64_t gva, length, cpu, last;
    };
    Span spans_[4]{};
    uint64_t epoch_ = 0;
    uint64_t clock_ = 0;

public:
    template<class Translate>
    uint64_t Lookup(uint64_t gva, uint64_t* contiguous, uint64_t epoch, Translate translate) {
        if (__builtin_expect(epoch != epoch_, 0)) {
            for (auto& entry : spans_) entry = {};
            epoch_ = epoch;
        }
        for (auto& entry : spans_) {
            const uint64_t offset = gva - entry.gva;
            if (offset < entry.length) {
                entry.last = ++clock_;
                *contiguous = entry.length - offset;
                return entry.cpu + offset;
            }
        }
        const uint64_t cpu = translate(gva, contiguous);
        const uint64_t length = *contiguous;
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || length == 0 ||
            length > UINT64_MAX - gva || length > 0x4000000000ull - cpu) return cpu;

        Span* oldest = spans_;
        for (auto& entry : spans_) {
            // A later aligned block probe can cover the entire original
            // unaligned tail. Keep both lookups in a single slot.
            if (entry.length && entry.gva >= gva && entry.gva + entry.length == gva + length &&
                entry.cpu == cpu + (entry.gva - gva)) {
                oldest = &entry;
                break;
            }
            if (entry.last < oldest->last) oldest = &entry;
        }
        *oldest = {gva, length, cpu, ++clock_};
        return cpu;
    }
};

struct SpanCache1 {
    uint64_t last_gva = 0ull;
    uint64_t last_end = 0ull;
    uint64_t last_cpu = 0ull;
};

template <typename TranslateSpanFn, typename DirtyRangeFn>
inline bool IsDiscontinuousRangeCpuDirty(uint64_t gva,
                                         uint32_t size,
                                         TranslateSpanFn&& translate_span,
                                         DirtyRangeFn&& is_dirty,
                                         SpanCache1& cache,
                                         uint64_t* out_cpu0 = nullptr,
                                         uint64_t* out_contig0 = nullptr) {
    if (out_cpu0) *out_cpu0 = 0ull;
    if (out_contig0) *out_contig0 = 0ull;
    if (size == 0u) return false;
    uint64_t off = 0ull;
    while (off < size) {
        const uint64_t cur = gva + off;
        uint64_t cva = 0ull;
        uint64_t contig = 0ull;
        if (cur >= cache.last_gva && cur < cache.last_end) {
            const uint64_t delta = cur - cache.last_gva;
            cva = cache.last_cpu + delta;
            contig = cache.last_end - cur;
        } else {
            cva = translate_span(cur, &contig);
            if (cva >= 0x100000ull && cva < 0x4000000000ull && contig > 0ull) {
                cache.last_gva = cur;
                cache.last_end = cur + contig;
                cache.last_cpu = cva;
            }
        }
        if (off == 0ull) {
            if (out_cpu0) *out_cpu0 = cva;
            if (out_contig0) *out_contig0 = contig;
        }
        const uint64_t rem = static_cast<uint64_t>(size) - off;
        const uint64_t step = (contig > 0ull)
                                  ? ((rem < contig) ? rem : contig)
                                  : (0x1000ull - (cur & 0xFFFull));
        if (cva >= 0x100000ull && cva < 0x4000000000ull && contig > 0ull && is_dirty(cva, step)) {
            return true;
        }
        off += (step > 0ull) ? step : 0x1000ull;
    }
    return false;
}

using SafeReadGuestCpuFn = bool (*)(uint64_t cpu_va, void* dst, size_t bytes, void* user);

inline bool SafeReadGuestCpuBytes(const uint8_t* fastmem_base,
                                  uint64_t cpu_va,
                                  void* dst,
                                  size_t bytes,
                                  SafeReadGuestCpuFn safe_fn,
                                  void* safe_user) noexcept {
    if (dst == nullptr || bytes == 0u) return true;
    if (safe_fn != nullptr) {
        return safe_fn(cpu_va, dst, bytes, safe_user);
    }
    if (fastmem_base == nullptr || cpu_va < 0x100000ull || cpu_va >= 0x4000000000ull ||
        bytes > 0x4000000000ull - cpu_va) {
        return false;
    }
    std::memcpy(dst, fastmem_base + cpu_va, bytes);
    return true;
}

// Plan CPU spans from compact draw metadata. While parsing, only provisional
// hash slots are assigned. The sealed frame owns all guest reads, residency
// checks and ring allocations.
struct GeometryPlan {
    static constexpr uint16_t kNoParent = UINT16_MAX;
    struct VbDedupSlot {
        uint64_t cpu_va;
        uint64_t host_off;
        uint32_t sz;
        uint32_t parent_off;
        uint32_t epoch;
        uint16_t parent_slot;
        uint8_t copied;
        uint8_t static_hit;
    };
    static_assert(sizeof(VbDedupSlot) == 32);
    struct Stream {
        uint64_t cpu;
        uint32_t bytes;
        uint16_t slot;
        uint16_t sub_off;
    };
    // Each worker reads the header and the active streams together.
    // Stream zero fits in the header line, streams one to four in the next.
    struct alignas(64) CachedDrawVb {
        uint64_t ib_cpu_off;
        uint64_t mv;
        uint32_t ib_bytes;
        int32_t vb_vertex_bias;
        int32_t cand_vb_bias;
        uint16_t vb_mask;
        uint16_t vb_split_mask;
        uint16_t vb_presnap_mask; // snapshot bytes cannot be deduplicated by CPU address
        uint16_t ib_dedup_slot;
        uint8_t ib_in_span;
        uint8_t ib_u8_widen;
        uint8_t ib_presnap;
        uint8_t needs_serial;
        uint8_t ib_has_minmax;
        Stream vb[16];
        uint64_t ib_cpu;
    };
    static_assert(sizeof(Stream) == 16 && offsetof(CachedDrawVb, vb) == 48);
    static_assert(sizeof(CachedDrawVb) == 320);
    struct VbSpan {
        uint64_t cpu_va;
        uint32_t sz;
        uint32_t slot;
    };

    static constexpr uint32_t kSlots = 32768u;
    static constexpr uint32_t kMask = kSlots - 1u;
    static uint32_t Hash(uint64_t va) {
        return static_cast<uint32_t>((((va >> 4) * 0x9e3779b9u) >> 17) & kMask);
    }

    VbDedupSlot table[kSlots]{};
    uint32_t epoch = 0;
    uint32_t merged = 0;
    std::vector<CachedDrawVb> records;
    std::vector<uint32_t> unique, roots, serial;
    std::vector<VbSpan> spans, spans_tmp;

    // Record the exact contribution of each speculative binding. The final
    // index scan or a late snapshot can shrink a maximum shared by many draws.
    struct Contribution {
        uint32_t bytes;
        uint16_t draw, slot;
    };
    static constexpr uint32_t kMaxContributions = kSlots * 2;
    std::vector<Contribution> contributions;
    std::vector<uint32_t> missing;
    uint8_t confirmed[kSlots]{};
    uint32_t prefix = 0;
    bool overflow = false;

    GeometryPlan() {
        contributions.reserve(kMaxContributions);
        missing.reserve(kSlots);
        unique.reserve(kSlots);
        roots.reserve(kSlots);
        serial.reserve(kSlots);
        spans.reserve(kSlots);
        spans_tmp.reserve(kSlots);
        records.reserve(32768u);
    }

    void ResetSlots() {
        overflow = false;
        unique.clear();
        serial.clear();
        merged = 0;
        if (++epoch == 0) {
            for (auto& slot : table) slot.epoch = 0;
            epoch = 1;
        }
    }

    void BeginPrefix() {
        prefix = 0;
        contributions.clear();
        ResetSlots();
    }

    template<class Ready>
    void AppendPrefix(uint32_t end, Ready ready) {
        if (overflow || end <= prefix || end > kSlots || end > records.size()) return;
        std::fill(confirmed + prefix, confirmed + end, uint8_t{0});
        Accumulate<true>(prefix, end, nullptr, nullptr, ready);
        prefix = end;
    }

    template<bool Predict, class Ready>
    void Accumulate(size_t first, size_t end, const DrawPacket* draws,
                    const uint32_t* ids, Ready ready) {
        uint64_t last_vb_va[kMaxVbStreams];
        uint16_t last_vb_sl[kMaxVbStreams];
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
            last_vb_va[s] = UINT64_MAX;
            last_vb_sl[s] = UINT16_MAX;
        }
        uint64_t last_ib_va = UINT64_MAX;
        uint16_t last_ib_sl = UINT16_MAX;
        struct MiniDedup { uint64_t va; uint32_t sz; uint16_t slot; uint16_t pad; };
        MiniDedup mini[128]{};
        auto reserve_vb_max = [&](uint64_t cpu_va, uint32_t sz) -> uint16_t {
            if (cpu_va > UINT64_MAX - sz) return UINT16_MAX;
            const uint32_t mi = static_cast<uint32_t>(((cpu_va >> 4) ^ (cpu_va >> 13)) & 127u);
            auto& ms = mini[mi];
            if (ms.va == cpu_va) {
                if (sz > ms.sz) {
                    ms.sz = sz;
                    if (sz > table[ms.slot].sz) table[ms.slot].sz = sz;
                }
                return ms.slot;
            }
            const uint32_t slot = Hash(cpu_va);
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t i = (slot + p) & kMask;
                if (table[i].epoch == epoch && table[i].cpu_va == cpu_va) {
                    if (sz > table[i].sz) table[i].sz = sz;
                    ms = {cpu_va, table[i].sz, static_cast<uint16_t>(i), 0u};
                    return static_cast<uint16_t>(i);
                }
                if (table[i].epoch != epoch) {
                    table[i] = {cpu_va, 0ull, sz, 0u, epoch, kNoParent, 0u, 0u};
                    unique.push_back(i);
                    ms = {cpu_va, sz, static_cast<uint16_t>(i), 0u};
                    return static_cast<uint16_t>(i);
                }
            }
            return UINT16_MAX;
        };
        const auto remember = [&](size_t di, uint16_t slot, uint32_t bytes) {
            if (slot == UINT16_MAX) {
                overflow = true;
            } else if constexpr (Predict) {
                if (contributions.size() == kMaxContributions) overflow = true;
                else contributions.push_back({bytes, static_cast<uint16_t>(di), slot});
            }
        };
        const auto at = [&](size_t i) { return ids ? static_cast<size_t>(ids[i]) : i; };
        for (size_t i = first; i < end; ++i) {
            const size_t di = at(i);
            if (!Predict && i + 8u < end) {
                __builtin_prefetch(&draws[at(i + 8u)], 0, 1);
            }
            if (i + 4u < end) {
                const char* rp = reinterpret_cast<const char*>(&records[at(i + 4u)]);
                __builtin_prefetch(rp, 0, 1);
                __builtin_prefetch(rp + 64, 0, 1);
                __builtin_prefetch(rp + 128, 0, 1);
            }
            if (i + 2u < end && ready(at(i + 2u))) {
                const auto& nc = records[at(i + 2u)];
                uint32_t nvm = nc.vb_mask & static_cast<uint16_t>(~(nc.vb_split_mask | nc.vb_presnap_mask));
                if (nvm != 0u) {
                    const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(nvm));
                    __builtin_prefetch(&table[Hash(nc.vb[s0].cpu)], 1, 1);
                    nvm &= nvm - 1u;
                    if (nvm != 0u) {
                        const uint32_t s1 = static_cast<uint32_t>(__builtin_ctz(nvm));
                        __builtin_prefetch(&table[Hash(nc.vb[s1].cpu)], 1, 1);
                    }
                }
                if (nc.ib_bytes > 0u && nc.ib_presnap == 0u) {
                    __builtin_prefetch(&table[Hash(nc.ib_cpu_off)], 1, 1);
                }
            }
            if (!ready(di)) continue;
            auto& cdv = records[di];
            bool needs_ser = (cdv.vb_split_mask != 0u || cdv.vb_presnap_mask != 0u || cdv.ib_presnap != 0u);
            uint32_t vm = cdv.vb_mask & static_cast<uint16_t>(~(cdv.vb_split_mask | cdv.vb_presnap_mask));
            uint32_t psm = cdv.vb_presnap_mask;
            while (psm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(psm));
                psm &= psm - 1u;
                cdv.vb[s].slot = UINT16_MAX;
            }
            while (vm != 0) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                const uint32_t vbytes = cdv.vb[s].bytes;
                if (vbytes > 0) {
                    const uint64_t cva = cdv.vb[s].cpu;
                    uint16_t sl;
                    if (cva == last_vb_va[s]) {
                        sl = last_vb_sl[s];
                        if (vbytes > table[sl].sz) table[sl].sz = vbytes;
                    } else {
                        sl = reserve_vb_max(cva, vbytes);
                        if (sl != UINT16_MAX) {
                            last_vb_va[s] = cva;
                            last_vb_sl[s] = sl;
                        }
                    }
                    remember(di, sl, vbytes);
                    cdv.vb[s].slot = sl;
                    if (sl == UINT16_MAX) needs_ser = true;
                } else {
                    cdv.vb[s].slot = UINT16_MAX;
                    needs_ser = true;
                }
            }
            if (cdv.ib_bytes > 0 && cdv.ib_presnap == 0u) {
                uint16_t isl;
                if (cdv.ib_cpu_off == last_ib_va) {
                    isl = last_ib_sl;
                    if (cdv.ib_bytes > table[isl].sz) table[isl].sz = cdv.ib_bytes;
                } else {
                    isl = reserve_vb_max(cdv.ib_cpu_off, cdv.ib_bytes);
                    if (isl != UINT16_MAX) {
                        last_ib_va = cdv.ib_cpu_off;
                        last_ib_sl = isl;
                    }
                }
                remember(di, isl, cdv.ib_bytes);
                cdv.ib_dedup_slot = isl;
                if (isl == UINT16_MAX) needs_ser = true;
            } else {
                cdv.ib_dedup_slot = UINT16_MAX;
                if (cdv.ib_u8_widen != 0u || cdv.ib_presnap != 0u) needs_ser = true;
            }
            cdv.needs_serial = needs_ser ? 1u : 0u;
            if (needs_ser) serial.push_back(static_cast<uint32_t>(di));
        }
    }

    // Consume a prefix exactly once. Confirmation bits are written by the
    // sealed vertex workers only for predictions that passed every check.
    uint32_t Build(const std::vector<DrawPacket>& draws, uint32_t validated = 0) {
        const auto ready = [&](size_t di) { return draws[di].pipeline_id != 0; };
        const uint32_t planned = prefix;
        prefix = 0;
        uint32_t reused = 0;
        if (planned && planned <= validated && validated <= draws.size() && !overflow) {
            missing.clear();
            for (uint32_t di = 0; di < planned; ++di) {
                if (!confirmed[di]) missing.push_back(di);
            }
            reused = planned - static_cast<uint32_t>(missing.size());
            if (reused && !missing.empty()) {
                // A cold prediction contributed nothing. Only rebuild maxima
                // if an actual contributor was revoked at the seal.
                if (std::any_of(contributions.begin(), contributions.end(),
                                [&](auto c) { return !confirmed[c.draw]; })) {
                    for (uint32_t slot : unique) table[slot].sz = 0;
                    for (const auto& c : contributions) {
                        if (confirmed[c.draw]) table[c.slot].sz = std::max(table[c.slot].sz, c.bytes);
                    }
                }
                serial.erase(std::remove_if(serial.begin(), serial.end(),
                                             [&](auto di) { return !confirmed[di]; }), serial.end());
                Accumulate<false>(0, missing.size(), draws.data(), missing.data(), ready);
                std::sort(serial.begin(), serial.end());
            }
            if (reused) {
                Accumulate<false>(planned, draws.size(), draws.data(), nullptr, ready);
                // Slots left empty by a revoked draw were kept as tombstones
                // until every probe completed. They must never reach residency.
                if (!missing.empty()) {
                    unique.erase(std::remove_if(unique.begin(), unique.end(),
                                                [&](auto sl) { return !table[sl].sz; }), unique.end());
                }
            }
        }
        if (!reused || overflow) {
            // Preserve insertion order on a bounded-probe collision.
            ResetSlots();
            Accumulate<false>(0, draws.size(), draws.data(), nullptr, ready);
            reused = 0;
        }
        Merge();
        return reused;
    }

    void Merge() {
        // Merge only strictly overlapping spans. Adjacent mappings can have
        // different backing or lifetime, even when their addresses touch.
        spans.clear();
        roots.clear();
        if (unique.size() >= 2u) {
            uint64_t first_va = 0ull;
            uint64_t diff_bits = 0ull;
            const size_t n_uniq = unique.size();
            for (size_t ui = 0u; ui < n_uniq; ++ui) {
                if (ui + 8u < n_uniq) {
                    __builtin_prefetch(&table[unique[ui + 8u]], 0, 1);
                }
                const uint32_t sl = unique[ui];
                const auto& ds = table[sl];
                if (ds.sz > 0u) {
                    if (spans.empty()) first_va = ds.cpu_va;
                    else diff_bits |= (ds.cpu_va ^ first_va);
                    spans.push_back({ds.cpu_va, ds.sz, sl});
                }
            }
            const size_t n_spans = spans.size();
            if (n_spans >= 64u) {
                // Every unique slot has a strictly distinct cpu_va: branchless adaptive 10-bit LSD radix sort
                // (4 KiB L1-resident histogram, ~8x faster than std::sort on 7,600+ spans on Zen 2).
                spans_tmp.resize(n_spans);
                VbSpan* src = spans.data();
                VbSpan* dst = spans_tmp.data();
                uint32_t passes_done = 0u;
                const uint32_t start_shift = (diff_bits != 0ull)
                                                 ? static_cast<uint32_t>(__builtin_ctzll(diff_bits))
                                                 : 0u;
                for (uint32_t shift = start_shift; shift < 64u; shift += 10u) {
                    if (((diff_bits >> shift) & 1023ull) == 0ull) continue;
                    uint32_t counts[1024]{};
                    for (size_t k = 0; k < n_spans; ++k) {
                        ++counts[(src[k].cpu_va >> shift) & 1023u];
                    }
                    uint32_t sum = 0u;
                    for (uint32_t b = 0; b < 1024u; ++b) {
                        const uint32_t c = counts[b];
                        counts[b] = sum;
                        sum += c;
                    }
                    for (size_t k = 0; k < n_spans; ++k) {
                        const uint32_t b = static_cast<uint32_t>((src[k].cpu_va >> shift) & 1023u);
                        dst[counts[b]++] = src[k];
                    }
                    std::swap(src, dst);
                    ++passes_done;
                }
                if ((passes_done & 1u) != 0u) {
                    spans.swap(spans_tmp);
                }
            } else if (n_spans >= 2u) {
                std::sort(spans.begin(), spans.end(), [](const VbSpan& a, const VbSpan& b) {
                    return a.cpu_va < b.cpu_va;
                });
            }
            if (!spans.empty()) {
                uint64_t cur_lo = spans[0].cpu_va;
                uint64_t cur_hi = spans[0].cpu_va + spans[0].sz;
                uint32_t cur_root = spans[0].slot;
                bool cur_merged = false;
                for (size_t k = 1; k < n_spans; ++k) {
                    const auto& sp = spans[k];
                    const uint64_t sp_end = sp.cpu_va + sp.sz;
                    const uint64_t cand_hi = (sp_end > cur_hi) ? sp_end : cur_hi;
                    if (sp.cpu_va < cur_hi && (cand_hi - cur_lo) <= 33554432ull) {
                        cur_hi = cand_hi;
                        table[sp.slot].parent_slot = static_cast<uint16_t>(cur_root);
                        table[sp.slot].parent_off = static_cast<uint32_t>(sp.cpu_va - cur_lo);
                        cur_merged = true;
                        ++merged;
                    } else {
                        if (__builtin_expect(cur_merged, 0)) {
                            table[cur_root].sz = static_cast<uint32_t>(cur_hi - cur_lo);
                        }
                        roots.push_back(cur_root);
                        cur_lo = sp.cpu_va;
                        cur_hi = sp_end;
                        cur_root = sp.slot;
                        cur_merged = false;
                    }
                }
                if (__builtin_expect(cur_merged, 0)) {
                    table[cur_root].sz = static_cast<uint32_t>(cur_hi - cur_lo);
                }
                roots.push_back(cur_root);
            }
        } else {
            roots = unique;
        }
    }

    void FlattenMergedChildren() {
        if (merged == 0u) return;
        for (uint32_t sl : unique) {
            auto& ds = table[sl];
            if (ds.parent_slot != kNoParent) {
                const auto& root = table[ds.parent_slot];
                if (root.copied) {
                    ds.host_off = root.host_off + ds.parent_off;
                    ds.copied = 1u;
                    ds.static_hit = root.static_hit;
                }
            }
        }
    }
};

} // namespace mariachii::gpu
