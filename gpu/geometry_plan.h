// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/draw_packet.h"
#include <algorithm>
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

// CPU-only side of one sealed frame. The planner consumes compact geometry
// records and final pipeline IDs. It never dereferences guest memory, the
// pipeline cache, or any host ring while the resource lane is resolving.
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
    struct CachedDrawVb {
        uint16_t vb_mask;
        uint16_t vb_split_mask;
        uint16_t vb_presnap_mask; // bit s = stream s has pre-snapshotted bytes (never dedup by cpu_va)
        uint16_t ib_dedup_slot;
        uint32_t ib_bytes;
        uint8_t ib_in_span;
        uint8_t ib_u8_widen;
        uint8_t ib_presnap;       // 1 = IB has pre-snapshotted bytes (never dedup by ib_cpu_off)
        uint8_t needs_serial;
        uint8_t ib_has_minmax;
        uint64_t ib_cpu_off;
        uint64_t ib_cpu;
        uint64_t mv;
        int32_t vb_vertex_bias;
        int32_t cand_vb_bias;
        uint64_t vb_cpu[16];
        uint32_t vb_bytes[16];
        uint16_t vb_dedup_slot[16];
        uint16_t vb_sub_off[16];
    };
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

    GeometryPlan() {
        unique.reserve(kSlots);
        roots.reserve(kSlots);
        serial.reserve(kSlots);
        spans.reserve(kSlots);
        spans_tmp.reserve(kSlots);
        records.reserve(32768u);
    }

    void Build(const std::vector<DrawPacket>& draws) {
        unique.clear();
        serial.clear();
        merged = 0;
        if (++epoch == 0) {
            for (auto& slot : table) slot.epoch = 0;
            epoch = 1;
        }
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
        const size_t n_draws = draws.size();
        for (size_t di = 0; di < n_draws; ++di) {
            if (di + 8u < n_draws) {
                __builtin_prefetch(&draws[di + 8u], 0, 1);
            }
            if (di + 4u < n_draws) {
                const char* rp = reinterpret_cast<const char*>(&records[di + 4u]);
                __builtin_prefetch(rp, 0, 1);
                __builtin_prefetch(rp + 64, 0, 1);
                __builtin_prefetch(rp + 128, 0, 1);
            }
            if (di + 2u < n_draws && draws[di + 2u].pipeline_id != 0) {
                const auto& nc = records[di + 2u];
                uint32_t nvm = nc.vb_mask & static_cast<uint16_t>(~(nc.vb_split_mask | nc.vb_presnap_mask));
                if (nvm != 0u) {
                    const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(nvm));
                    __builtin_prefetch(&table[Hash(nc.vb_cpu[s0])], 1, 1);
                    nvm &= nvm - 1u;
                    if (nvm != 0u) {
                        const uint32_t s1 = static_cast<uint32_t>(__builtin_ctz(nvm));
                        __builtin_prefetch(&table[Hash(nc.vb_cpu[s1])], 1, 1);
                    }
                }
                if (nc.ib_bytes > 0u && nc.ib_presnap == 0u) {
                    __builtin_prefetch(&table[Hash(nc.ib_cpu_off)], 1, 1);
                }
            }
            if (draws[di].pipeline_id == 0) continue;
            auto& cdv = records[di];
            bool needs_ser = (cdv.vb_split_mask != 0u || cdv.vb_presnap_mask != 0u || cdv.ib_presnap != 0u);
            uint32_t vm = cdv.vb_mask & static_cast<uint16_t>(~(cdv.vb_split_mask | cdv.vb_presnap_mask));
            uint32_t psm = cdv.vb_presnap_mask;
            while (psm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(psm));
                psm &= psm - 1u;
                cdv.vb_dedup_slot[s] = UINT16_MAX;
            }
            while (vm != 0) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                const uint32_t vbytes = cdv.vb_bytes[s];
                if (vbytes > 0) {
                    const uint64_t cva = cdv.vb_cpu[s];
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
                    cdv.vb_dedup_slot[s] = sl;
                    if (sl == UINT16_MAX) needs_ser = true;
                } else {
                    cdv.vb_dedup_slot[s] = UINT16_MAX;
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
                cdv.ib_dedup_slot = isl;
                if (isl == UINT16_MAX) needs_ser = true;
            } else {
                cdv.ib_dedup_slot = UINT16_MAX;
                if (cdv.ib_u8_widen != 0u || cdv.ib_presnap != 0u) needs_ser = true;
            }
            cdv.needs_serial = needs_ser ? 1u : 0u;
            if (needs_ser) serial.push_back(static_cast<uint32_t>(di));
        }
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
