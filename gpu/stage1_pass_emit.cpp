// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/parallel_recorder.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <sys/mman.h>


namespace mariachii::gpu {

void Stage1FrontEnd::ScaledZetaDims(uint32_t& out_zw, uint32_t& out_zh) const {
    uint32_t zw = regs_[kM3dZetaWidth];
    uint32_t zh = regs_[kM3dZetaHeight];
    const bool z_lin = ((regs_[kM3dZetaTileMode] >> 12) & 1u) != 0u;
    if (!z_lin) {
        uint8_t sx = 0u, sy = 0u;
        MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], sx, sy);
        if ((sx | sy) != 0u) {
            if (zw > 0u) zw = (zw >> sx) > 0u ? (zw >> sx) : 1u;
            if (zh > 0u) zh = (zh >> sy) > 0u ? (zh >> sy) : 1u;
        }
    }
    out_zw = zw;
    out_zh = zh;
}

void Stage1FrontEnd::RecordMsaaSurface(uint64_t va, uint8_t log2_x, uint8_t log2_y) {
    if (va < 0x100000ull) return;
    if ((log2_x | log2_y) == 0u && recent_msaa_next_ == 0u) return;
    if (recent_msaa_surfaces_[last_msaa_idx_].va == va) {
        if ((log2_x | log2_y) == 0u) {
            recent_msaa_surfaces_[last_msaa_idx_] = {};
        } else {
            recent_msaa_surfaces_[last_msaa_idx_].log2_x = log2_x;
            recent_msaa_surfaces_[last_msaa_idx_].log2_y = log2_y;
        }
        return;
    }
    const uint32_t lim = (recent_msaa_next_ < kRecentMsaaSlots) ? recent_msaa_next_ : kRecentMsaaSlots;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (recent_msaa_surfaces_[i].va == va) {
            last_msaa_idx_ = i;
            if ((log2_x | log2_y) == 0u) {
                recent_msaa_surfaces_[i] = {};
            } else {
                recent_msaa_surfaces_[i].log2_x = log2_x;
                recent_msaa_surfaces_[i].log2_y = log2_y;
            }
            return;
        }
    }
    if ((log2_x | log2_y) == 0u) return;
    const uint32_t idx = recent_msaa_next_ & (kRecentMsaaSlots - 1u);
    recent_msaa_surfaces_[idx] = {va, log2_x, log2_y};
    last_msaa_idx_ = idx;
    ++recent_msaa_next_;
}

void Stage1FrontEnd::LookupMsaaSurface(uint64_t va, uint8_t& out_log2_x, uint8_t& out_log2_y) const {
    out_log2_x = 0u;
    out_log2_y = 0u;
    if (va < 0x100000ull || recent_msaa_next_ == 0u) return;
    if (recent_msaa_surfaces_[last_msaa_idx_].va == va) {
        out_log2_x = recent_msaa_surfaces_[last_msaa_idx_].log2_x;
        out_log2_y = recent_msaa_surfaces_[last_msaa_idx_].log2_y;
        return;
    }
    const uint32_t lim = (recent_msaa_next_ < kRecentMsaaSlots) ? recent_msaa_next_ : kRecentMsaaSlots;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (recent_msaa_surfaces_[i].va == va) {
            out_log2_x = recent_msaa_surfaces_[i].log2_x;
            out_log2_y = recent_msaa_surfaces_[i].log2_y;
            return;
        }
    }
}

void Stage1FrontEnd::RecordRecentRtVa(uint64_t va, uint64_t end_va) {
    if (va < 0x100000ull) return;
    const uint64_t eff_end = (end_va > va) ? end_va : va;
    if (recent_rt_next_ > 0u) {
        auto& hot = recent_rt_vas_[last_recent_rt_idx_];
        if (hot.va == va && hot.cpu_va != 0ull && eff_end <= hot.end_va) {
            return;
        }
    }
    auto compute_cpu_span = [&](uint64_t& out_cva, uint64_t& out_cpu_end) {
        uint64_t contig = 0ull;
        out_cva = TranslateGpuToCpuVa(va, &contig);
        if (out_cva == 0ull) {
            out_cpu_end = 0ull;
            return;
        }
        uint64_t span = (eff_end > va) ? (eff_end - va) : 0ull;
        // Never project a GPU VA range past the contiguous GMMU mapping span into unrelated CPU heap.
        if (contig > 0ull && span > contig) span = contig;
        out_cpu_end = (span > 0ull) ? (out_cva + span) : out_cva;
    };
    const uint32_t lim = (recent_rt_next_ < kRecentRtSlots) ? recent_rt_next_ : kRecentRtSlots;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (recent_rt_vas_[i].va == va) {
            last_recent_rt_idx_ = i;
            if (eff_end <= recent_rt_vas_[i].end_va && recent_rt_vas_[i].cpu_va != 0ull) return;
            uint64_t cva = 0ull, cpu_end = 0ull;
            compute_cpu_span(cva, cpu_end);
            if (eff_end > recent_rt_vas_[i].end_va) recent_rt_vas_[i].end_va = eff_end;
            if (cva != 0ull) {
                const uint64_t prev_cva = recent_rt_vas_[i].cpu_va;
                recent_rt_vas_[i].cpu_va = cva;
                recent_rt_vas_[i].cpu_end_va =
                    (prev_cva == cva && recent_rt_vas_[i].cpu_end_va > cpu_end)
                        ? recent_rt_vas_[i].cpu_end_va
                        : cpu_end;
            }
            return;
        }
    }
    uint64_t cva = 0ull, cpu_end = 0ull;
    compute_cpu_span(cva, cpu_end);
    const uint32_t idx = recent_rt_next_ & (kRecentRtSlots - 1u);
    recent_rt_vas_[idx] = {va, eff_end, cva, cpu_end};
    last_recent_rt_idx_ = idx;
    ++recent_rt_next_;
}

bool Stage1FrontEnd::IsRecentOrPassRt(uint64_t addr) const {
    if (addr < 0x100000ull) return false;
    for (const auto& ps : passes_) {
        if (ps.draw_count == 0u && ps.rt_clear_mask == 0u && !ps.clear_depth_on_load &&
            !ps.clear_stencil_on_load && ps.clear_rect_count == 0u) continue;
        const uint64_t ps_span = PassRtSpanBytes(ps);
        for (uint32_t ri = 0u; ri < ps.rt_count && ri < 8u; ++ri) {
            const uint64_t rva = (ri == 0u && ps.rt_vas[0] == 0ull) ? ps.rt_va : ps.rt_vas[ri];
            if (rva == addr) return true;
            if (ps_span > 0ull && addr >= rva && addr < rva + ps_span) {
                return true;
            }
        }
        if (ps.zeta_va == addr) return true;
    }
    for (uint32_t i = 0u; i < kRecentRtSlots; ++i) {
        const auto& e = recent_rt_vas_[i];
        if (e.va == 0ull) continue;
        if (addr == e.va || (e.end_va > e.va && addr >= e.va && addr < e.end_va)) return true;
    }
    // Dual-mapped GMMU pools (e.g. compressible RT VA and 1:1 CPU alias mapping to the same physical RAM):
    // resolve translated CPU VA so copies/blits addressing the CPU alias never read stale guest RAM.
    const uint64_t q_cva = TranslateGpuToCpuVa(addr);
    if (q_cva != 0ull) {
        for (uint32_t i = 0u; i < kRecentRtSlots; ++i) {
            const auto& e = recent_rt_vas_[i];
            if (e.cpu_va == 0ull) continue;
            if (q_cva == e.cpu_va || (e.cpu_end_va > e.cpu_va && q_cva >= e.cpu_va && q_cva < e.cpu_end_va)) {
                // Re-verify the RT VA is still mapped to the same physical CPU VA span so unmapped/freed
                // RTs never false-match recycled CPU heap or video decoder staging buffers.
                uint64_t cur_contig = 0ull;
                const uint64_t cur_cva = TranslateGpuToCpuVa(e.va, &cur_contig);
                if (cur_cva == e.cpu_va &&
                    (q_cva == cur_cva || cur_contig == 0ull || q_cva < cur_cva + cur_contig)) {
                    return true;
                }
            }
        }
        for (const auto& ps : passes_) {
            if (ps.draw_count == 0u && ps.rt_clear_mask == 0u && !ps.clear_depth_on_load &&
                !ps.clear_stencil_on_load && ps.clear_rect_count == 0u) continue;
            const uint64_t ps_span = PassRtSpanBytes(ps);
            for (uint32_t ri = 0u; ri < ps.rt_count && ri < 8u; ++ri) {
                const uint64_t rva = (ri == 0u && ps.rt_vas[0] == 0ull) ? ps.rt_va : ps.rt_vas[ri];
                if (rva < 0x100000ull) continue;
                uint64_t rcva_contig = 0ull;
                const uint64_t rcva = TranslateGpuToCpuVa(rva, &rcva_contig);
                if (rcva == 0ull) continue;
                if (rcva == q_cva) return true;
                if (ps_span > 0ull) {
                    const uint64_t cpu_span = (rcva_contig > 0ull && ps_span > rcva_contig) ? rcva_contig : ps_span;
                    if (q_cva >= rcva && q_cva < rcva + cpu_span) {
                        return true;
                    }
                }
            }
            if (ps.zeta_va >= 0x100000ull && TranslateGpuToCpuVa(ps.zeta_va) == q_cva) return true;
        }
    }
    return false;
}

void Stage1FrontEnd::IndexVbRangePages(uint64_t gva, uint64_t end_gva, uint32_t ri) {
    if (!vb_range_pages_ || vb_pages_overflow_ || end_gva <= gva) return;
    const uint64_t b0 = gva >> 16;
    const uint64_t b1 = (end_gva - 1ull) >> 16;
    if ((b1 - b0) >= 64ull) {
        vb_pages_overflow_ = true;
        return;
    }
    for (uint64_t block = b0; ; ++block) {
        auto& page = vb_range_pages_[CbufPageBucket(block)];
        const uint16_t btag = static_cast<uint16_t>((block >> 12) & 0x7FFFu);
        const uint32_t lo = (block == b0) ? static_cast<uint32_t>(gva & 0xFFFFu) : 0u;
        const uint32_t hi = (block == b1) ? static_cast<uint32_t>((end_gva - 1ull) & 0xFFFFu) : 65535u;
        const uint64_t km = CbufKbMask(lo, hi);
        if (page.epoch != vb_page_epoch_) {
            page.kb_mask = km;
            page.epoch = vb_page_epoch_;
            page.first_ri = ri;
            page.last_ri = ri;
            page.tag = btag;
        } else {
            page.kb_mask |= km;
            if (ri < page.first_ri) page.first_ri = ri;
            if (ri > page.last_ri) page.last_ri = ri;
            if (page.tag != btag) page.tag = 0xFFFFu;
        }
        if (block == b1) break;
    }
}

namespace {
struct VbSpan {
    uint64_t bytes;
    uint8_t exact = 1;
};

inline VbSpan DrawVbSpan(const DrawResources& res, const DrawPacket& pkt, uint32_t s) {
    const auto& st = res.State();
    const uint32_t stride = st.vb_stride[s];
    if (!stride) return {64};
    if (res.has_vb_limits && res.vb_limit_bytes[s]) return {res.vb_limit_bytes[s]};
    if (st.vb_instanced_mask & (1u << s)) {
        const uint32_t div = st.vb_divisor[s];
        uint64_t ic = uint64_t(pkt.first_instance) + pkt.instance_count;
        if (!div) ic = 1;
        else if (div > 1) ic = (ic + div - 1) / div;
        return {(ic ? ic : 1) * stride};
    }
    if (res.indexed) {
        const uint64_t est = uint64_t(pkt.vertex_count ? pkt.vertex_count : 4u) * stride;
        return {std::clamp<uint64_t>(est, 16384, 262144), 0};
    }
    return {pkt.vertex_count ? (uint64_t(pkt.first_vertex) + pkt.vertex_count) * stride : 0};
}

inline uint64_t DrawIbBytes(const DrawResources& res, const DrawPacket& pkt) {
    if (res.ib_limit_bytes) return res.ib_limit_bytes;
    const uint32_t isz = res.ib_format == 2u ? 4u : (res.ib_format == 0u ? 1u : 2u);
    return (uint64_t(res.ib_first) + pkt.vertex_count) * isz;
}
} // namespace

void Stage1FrontEnd::MarkFoldedUnregVbs() {
    // The JIT can extend the newest packet in place without calling Stage 1.
    // Refresh its span before both a DMA lookup and the next packet.
    const auto& pkt = draws_.back();
    if (pkt.instance_count == vb_unreg_instances_) return;
    vb_unreg_instances_ = pkt.instance_count;
    const auto& res = draw_resources_.back();
    for (uint32_t m = vb_unreg_fold_mask_; m; m &= m - 1) {
        const unsigned s = __builtin_ctz(m);
        MarkUnregVb(res.vb_gpu_va[s], DrawVbSpan(res, pkt, s).bytes);
    }
}

void Stage1FrontEnd::RegisterDrawVbRanges(uint32_t draw_idx, const DrawResources& res, const DrawPacket& pkt) {
    constexpr uint32_t vb_cap = 65536u;
    const size_t start_vb_sz = active_vb_ranges_.size();
    if (__builtin_expect(res.is_mesh_draw || start_vb_sz >= vb_cap, 0)) return;
    if (__builtin_expect(start_vb_sz + 17u > active_vb_ranges_.capacity(), 0)) {
        active_vb_ranges_.reserve(vb_cap);
    }
    const uint32_t b_epoch = vb_bloom_span_epoch_;
    auto mark_bloom = [&](uint64_t gva, uint64_t end_gva) {
        if (__builtin_expect(gva == last_vbr_gva_ && end_gva == last_vbr_end_, 0)) return;
        last_vbr_gva_ = gva;
        last_vbr_end_ = end_gva;
        if (__builtin_expect(gva < active_vb_min_gva_, 0)) active_vb_min_gva_ = gva;
        if (__builtin_expect(end_gva > active_vb_max_end_, 0)) active_vb_max_end_ = end_gva;
        const uint64_t pg0 = gva & ~0x3FFFull;
        const uint64_t pg1 = (end_gva - 1ull) & ~0x3FFFull;
        const uint32_t bi = static_cast<uint32_t>((pg0 >> 14) ^ (pg0 >> 23)) & (kVbBloomSpanSlots - 1u);
        auto& bslot = last_vb_bloom_span_[bi];
        if (__builtin_expect(bslot.epoch == b_epoch && bslot.pg0 == pg0 && bslot.pg1 == pg1, 1)) {
            return;
        }
        bslot = {pg0, pg1, b_epoch, 0u};
        if (__builtin_expect(pg0 == pg1, 1)) {
            const uint32_t h = static_cast<uint32_t>(((pg0 >> 14) ^ (pg0 >> 26)) & 65535u);
            active_vb_bloom_[h >> 6] |= (1ull << (h & 63u));
            return;
        }
        for (uint64_t pg = pg0; pg <= pg1; pg += 0x4000ull) {
            const uint32_t h = static_cast<uint32_t>(((pg >> 14) ^ (pg >> 26)) & 65535u);
            active_vb_bloom_[h >> 6] |= (1ull << (h & 63u));
        }
    };
    ActiveVbRange batch[kMaxVbStreams + 1u];
    uint32_t batch_n = 0u;
    const uint32_t max_add = static_cast<uint32_t>(vb_cap - start_vb_sz);
    const uint8_t ib_fmt2 = static_cast<uint8_t>(res.ib_format & 3u);
    uint32_t vm = res.vb_valid_mask;
    while (vm != 0u && batch_n < max_add) {
        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
        vm &= vm - 1u;
        const uint64_t gva = res.vb_gpu_va[s];
        if (__builtin_expect(gva < 0x100000ull, 0)) continue;
        const auto [bytes, exact] = DrawVbSpan(res, pkt, s);
        if (__builtin_expect(!bytes || bytes > kMaxSnapshotSpan || gva > UINT64_MAX - bytes, 0)) continue;
        const uint64_t end_gva = gva + bytes;
        batch[batch_n++] = {gva, end_gva, draw_idx, static_cast<uint8_t>(s), 0u, exact, ib_fmt2};
        mark_bloom(gva, end_gva);
    }
    if (res.indexed && res.ib_gpu_va >= 0x100000ull && batch_n < max_add) {
        const uint64_t ib_bytes = DrawIbBytes(res, pkt);
        if (__builtin_expect(ib_bytes && ib_bytes <= kMaxSnapshotSpan && res.ib_gpu_va <= UINT64_MAX - ib_bytes, 1)) {
            const uint64_t end_gva = res.ib_gpu_va + ib_bytes;
            batch[batch_n++] = {res.ib_gpu_va, end_gva, draw_idx, 0xFFu, 0u, 1u, ib_fmt2};
            mark_bloom(res.ib_gpu_va, end_gva);
        }
    }
    if (__builtin_expect(batch_n != 0u, 1)) {
        active_vb_ranges_.insert(active_vb_ranges_.end(), batch, batch + batch_n);
    }
}

[[gnu::noinline]] void Stage1FrontEnd::EnsureVbRangesRegisteredSlow(size_t n) {
    const uint64_t tp0 = prof_frame_ ? platform::NowNs() : 0ull;
    constexpr uint32_t kVbCap = 65536u;
    for (size_t di = vb_ranges_registered_up_to_; di < n; ++di) {
        if (active_vb_ranges_.size() >= kVbCap) break;
        const auto& res = draw_resources_[di];
        const auto& pkt = draws_[di];
        if (di + 1u == n && jit_ctx_.subseq_fold_ptr != nullptr) {
            const uint32_t vb_r0 = static_cast<uint32_t>(active_vb_ranges_.size());
            RegisterDrawVbRanges(static_cast<uint32_t>(di), res, pkt);
            const uint32_t vb_r1 = static_cast<uint32_t>(active_vb_ranges_.size());
            if ((res.State().vb_instanced_mask & res.vb_valid_mask) != 0u && vb_r1 > vb_r0) {
                last_fold_vb_begin_ = vb_r0;
                last_fold_vb_count_ = vb_r1 - vb_r0;
            } else {
                last_fold_vb_count_ = 0u;
            }
        } else {
            RegisterDrawVbRanges(static_cast<uint32_t>(di), res, pkt);
        }
    }
    vb_ranges_registered_up_to_ = static_cast<uint32_t>(n);
    ResetUnregVb();
    if (tp0 != 0ull) prof_ed_vbrange_ns_ += platform::NowNs() - tp0;
}

[[gnu::noinline]] void Stage1FrontEnd::ExpandFoldedInstancedVbRanges() {
    const uint32_t begin = last_fold_vb_begin_;
    const uint32_t count = last_fold_vb_count_;
    last_fold_vb_count_ = 0u;
    if (count == 0u || begin + count > active_vb_ranges_.size()) return;
    for (uint32_t ri = begin; ri < begin + count; ++ri) {
        auto& r = active_vb_ranges_[ri];
        if (r.stream >= kMaxVbStreams || r.draw_idx >= draws_.size() || r.draw_idx >= draw_resources_.size()) continue;
        const auto& pkt = draws_[r.draw_idx];
        if (pkt.instance_count <= 1u) continue;
        const auto& res = draw_resources_[r.draw_idx];
        if (res.has_vb_limits && res.vb_limit_bytes[r.stream] > 0u) continue;
        const auto& st = res.State();
        if ((st.vb_instanced_mask & (1u << r.stream)) == 0u) continue;
        const uint32_t stride = st.vb_stride[r.stream];
        if (stride == 0u) continue;
        const uint32_t div = st.vb_divisor[r.stream];
        uint64_t ic = static_cast<uint64_t>(pkt.first_instance) + pkt.instance_count;
        if (div == 0u) ic = 1ull;
        else if (div > 1u) ic = (ic + div - 1ull) / div;
        const uint64_t bytes = (ic > 0ull ? ic : 1ull) * stride;
        if (bytes == 0ull || bytes > 16ull * 1024u * 1024u || r.gva > UINT64_MAX - bytes) continue;
        const uint64_t new_end = r.gva + bytes;
        if (new_end <= r.end_gva) continue;
        r.end_gva = new_end;
        if (ri < vb_range_pages_indexed_) {
            IndexVbRangePages(r.gva, new_end, ri);
        }
        if (new_end > active_vb_max_end_) active_vb_max_end_ = new_end;
        const uint64_t pg0 = r.gva & ~0x3FFFull;
        for (uint64_t pg = pg0; pg < new_end; pg += 0x4000ull) {
            const uint32_t h = static_cast<uint32_t>(((pg >> 14) ^ (pg >> 26)) & 65535u);
            active_vb_bloom_[h >> 6] |= (1ull << (h & 63u));
        }
    }
}

namespace {
inline bool ScanMaxIndexAvx2(const uint8_t* ptr, uint32_t count, uint32_t isz, uint32_t* out_max) {
    uint32_t max_idx = 0u;
    bool any_idx = false;
    uint32_t i = 0u;
    if (isz == 1u) {
        for (; i < count; ++i) {
            const uint32_t v = ptr[i];
            if (v == 0xFFu) continue;
            if (!any_idx || v > max_idx) { max_idx = v; any_idx = true; }
        }
    } else if (isz == 2u) {
#ifdef __AVX2__
        if (count >= 16u) {
            const __m256i all_ff = _mm256_set1_epi16(-1);
            __m256i vhi = _mm256_setzero_si256();
            __m256i vany = _mm256_setzero_si256();
            for (; i + 16u <= count; i += 16u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + static_cast<size_t>(i) * 2u));
                const __m256i rst = _mm256_cmpeq_epi16(v, all_ff);
                vany = _mm256_or_si256(vany, _mm256_andnot_si256(rst, all_ff));
                vhi = _mm256_max_epu16(vhi, _mm256_andnot_si256(rst, v));
            }
            if (!_mm256_testz_si256(vany, vany)) {
                any_idx = true;
                alignas(32) uint16_t lanes[16];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vhi);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    if (lanes[k] > max_idx) max_idx = lanes[k];
                }
            }
        }
#endif
        for (; i < count; ++i) {
            uint16_t v = 0u;
            std::memcpy(&v, ptr + static_cast<size_t>(i) * 2u, 2u);
            if (v == 0xFFFFu) continue;
            if (!any_idx || v > max_idx) { max_idx = v; any_idx = true; }
        }
    } else {
#ifdef __AVX2__
        if (count >= 8u) {
            const __m256i all_ff = _mm256_set1_epi32(-1);
            __m256i vhi = _mm256_setzero_si256();
            __m256i vany = _mm256_setzero_si256();
            for (; i + 8u <= count; i += 8u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + static_cast<size_t>(i) * 4u));
                const __m256i rst = _mm256_cmpeq_epi32(v, all_ff);
                vany = _mm256_or_si256(vany, _mm256_andnot_si256(rst, all_ff));
                vhi = _mm256_max_epu32(vhi, _mm256_andnot_si256(rst, v));
            }
            if (!_mm256_testz_si256(vany, vany)) {
                any_idx = true;
                alignas(32) uint32_t lanes[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vhi);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (lanes[k] > max_idx) max_idx = lanes[k];
                }
            }
        }
#endif
        for (; i < count; ++i) {
            uint32_t v = 0u;
            std::memcpy(&v, ptr + static_cast<size_t>(i) * 4u, 4u);
            if (v == 0xFFFFFFFFu) continue;
            if (!any_idx || v > max_idx) { max_idx = v; any_idx = true; }
        }
    }
    *out_max = max_idx;
    return any_idx;
}
} // namespace

[[gnu::noinline]] void Stage1FrontEnd::PreSnapshotOverlappingVbRangesSlow(uint64_t dst_gva, uint64_t len) {
    if (gpu_va_fn_ == nullptr || len == 0ull) return;
    const uint64_t dst_end = (dst_gva <= UINT64_MAX - len) ? (dst_gva + len) : UINT64_MAX;
    bool bloom_hit = false;
    uint32_t steps = 0u;
    for (uint64_t pg = dst_gva & ~0x3FFFull; pg < dst_end && steps < 256u; pg += 0x4000ull, ++steps) {
        const uint32_t h = static_cast<uint32_t>(((pg >> 14) ^ (pg >> 26)) & 65535u);
        if (((active_vb_bloom_[h >> 6] >> (h & 63u)) & 1ull) != 0ull) {
            bloom_hit = true;
            break;
        }
    }
    if (!bloom_hit && steps < 256u) return;

    const size_t n_vr = active_vb_ranges_.size();
    size_t scan_lo = 0u;
    size_t scan_hi = n_vr;
    const uint64_t b0 = dst_gva >> 16;
    const uint64_t b1 = (dst_end - 1ull) >> 16;
    if (vb_range_pages_ && !vb_pages_overflow_ && (b1 - b0) < 64ull) {
        while (vb_range_pages_indexed_ < n_vr && !vb_pages_overflow_) {
            const uint32_t ri = vb_range_pages_indexed_++;
            const auto& r = active_vb_ranges_[ri];
            IndexVbRangePages(r.gva, r.end_gva, ri);
        }
        if (vb_pages_overflow_) {
            vb_range_pages_indexed_ = static_cast<uint32_t>(n_vr);
        }
    }
    if (vb_range_pages_ && !vb_pages_overflow_ && (b1 - b0) < 64ull) {
        uint32_t min_ri = UINT32_MAX;
        uint32_t max_ri = 0u;
        for (uint64_t block = b0; ; ++block) {
            const auto& page = vb_range_pages_[CbufPageBucket(block)];
            if (page.epoch == vb_page_epoch_) {
                const uint16_t btag = static_cast<uint16_t>((block >> 12) & 0x7FFFu);
                if (page.tag == btag || page.tag == 0xFFFFu) {
                    const uint32_t lo = (block == b0) ? static_cast<uint32_t>(dst_gva & 0xFFFFu) : 0u;
                    const uint32_t hi = (block == b1) ? static_cast<uint32_t>((dst_end - 1ull) & 0xFFFFu) : 65535u;
                    if ((page.kb_mask & CbufKbMask(lo, hi)) != 0ull) {
                        if (page.first_ri < min_ri) min_ri = page.first_ri;
                        if (page.last_ri > max_ri) max_ri = page.last_ri;
                    }
                }
            }
            if (block == b1) break;
        }
        if (min_ri == UINT32_MAX) return;
        scan_lo = min_ri;
        const size_t hi_excl = static_cast<size_t>(max_ri) + 1u;
        if (hi_excl < scan_hi) scan_hi = hi_excl;
    }

    auto read_guest = [&](uint64_t gva, uint8_t* dst, size_t bytes) -> size_t {
        size_t done = 0u;
        if (gpu_va_span_fn_ != nullptr) {
            while (done < bytes) {
                uint64_t contig = 0ull;
                const uint8_t* p = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                if (!p || contig == 0ull) break;
                const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                std::memcpy(dst + done, p, chunk);
                done += chunk;
            }
            return done;
        }
        while (done < bytes) {
            const uint64_t cur = gva + done;
            const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
            const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
            const uint8_t* p = gpu_va_fn_(cur, gpu_va_user_);
            if (!p) break;
            std::memcpy(dst + done, p, chunk);
            done += chunk;
        }
        return done;
    };

    bool snapped_any = false;
    auto& arena_buf = draw_arenas_.vb_presnap_data;
    auto& tmp_ib = vb_presnap_tmp_ib_;
    while (unsnapped_vb_cursor_ < n_vr && active_vb_ranges_[unsnapped_vb_cursor_].snapped != 0u) {
        ++unsnapped_vb_cursor_;
    }
    const size_t ri_begin = (unsnapped_vb_cursor_ > scan_lo) ? unsnapped_vb_cursor_ : scan_lo;
    for (size_t ri = ri_begin; ri < scan_hi; ++ri) {
        auto& r = active_vb_ranges_[ri];
        if (r.snapped != 0u || r.end_gva <= dst_gva || r.gva >= dst_end) continue;
        if (r.draw_idx >= draw_resources_.size()) {
            r.snapped = 1u;
            continue;
        }
        uint64_t want64 = (r.end_gva > r.gva) ? (r.end_gva - r.gva) : 0ull;
        if (r.exact == 0u && r.stream < kMaxVbStreams && r.draw_idx < draws_.size()) {
            const auto& dr_chk = draw_resources_[r.draw_idx];
            const auto& pkt = draws_[r.draw_idx];
            const uint32_t stride = dr_chk.State().vb_stride[r.stream];
            bool exact_resolved = false;
            if (dr_chk.indexed && dr_chk.indirect_gpu_va == 0ull && stride > 0u &&
                pkt.vertex_count > 0u && pkt.vertex_count <= 262144u) {
                const uint32_t isz = (r.ib_fmt == 2u) ? 4u : ((r.ib_fmt == 0u) ? 1u : 2u);
                const size_t ib_bytes = static_cast<size_t>(pkt.vertex_count) * isz;
                const size_t ib_skip = static_cast<size_t>(dr_chk.ib_first) * isz;
                const uint8_t* ib_ptr = nullptr;
                if (dr_chk.vb_snap != nullptr && dr_chk.vb_snap->ib_snap != 0u &&
                    dr_chk.vb_snap->ib_len >= ib_skip + ib_bytes &&
                    dr_chk.vb_snap->ib_off + ib_skip + ib_bytes <= arena_buf.size()) {
                    ib_ptr = arena_buf.data() + dr_chk.vb_snap->ib_off + ib_skip;
                } else if (dr_chk.ib_gpu_va >= 0x100000ull) {
                    tmp_ib.resize(ib_bytes);
                    if (read_guest(dr_chk.ib_gpu_va + ib_skip, tmp_ib.data(), ib_bytes) == ib_bytes) {
                        ib_ptr = tmp_ib.data();
                    }
                }
                if (ib_ptr != nullptr) {
                    uint32_t max_idx = 0u;
                    const bool any_idx = ScanMaxIndexAvx2(ib_ptr, pkt.vertex_count, isz, &max_idx);
                    if (any_idx) {
                        const int64_t eff_max = static_cast<int64_t>(max_idx) + static_cast<int64_t>(dr_chk.base_vertex);
                        if (eff_max >= 0 && static_cast<uint64_t>(eff_max) < (UINT64_MAX / stride) - 1ull) {
                            want64 = (static_cast<uint64_t>(eff_max) + 1ull) * stride;
                            exact_resolved = true;
                        }
                    }
                }
            }
            if (!exact_resolved) {
                // Never snapshot a guessed/truncated VB prefix for an unbounded indexed draw.
                r.snapped = 1u;
                continue;
            }
        }
        if (want64 == 0ull || want64 > 4ull * 1024u * 1024u) {
            r.snapped = 1u;
            continue;
        }
        const size_t want = static_cast<size_t>(want64);
        if (arena_buf.size() + want > DrawFrameArenas::kMaxVbPresnapBytes) {
            r.snapped = 1u;
            continue;
        }
        const size_t off = arena_buf.size();
        arena_buf.resize_no_init(off + want);
        const size_t got = read_guest(r.gva, arena_buf.data() + off, want);
        if (got == 0u) {
            arena_buf.truncate(off);
            r.snapped = 1u;
            continue;
        }
        if (got < want) arena_buf.truncate(off + got);
        auto& dr = draw_resources_[r.draw_idx];
        if (dr.vb_snap == nullptr) dr.vb_snap = draw_arenas_.AllocVbSnap();
        dr.vb_snap->vb_epoch = vb_write_epoch_;
        if (r.stream == 0xFFu) {
            dr.vb_snap->ib_snap = 1u;
            dr.vb_snap->ib_off = static_cast<uint32_t>(off);
            dr.vb_snap->ib_len = static_cast<uint32_t>(got);
        } else if (r.stream < kMaxVbStreams) {
            dr.vb_snap->vb_mask |= static_cast<uint16_t>(1u << r.stream);
            dr.vb_snap->vb_off[r.stream] = static_cast<uint32_t>(off);
            dr.vb_snap->vb_len[r.stream] = static_cast<uint32_t>(got);
        }
        r.snapped = 1u;
        snapped_any = true;
    }
    if (snapped_any) {
        if (++vb_write_epoch_ == 0u) vb_write_epoch_ = 1u;
    }
}

void Stage1FrontEnd::SnapshotUnsnapshottedVbRanges() {
    EnsureVbRangesRegistered();
    if (last_fold_vb_count_ != 0u) ExpandFoldedInstancedVbRanges();
    if (tic_pool_snap_needed_ || tsc_pool_snap_needed_) {
        SnapshotActiveTicTscPools(tic_pool_snap_needed_, tsc_pool_snap_needed_);
    }
    const size_t n_ranges = active_vb_ranges_.size();
    if (unsnapped_vb_cursor_ >= n_ranges || gpu_va_fn_ == nullptr) return;
    const uint64_t t_vbs0 = prof_frame_ ? platform::NowNs() : 0ull;
    const bool has_dp = HasDirtyPageTracking();
    auto read_guest = [&](uint64_t gva, uint8_t* dst, size_t bytes) -> size_t {
        size_t done = 0u;
        if (gpu_va_span_fn_ != nullptr) {
            while (done < bytes) {
                uint64_t contig = 0ull;
                const uint8_t* p = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                if (!p || contig == 0ull) break;
                const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                std::memcpy(dst + done, p, chunk);
                done += chunk;
            }
            return done;
        }
        while (done < bytes) {
            const uint64_t cur = gva + done;
            const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
            const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
            const uint8_t* p = gpu_va_fn_(cur, gpu_va_user_);
            if (!p) break;
            std::memcpy(dst + done, p, chunk);
            done += chunk;
        }
        return done;
    };

    bool snapped_any = false;
    auto& arena_buf = draw_arenas_.vb_presnap_data;
    auto& tmp_ib = vb_presnap_tmp_ib_;
    if (++vb_batch_epoch_ == 0u) {
        std::memset(vb_dedup_tab_, 0, sizeof(vb_dedup_tab_));
        std::memset(vb_dedup_rr_, 0, sizeof(vb_dedup_rr_));
        std::memset(vb_clean_cache_.get(), 0, 2048u * sizeof(VbCleanSlot));
        vb_batch_epoch_ = 1u;
    }
    vb_copy_chunks_.clear();
    size_t queued_copy_bytes = 0u;
    const size_t batch_arena_start = arena_buf.size();
    const uint32_t batch_ep = vb_batch_epoch_;
    const uint32_t ib_ep = vb_ib_frame_epoch_;
    struct CleanSpanMru { uint64_t lo = 0; uint64_t hi = 0; };
    CleanSpanMru clean_mru[4]{};
    uint32_t clean_mru_next = 0u;
    const size_t start_idx = unsnapped_vb_cursor_;
    unsnapped_vb_cursor_ = static_cast<uint32_t>(n_ranges);
    for (size_t ri = start_idx; ri < n_ranges; ++ri) {
        auto& r = active_vb_ranges_[ri];
        if (r.snapped != 0u) continue;
        if (r.draw_idx >= draw_resources_.size()) {
            r.snapped = 1u;
            continue;
        }
        uint64_t want64 = (r.end_gva > r.gva) ? (r.end_gva - r.gva) : 0ull;
        if (want64 == 0ull) {
            r.snapped = 1u;
            continue;
        }
        const uint64_t orig_want64 = want64;
        auto& dr = draw_resources_[r.draw_idx];
        bool pre_resolved_exact = false;
        auto check_clean_dp = [&](uint64_t span_bytes) -> bool {
            const uint64_t span_end = r.gva + span_bytes;
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                if (r.gva >= clean_mru[mi].lo && span_end <= clean_mru[mi].hi) return true;
            }
            auto& ce = vb_clean_cache_[((r.gva >> 14) ^ (r.gva >> 24)) & 2047u];
            if (ce.frame_ep == ib_ep && r.gva >= ce.gva && span_end <= ce.end_gva) {
                if (ce.batch_ep == batch_ep) {
                    clean_mru[clean_mru_next++ & 3u] = {ce.gva, ce.end_gva};
                    return true;
                }
                if (ce.ptr != nullptr && !IsHostRangeDirtyDp0(ce.ptr + (r.gva - ce.gva), static_cast<size_t>(span_bytes))) {
                    clean_mru[clean_mru_next++ & 3u] = {r.gva, span_end};
                    return true;
                }
            }
            if (!IsGvaRangeDirty(r.gva, span_bytes, /*include_prev=*/true)) {
                const uint64_t rlo = r.gva & ~0x3FFFull;
                const uint64_t rhi = (span_end + 0x3FFFull) & ~0x3FFFull;
                const uint8_t* span_ptr = nullptr;
                if (gpu_va_span_fn_ != nullptr) {
                    uint64_t sc_c = 0ull;
                    const uint8_t* p = gpu_va_span_fn_(rlo, &sc_c, gpu_va_span_user_);
                    if (p != nullptr && sc_c >= (rhi - rlo)) span_ptr = p;
                }
                if (ce.frame_ep == ib_ep && ce.batch_ep == batch_ep && rlo <= ce.end_gva && ce.gva <= rhi) {
                    if (rlo < ce.gva) { ce.gva = rlo; ce.ptr = nullptr; }
                    if (rhi > ce.end_gva) { ce.end_gva = rhi; ce.ptr = nullptr; }
                    if (ce.ptr == nullptr && gpu_va_span_fn_ != nullptr) {
                        uint64_t sc_c = 0ull;
                        const uint8_t* p = gpu_va_span_fn_(ce.gva, &sc_c, gpu_va_span_user_);
                        if (p != nullptr && sc_c >= (ce.end_gva - ce.gva)) ce.ptr = p;
                    }
                } else {
                    ce = {rlo, rhi, span_ptr, ib_ep, batch_ep};
                }
                clean_mru[clean_mru_next++ & 3u] = {ce.gva, ce.end_gva};
                return true;
            }
            return false;
        };
        if (has_dp) {
            if (r.exact == 0u && r.stream < kMaxVbStreams && r.draw_idx < draws_.size()) {
                const auto& pkt = draws_[r.draw_idx];
                const uint32_t stride = dr.State().vb_stride[r.stream];
                if (dr.indexed && dr.indirect_gpu_va == 0ull && stride > 0u &&
                    pkt.vertex_count > 0u && pkt.vertex_count <= 262144u) {
                    const uint32_t isz = (r.ib_fmt == 2u) ? 4u : ((r.ib_fmt == 0u) ? 1u : 2u);
                    const size_t ib_bytes = static_cast<size_t>(pkt.vertex_count) * isz;
                    const size_t ib_skip = static_cast<size_t>(dr.ib_first) * isz;
                    const uint64_t ib_key_va = dr.ib_gpu_va + ib_skip;
                    const bool has_snapped_ib = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u &&
                                                 dr.vb_snap->ib_off < batch_arena_start &&
                                                 dr.vb_snap->ib_len >= ib_skip + ib_bytes &&
                                                 dr.vb_snap->ib_off + ib_skip + ib_bytes <= batch_arena_start);
                    if (!has_snapped_ib && ib_key_va >= 0x100000ull) {
                        const auto& ic = vb_ib_max_cache_[((ib_key_va >> 4) ^ (ib_key_va >> 16) ^ pkt.vertex_count) & 4095u];
                        if (ic.ib_gva == ib_key_va && ic.count == pkt.vertex_count && ic.isz == isz &&
                            (ic.epoch == ib_ep || ic.epoch == (batch_ep | 0x80000000u))) {
                            if (ic.any == 0u) {
                                r.snapped = 1u;
                                continue;
                            }
                            const int64_t eff_max = static_cast<int64_t>(ic.max_idx) + static_cast<int64_t>(dr.base_vertex);
                            if (eff_max < 0 || static_cast<uint64_t>(eff_max) >= (UINT64_MAX / stride) - 1ull) {
                                r.snapped = 1u;
                                continue;
                            }
                            want64 = (static_cast<uint64_t>(eff_max) + 1ull) * stride;
                            pre_resolved_exact = true;
                        }
                    }
                }
            }
            if (check_clean_dp(want64)) {
                r.snapped = 1u;
                continue;
            }
        }
        // For unsnapshotted direct indexed VBs without an explicit limit, compute the exact upper bound
        // from the index buffer (allowing growth above the 256 KiB overlap estimate so high-base_vertex
        // draws are never silently truncated into adjacent buffers). Skip if exact bounds are unknown.
        if (r.exact == 0u && !pre_resolved_exact && r.stream < kMaxVbStreams && r.draw_idx < draws_.size()) {
            const auto& pkt = draws_[r.draw_idx];
            const uint32_t stride = dr.State().vb_stride[r.stream];
            bool exact_resolved = false;
            if (dr.indexed && dr.indirect_gpu_va == 0ull && stride > 0u &&
                pkt.vertex_count > 0u && pkt.vertex_count <= 262144u) {
                const uint32_t isz = (r.ib_fmt == 2u) ? 4u : ((r.ib_fmt == 0u) ? 1u : 2u);
                const size_t ib_bytes = static_cast<size_t>(pkt.vertex_count) * isz;
                const size_t ib_skip = static_cast<size_t>(dr.ib_first) * isz;
                const uint64_t ib_key_va = dr.ib_gpu_va + ib_skip;
                const bool has_snapped_ib = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u &&
                                             dr.vb_snap->ib_off < batch_arena_start &&
                                             dr.vb_snap->ib_len >= ib_skip + ib_bytes &&
                                             dr.vb_snap->ib_off + ib_skip + ib_bytes <= batch_arena_start);
                uint32_t max_idx = 0u;
                bool any_idx = false;
                bool ib_hit = false;
                auto& ic = vb_ib_max_cache_[((ib_key_va >> 4) ^ (ib_key_va >> 16) ^ pkt.vertex_count) & 4095u];
                if (!has_snapped_ib && ib_key_va >= 0x100000ull &&
                    ic.ib_gva == ib_key_va && ic.count == pkt.vertex_count && ic.isz == isz &&
                    (ic.epoch == ib_ep || ic.epoch == (batch_ep | 0x80000000u))) {
                    max_idx = ic.max_idx;
                    any_idx = (ic.any != 0u);
                    ib_hit = true;
                }
                if (!ib_hit) {
                    const uint8_t* ib_ptr = nullptr;
                    if (has_snapped_ib) {
                        ib_ptr = arena_buf.data() + dr.vb_snap->ib_off + ib_skip;
                    } else if (dr.ib_gpu_va >= 0x100000ull) {
                        if (gpu_va_span_fn_ != nullptr) {
                            uint64_t contig = 0ull;
                            const uint8_t* direct = gpu_va_span_fn_(ib_key_va, &contig, gpu_va_span_user_);
                            if (direct != nullptr && contig >= ib_bytes) ib_ptr = direct;
                        }
                        if (ib_ptr == nullptr) {
                            tmp_ib.resize(ib_bytes);
                            const size_t got_ib = read_guest(ib_key_va, tmp_ib.data(), ib_bytes);
                            if (got_ib == ib_bytes) ib_ptr = tmp_ib.data();
                        }
                    }
                    if (ib_ptr != nullptr) {
                        any_idx = ScanMaxIndexAvx2(ib_ptr, pkt.vertex_count, isz, &max_idx);
                        if (!has_snapped_ib && ib_key_va >= 0x100000ull) {
                            // Clean read-only IBs persist across all syncpoint batches this frame;
                            // dirty IBs stay scoped to the current syncpoint batch only.
                            const bool ib_clean = has_dp && !IsGvaRangeDirty(ib_key_va, ib_bytes, /*include_prev=*/true);
                            const uint32_t save_ep = ib_clean ? ib_ep : (batch_ep | 0x80000000u);
                            ic = {ib_key_va, pkt.vertex_count, max_idx, save_ep,
                                  static_cast<uint8_t>(isz), static_cast<uint8_t>(any_idx ? 1u : 0u)};
                        }
                    }
                }
                if (any_idx) {
                    const int64_t eff_max = static_cast<int64_t>(max_idx) + static_cast<int64_t>(dr.base_vertex);
                    if (eff_max >= 0 && static_cast<uint64_t>(eff_max) < (UINT64_MAX / stride) - 1ull) {
                        want64 = (static_cast<uint64_t>(eff_max) + 1ull) * stride;
                        exact_resolved = true;
                    }
                }
            }
            if (!exact_resolved) {
                r.snapped = 1u;
                continue;
            }
            // Re-check dirty status on the tightened exact byte span: skips snapshotting static VBs
            // whose inflated 64-256 KiB overlap estimate merely touched a neighboring dirty page.
            if (has_dp && want64 < orig_want64 && !IsGvaRangeDirty(r.gva, want64, /*include_prev=*/true)) {
                auto& ce = vb_clean_cache_[((r.gva >> 14) ^ (r.gva >> 24)) & 2047u];
                const uint64_t exact_end = r.gva + want64;
                const uint8_t* exact_ptr = nullptr;
                if (gpu_va_span_fn_ != nullptr) {
                    uint64_t sc_c = 0ull;
                    const uint8_t* p = gpu_va_span_fn_(r.gva, &sc_c, gpu_va_span_user_);
                    if (p != nullptr && sc_c >= want64) exact_ptr = p;
                }
                if (ce.frame_ep == ib_ep && ce.batch_ep == batch_ep && r.gva <= ce.end_gva && ce.gva <= exact_end) {
                    if (r.gva < ce.gva) { ce.gva = r.gva; ce.ptr = nullptr; }
                    if (exact_end > ce.end_gva) { ce.end_gva = exact_end; ce.ptr = nullptr; }
                    if (ce.ptr == nullptr && gpu_va_span_fn_ != nullptr) {
                        uint64_t sc_c = 0ull;
                        const uint8_t* p = gpu_va_span_fn_(ce.gva, &sc_c, gpu_va_span_user_);
                        if (p != nullptr && sc_c >= (ce.end_gva - ce.gva)) ce.ptr = p;
                    }
                } else {
                    ce = {r.gva, exact_end, exact_ptr, ib_ep, batch_ep};
                }
                r.snapped = 1u;
                continue;
            }
        }
        if (want64 > 4ull * 1024u * 1024u) {
            r.snapped = 1u;
            continue;
        }
        const size_t want = static_cast<size_t>(want64);
        size_t off = 0u;
        size_t got = 0u;
        bool reused = false;
        const size_t dset = static_cast<size_t>(((r.gva >> 4) ^ (r.gva >> 16)) & 511u);
        for (size_t way = 0u; way < 2u; ++way) {
            const auto& de = vb_dedup_tab_[dset][way];
            if (de.epoch == batch_ep && de.gva == r.gva && de.want >= want && de.got >= want) {
                off = de.off;
                got = want;
                reused = true;
                break;
            }
        }
        if (!reused) {
            if (arena_buf.size() + want > DrawFrameArenas::kMaxVbPresnapBytes) {
                r.snapped = 1u;
                continue;
            }
            off = arena_buf.size();
            const size_t chunk_mark = vb_copy_chunks_.size();
            if (try_pfor_fn_ != nullptr && gpu_va_span_fn_ != nullptr) {
                // Defer actual memcpy so >= 128 KiB batches fan out across idle CCX-1 workers.
                size_t done = 0u;
                constexpr size_t kParChunk = 65536u;
                while (done < want) {
                    uint64_t contig = 0ull;
                    const uint8_t* sp = gpu_va_span_fn_(r.gva + done, &contig, gpu_va_span_user_);
                    if (!sp || contig == 0ull) break;
                    size_t take = (want - done < contig) ? (want - done) : static_cast<size_t>(contig);
                    while (take > 0u) {
                        const size_t step = (take > kParChunk) ? kParChunk : take;
                        vb_copy_chunks_.push_back({sp, static_cast<uint32_t>(off + done), static_cast<uint32_t>(step)});
                        sp += step;
                        done += step;
                        take -= step;
                    }
                }
                got = done;
                if (got == 0u) {
                    vb_copy_chunks_.resize(chunk_mark);
                    r.snapped = 1u;
                    continue;
                }
                arena_buf.resize_no_init(off + got);
                queued_copy_bytes += got;
            } else {
                arena_buf.resize_no_init(off + want);
                got = read_guest(r.gva, arena_buf.data() + off, want);
                if (got == 0u) {
                    arena_buf.truncate(off);
                    r.snapped = 1u;
                    continue;
                }
                if (got < want) arena_buf.truncate(off + got);
            }
            size_t store_way = 2u;
            for (size_t way = 0u; way < 2u; ++way) {
                const auto& de = vb_dedup_tab_[dset][way];
                if (de.epoch != batch_ep || de.gva == r.gva) {
                    if (de.epoch == batch_ep && de.gva == r.gva && got <= de.got) {
                        store_way = 3u;
                    } else {
                        store_way = way;
                    }
                    break;
                }
            }
            if (store_way == 2u) {
                store_way = vb_dedup_rr_[dset] & 1u;
                vb_dedup_rr_[dset] = static_cast<uint8_t>(store_way ^ 1u);
            }
            if (store_way < 2u) {
                vb_dedup_tab_[dset][store_way] = {r.gva, static_cast<uint32_t>(want),
                                                  static_cast<uint32_t>(off), static_cast<uint32_t>(got), batch_ep};
            }
            if (prof_frame_) {
                ++prof_vb_snap_cnt_;
                prof_vb_snap_bytes_ += got;
            }
        }
        if (dr.vb_snap == nullptr) dr.vb_snap = draw_arenas_.AllocVbSnap();
        dr.vb_snap->vb_epoch = vb_write_epoch_;
        if (r.stream == 0xFFu) {
            dr.vb_snap->ib_snap = 1u;
            dr.vb_snap->ib_off = static_cast<uint32_t>(off);
            dr.vb_snap->ib_len = static_cast<uint32_t>(got);
        } else if (r.stream < kMaxVbStreams) {
            dr.vb_snap->vb_mask |= static_cast<uint16_t>(1u << r.stream);
            dr.vb_snap->vb_off[r.stream] = static_cast<uint32_t>(off);
            dr.vb_snap->vb_len[r.stream] = static_cast<uint32_t>(got);
        }
        r.snapped = 1u;
        snapped_any = true;
    }
    if (!vb_copy_chunks_.empty()) {
        uint8_t* const base_dst = arena_buf.data();
        const uint32_t n_chunks = static_cast<uint32_t>(vb_copy_chunks_.size());
        bool did_par = false;
        if (try_pfor_fn_ != nullptr && queued_copy_bytes >= 131072u && n_chunks >= 2u) {
            struct VbCopyCtx {
                uint8_t* dst;
                const VbCopyChunk* chunks;
                uint32_t n;
                std::atomic<uint32_t> next{0};
            } cctx{base_dst, vb_copy_chunks_.data(), n_chunks, {0}};
            did_par = try_pfor_fn_(
                n_chunks, 4u,
                [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t /*wid*/, void* u) {
                    auto* c = static_cast<VbCopyCtx*>(u);
                    for (;;) {
                        const uint32_t idx = c->next.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= c->n) break;
                        const auto& ch = c->chunks[idx];
                        std::memcpy(c->dst + ch.dst_off, ch.src, ch.len);
                    }
                },
                &cctx, try_pfor_user_);
        }
        if (!did_par) {
            for (const auto& ch : vb_copy_chunks_) {
                std::memcpy(base_dst + ch.dst_off, ch.src, ch.len);
            }
        }
        vb_copy_chunks_.clear();
    }
    if (snapped_any) {
        if (++vb_write_epoch_ == 0u) vb_write_epoch_ = 1u;
    }
    if (t_vbs0 != 0ull) prof_vb_snap_ns_ += platform::NowNs() - t_vbs0;
}

uint64_t Stage1FrontEnd::ActiveRt0Va(uint32_t* out_w, uint32_t* out_h) const {
    const uint32_t rtc = regs_[kM3dRtControl];
    const uint32_t cnt = rtc & 0xFu;
    uint32_t idx = 0u;
    if (rtc != 0u) {
        if (cnt == 0u) return 0ull; // depth-only pass!
        idx = (rtc >> 4) & 7u;
    }
    const uint32_t base = kM3dRt0AddrHi + idx * 0x10u;
    if (regs_[base + 4] == 0u && rtc != 0u) return 0ull; // disabled RT format
    const bool is_lin = ((regs_[base + 5] >> 12) & 1u) != 0u;
    const uint32_t bpp = tegra::RtFormatBpp(static_cast<uint8_t>(regs_[base + 4] & 0xFFu));
    const uint32_t raw_w = regs_[base + 2];
    uint32_t eff_w = (is_lin && bpp > 0u) ? (raw_w / bpp) : raw_w;
    uint32_t eff_h = regs_[base + 3];
    if (!is_lin) {
        uint8_t msx = 0u, msy = 0u;
        MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
        if ((msx | msy) != 0u) {
            if (eff_w > 0u) eff_w = (eff_w >> msx) > 0u ? (eff_w >> msx) : 1u;
            if (eff_h > 0u) eff_h = (eff_h >> msy) > 0u ? (eff_h >> msy) : 1u;
        }
    }
    if (out_w) *out_w = eff_w;
    if (out_h) *out_h = eff_h;
    return (static_cast<uint64_t>(regs_[base] & 0xFFu) << 32) | regs_[base + 1];
}

uint32_t Stage1FrontEnd::ActiveRts(uint64_t out_vas[8], uint32_t* out_w, uint32_t* out_h) const {
    for (uint32_t i = 0; i < 8u; ++i) out_vas[i] = 0ull;
    const uint32_t rtc = regs_[kM3dRtControl];
    uint32_t cnt = (rtc != 0u) ? (rtc & 0xFu) : 1u;
    if (cnt > 8u) cnt = 8u;
    if (rtc != 0u && cnt == 0u) {
        return 1u; // depth-only pass (rt_vas[0] = 0)
    }
    uint8_t msx = 0u, msy = 0u;
    MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
    bool got_dim = false;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t idx = (rtc != 0u) ? ((rtc >> (4u + i * 3u)) & 7u) : 0u;
        const uint32_t base = kM3dRt0AddrHi + idx * 0x10u;
        if (regs_[base + 4u] == 0u && rtc != 0u) {
            out_vas[i] = 0ull;
            continue;
        }
        out_vas[i] = (static_cast<uint64_t>(regs_[base] & 0xFFu) << 32) | regs_[base + 1u];
        const bool is_lin = ((regs_[base + 5u] >> 12) & 1u) != 0u;
        const uint32_t bpp = tegra::RtFormatBpp(static_cast<uint8_t>(regs_[base + 4u] & 0xFFu));
        uint32_t eff_w = (is_lin && bpp > 0u) ? (regs_[base + 2u] / bpp) : regs_[base + 2u];
        uint32_t eff_h = regs_[base + 3u];
        if (!is_lin && (msx | msy) != 0u) {
            if (eff_w > 0u) eff_w = (eff_w >> msx) > 0u ? (eff_w >> msx) : 1u;
            if (eff_h > 0u) eff_h = (eff_h >> msy) > 0u ? (eff_h >> msy) : 1u;
        }
        if (!got_dim && eff_w >= 1u && eff_h >= 1u) {
            if (out_w) *out_w = eff_w;
            if (out_h) *out_h = eff_h;
            got_dim = true;
        }
    }
    return cnt > 0u ? cnt : 1u;
}

void Stage1FrontEnd::UpdateActiveRt() {
    const bool forced = force_pass_boundary_;
    force_pass_boundary_ = false;
    channel_rt_stale_ = false;
    uint64_t vas[8]{};
    uint32_t rtw = 0, rth = 0;
    const uint32_t rtc0 = regs_[kM3dRtControl];
    const uint32_t idx0 = (rtc0 != 0u) ? ((rtc0 >> 4) & 7u) : 0u;
    const uint32_t rbase0 = kM3dRt0AddrHi + idx0 * 0x10u;
    const uint32_t rarr0 = regs_[rbase0 + 6u];
    const uint16_t rdepth0 = static_cast<uint16_t>((rarr0 & 0xFFFFu) > 0u ? (rarr0 & 0xFFFFu) : 1u);
    const bool rvol0 = (((rarr0 >> 16) & 1u) != 0u) || (((regs_[rbase0 + 5u] >> 16) & 1u) != 0u);
    uint16_t rbl0 = static_cast<uint16_t>(regs_[rbase0 + 8u] & 0xFFFFu);
    if (((regs_[kM3dRtLayer] >> 16) & 1u) == 0u && rdepth0 > 1u) {
        const uint32_t sel_layer = regs_[kM3dRtLayer] & 0xFFFFu;
        const uint32_t clamped = (sel_layer < rdepth0) ? sel_layer : static_cast<uint32_t>(rdepth0 - 1u);
        rbl0 = static_cast<uint16_t>(rbl0 + clamped);
    }
    uint8_t srgb_mask = 0u;
    uint8_t linear_mask = 0u;
    uint16_t linear_pitch = 0u;
    uint8_t fmts[8]{};
    const uint8_t rf0 = static_cast<uint8_t>(regs_[rbase0 + 4u] & 0xFFu);
    uint32_t cnt = 1u;
    if ((rtc0 & 15u) <= 1u) {
        fmts[0] = rf0;
        srgb_mask = tegra::IsSrgbRtFormat(rf0) ? 1u : 0u;
        vas[0] = ActiveRt0Va(&rtw, &rth);
        if (vas[0] != 0ull && ((regs_[rbase0 + 5u] >> 12) & 1u) != 0u) {
            linear_mask = 1u;
            linear_pitch = static_cast<uint16_t>(regs_[rbase0 + 2u] <= 65535u ? regs_[rbase0 + 2u] : 0u);
        }
    } else {
        cnt = ActiveRts(vas, &rtw, &rth);
        for (uint32_t i = 0; i < cnt && i < 8u; ++i) {
            const uint32_t ridx = (rtc0 != 0u) ? ((rtc0 >> (4u + i * 3u)) & 7u) : 0u;
            const uint32_t rbase = kM3dRt0AddrHi + ridx * 0x10u;
            const uint8_t rf = static_cast<uint8_t>(regs_[rbase + 4u] & 0xFFu);
            fmts[i] = rf;
            if (tegra::IsSrgbRtFormat(rf)) srgb_mask |= static_cast<uint8_t>(1u << i);
            if (vas[i] != 0ull && ((regs_[rbase + 5u] >> 12) & 1u) != 0u) {
                linear_mask |= static_cast<uint8_t>(1u << i);
                if (linear_pitch == 0u) {
                    linear_pitch = static_cast<uint16_t>(regs_[rbase + 2u] <= 65535u ? regs_[rbase + 2u] : 0u);
                }
            }
        }
    }
    const uint8_t rt0_bh_log2 = static_cast<uint8_t>(std::min<uint32_t>((regs_[rbase0 + 5u] >> 4) & 0xFu, 4u));
    const uint8_t rt_tile_info = static_cast<uint8_t>(rt0_bh_log2 | 0x08u | (IsMaxwellGob() ? 0x10u : 0u));
    const uint64_t rt_va = vas[0];
    uint8_t msx = 0u, msy = 0u;
    MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
    const uint8_t msaa_n = static_cast<uint8_t>(1u << ((msx + msy) <= 3u ? (msx + msy) : 3u));
    uint64_t h = cnt ^ (static_cast<uint64_t>(rdepth0) << 16) ^ (static_cast<uint64_t>(rbl0) << 32) ^
                 (rvol0 ? (1ull << 48) : 0ull) ^ (static_cast<uint64_t>(srgb_mask) << 52) ^
                 (static_cast<uint64_t>(linear_mask) << 40) ^
                 (static_cast<uint64_t>(msx | (msy << 2)) << 44);
    for (uint32_t i = 0; i < cnt; ++i) {
        h = (h * 1315423911ull) ^ vas[i] ^ (static_cast<uint64_t>(fmts[i]) << 56);
    }
    const uint64_t eff_zeta = ((regs_[tegra::kM3dZetaEnable] & 1u) != 0) ? current_zeta_va_ : 0ull;
    const uint8_t eff_zeta_fmt = (eff_zeta != 0ull) ? static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu) : 0u;
    const bool zeta_changed = (!passes_.empty() &&
                               (passes_.back().zeta_va != eff_zeta ||
                                (eff_zeta != 0ull && passes_.back().zeta_fmt != eff_zeta_fmt)));
    if (forced || rt_va != current_rt_va_ || h != current_rt_set_hash_ || zeta_changed ||
        (!passes_.empty() && passes_.back().rt_layer_stride != regs_[rbase0 + 7u] * 4u)) {
        current_rt_va_ = rt_va;
        current_rt_set_hash_ = h;
        ++stats_.rt_switches;
        if (passes_.empty() || passes_.back().draw_count > 0 ||
            passes_.back().clear_on_load || passes_.back().clear_depth_on_load ||
            passes_.back().clear_stencil_on_load || passes_.back().rt_clear_mask != 0 ||
            passes_.back().clear_rect_count > 0u) {
            StartNewPass(false, false);
        } else {
            passes_.back().rt_va = rt_va;
            passes_.back().rt_count = cnt;
            std::memcpy(passes_.back().rt_vas, vas, sizeof(vas));
            std::memcpy(passes_.back().rt_fmts, fmts, sizeof(fmts));
            passes_.back().rt_depth = rdepth0;
            passes_.back().rt_is_volume = rvol0;
            passes_.back().rt_linear_mask = linear_mask;
            passes_.back().rt_linear_pitch = linear_pitch;
            passes_.back().rt_tile_info = rt_tile_info;
            passes_.back().msaa_samples = msaa_n;
            passes_.back().rt_base_layer = rbl0;
            passes_.back().rt_layer_stride = regs_[rbase0 + 7u] * 4u;
            passes_.back().rt_srgb_mask = srgb_mask;
            passes_.back().rt0_fmt = rf0;
            passes_.back().zeta_va = eff_zeta;
            passes_.back().zeta_fmt = eff_zeta_fmt;
            uint32_t zw = 0u, zh = 0u;
            ScaledZetaDims(zw, zh);
            const uint32_t zd_raw = regs_[kM3dZetaDepth];
            const uint32_t zlayers = ((zd_raw >> 16) & 1u) ? 1u : ((zd_raw & 0xFFFFu) > 0u ? (zd_raw & 0xFFFFu) : 1u);
            passes_.back().zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
            passes_.back().zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
            passes_.back().zeta_layers = static_cast<uint16_t>(zlayers <= 8u ? zlayers : 8u);
            passes_.back().zeta_layer = static_cast<uint16_t>(regs_[kM3dZetaLayerOffset] & 0xFFFFu);
            if (rtw >= 1u && rth >= 1u) {
                passes_.back().width = (rtw <= ParallelRecorder::kMaxRtDimW) ? rtw : ParallelRecorder::kMaxRtDimW;
                passes_.back().height = (rth <= ParallelRecorder::kMaxRtDimH) ? rth : ParallelRecorder::kMaxRtDimH;
            } else if (rt_va == 0 && eff_zeta != 0 && zw >= 16u && zh >= 16u) {
                passes_.back().width = passes_.back().zeta_width;
                passes_.back().height = passes_.back().zeta_height;
            }
        }
    } else if (!passes_.empty() && passes_.back().draw_count == 0) {
        std::memcpy(passes_.back().rt_fmts, fmts, sizeof(fmts));
        passes_.back().rt_depth = rdepth0;
        passes_.back().rt_is_volume = rvol0;
        passes_.back().rt_linear_mask = linear_mask;
        passes_.back().rt_linear_pitch = linear_pitch;
        passes_.back().rt_tile_info = rt_tile_info;
        passes_.back().msaa_samples = msaa_n;
        passes_.back().rt_base_layer = rbl0;
        passes_.back().rt_layer_stride = regs_[rbase0 + 7u] * 4u;
        passes_.back().rt_srgb_mask = srgb_mask;
        passes_.back().rt0_fmt = rf0;
        if (rtw >= 1u && rth >= 1u) {
            const uint32_t nw = (rtw <= ParallelRecorder::kMaxRtDimW) ? rtw : ParallelRecorder::kMaxRtDimW;
            const uint32_t nh = (rth <= ParallelRecorder::kMaxRtDimH) ? rth : ParallelRecorder::kMaxRtDimH;
            passes_.back().width = nw;
            passes_.back().height = nh;
        }
    }
}

void Stage1FrontEnd::StartNewPass(bool clear_color, bool clear_depth) {
    InvalidateSubseqFold();
    if (passes_.size() >= ParallelRecorder::kMaxPassesPerFrame) {
        if (!pass_cap_warned_) {
            pass_cap_warned_ = true;
            platform::Log("stage1: WARNING hit kMaxPassesPerFrame=%u on frame=%llu; subsequent passes merged into pass %u",
                          ParallelRecorder::kMaxPassesPerFrame,
                          static_cast<unsigned long long>(stage1_frame_seq_),
                          ParallelRecorder::kMaxPassesPerFrame - 1u);
        }
        return;
    }
    PassBatch pb{};
    pb.pass_index = static_cast<uint32_t>(passes_.size());
    pb.first_draw = static_cast<uint32_t>(draws_.size());
    pb.draw_count = 0;
    uint32_t rtw = 0, rth = 0;
    uint64_t vas[8]{};
    pb.rt_count = ActiveRts(vas, &rtw, &rth);
    std::memcpy(pb.rt_vas, vas, sizeof(vas));
    const uint64_t active_rt = vas[0];
    if (rtw >= 1u && rth >= 1u) {
        pb.width = (rtw <= ParallelRecorder::kMaxRtDimW) ? rtw : ParallelRecorder::kMaxRtDimW;
        pb.height = (rth <= ParallelRecorder::kMaxRtDimH) ? rth : ParallelRecorder::kMaxRtDimH;
    } else {
        float sx = 0.0f, sy = 0.0f;
        std::memcpy(&sx, &regs_[kM3dViewportScaleX], 4);
        std::memcpy(&sy, &regs_[kM3dViewportScaleY], 4);
        if (sx < 0.0f) sx = -sx;
        if (sy < 0.0f) sy = -sy;
        const uint32_t vw = static_cast<uint32_t>(sx * 2.0f + 0.5f);
        const uint32_t vh = static_cast<uint32_t>(sy * 2.0f + 0.5f);
        pb.width = (vw >= 16u && vw <= ParallelRecorder::kMaxRtDimW) ? vw : ParallelRecorder::kRtWidth;
        pb.height = (vh >= 16u && vh <= ParallelRecorder::kMaxRtDimH) ? vh : ParallelRecorder::kRtHeight;
    }
    pb.rt_va = (active_rt != 0) ? active_rt : current_rt_va_;
    if (pb.rt_vas[0] == 0 && pb.rt_va != 0) pb.rt_vas[0] = pb.rt_va;
    {
        const uint32_t rtc0 = regs_[kM3dRtControl];
        const uint32_t idx0 = (rtc0 != 0u) ? ((rtc0 >> 4) & 7u) : 0u;
        const uint32_t rbase0 = kM3dRt0AddrHi + idx0 * 0x10u;
        const uint32_t rarr0 = regs_[rbase0 + 6u];
        pb.rt_depth = static_cast<uint16_t>((rarr0 & 0xFFFFu) > 0u ? (rarr0 & 0xFFFFu) : 1u);
        pb.rt_is_volume = (((rarr0 >> 16) & 1u) != 0u) || (((regs_[rbase0 + 5u] >> 16) & 1u) != 0u);
        uint16_t pb_rbl = static_cast<uint16_t>(regs_[rbase0 + 8u] & 0xFFFFu);
        if (((regs_[kM3dRtLayer] >> 16) & 1u) == 0u && pb.rt_depth > 1u) {
            const uint32_t sel_layer = regs_[kM3dRtLayer] & 0xFFFFu;
            const uint32_t clamped = (sel_layer < pb.rt_depth) ? sel_layer : static_cast<uint32_t>(pb.rt_depth - 1u);
            pb_rbl = static_cast<uint16_t>(pb_rbl + clamped);
        }
        pb.rt_base_layer = pb_rbl;
        pb.rt_layer_stride = regs_[rbase0 + 7u] * 4u;
        pb.rt0_fmt = static_cast<uint8_t>(regs_[rbase0 + 4u] & 0xFFu);
        uint8_t srgb_mask = 0u;
        uint8_t linear_mask = 0u;
        uint16_t linear_pitch = 0u;
        for (uint32_t i = 0; i < pb.rt_count && i < 8u; ++i) {
            const uint32_t ridx = (rtc0 != 0u) ? ((rtc0 >> (4u + i * 3u)) & 7u) : 0u;
            const uint32_t rbase = kM3dRt0AddrHi + ridx * 0x10u;
            const uint8_t rf = static_cast<uint8_t>(regs_[rbase + 4u] & 0xFFu);
            pb.rt_fmts[i] = rf;
            if (tegra::IsSrgbRtFormat(rf)) srgb_mask |= static_cast<uint8_t>(1u << i);
            if (pb.rt_vas[i] != 0ull && ((regs_[rbase + 5u] >> 12) & 1u) != 0u) {
                linear_mask |= static_cast<uint8_t>(1u << i);
                if (linear_pitch == 0u) {
                    linear_pitch = static_cast<uint16_t>(regs_[rbase + 2u] <= 65535u ? regs_[rbase + 2u] : 0u);
                }
            }
        }
        pb.rt_srgb_mask = srgb_mask;
        pb.rt_linear_mask = linear_mask;
        pb.rt_linear_pitch = linear_pitch;
        const uint8_t rt0_bh_log2 = static_cast<uint8_t>(std::min<uint32_t>((regs_[rbase0 + 5u] >> 4) & 0xFu, 4u));
        pb.rt_tile_info = static_cast<uint8_t>(rt0_bh_log2 | 0x08u | (IsMaxwellGob() ? 0x10u : 0u));
        uint8_t pb_msx = 0u, pb_msy = 0u;
        MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], pb_msx, pb_msy);
        pb.msaa_samples = static_cast<uint8_t>(1u << ((pb_msx + pb_msy) <= 3u ? (pb_msx + pb_msy) : 3u));
    }
    const bool zeta_en_start = (regs_[tegra::kM3dZetaEnable] & 1u) != 0;
    pb.zeta_va = zeta_en_start ? current_zeta_va_ : 0ull;
    pb.zeta_fmt = (pb.zeta_va != 0ull) ? static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu) : 0u;
    uint32_t zw = 0u, zh = 0u;
    ScaledZetaDims(zw, zh);
    const uint32_t zd_raw = regs_[kM3dZetaDepth];
    const uint32_t zlayers = ((zd_raw >> 16) & 1u) ? 1u : ((zd_raw & 0xFFFFu) > 0u ? (zd_raw & 0xFFFFu) : 1u);
    pb.zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
    pb.zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
    pb.zeta_layers = static_cast<uint16_t>(zlayers <= 8u ? zlayers : 8u);
    pb.zeta_layer = static_cast<uint16_t>(regs_[kM3dZetaLayerOffset] & 0xFFFFu);
    if (pb.rt_va == 0 && pb.zeta_va != 0 && zw >= 16u && zh >= 16u) {
        pb.width = pb.zeta_width;
        pb.height = pb.zeta_height;
    }
    pb.clear_on_load = clear_color;
    pb.rt_clear_mask = clear_color ? 1u : 0u;
    pb.clear_depth_on_load = clear_depth;
    if (clear_color) {
        std::memcpy(pb.clear_color, &regs_[kM3dClearColor0], sizeof(pb.clear_color));
        std::memcpy(pb.rt_clear_colors[0], &regs_[kM3dClearColor0], sizeof(pb.clear_color));
    }
    if (clear_depth) {
        std::memcpy(&pb.clear_depth, &regs_[kM3dClearDepth], sizeof(pb.clear_depth));
    }
    if (clear_color || clear_depth) {
        uint8_t msx = 0u, msy = 0u;
        MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
        for (uint32_t i = 0u; i < pb.rt_count && i < 8u; ++i) {
            const uint64_t rva = (i == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[i];
            if (rva < 0x100000ull) continue;
            const bool is_lin = ((pb.rt_linear_mask >> i) & 1u) != 0u;
            RecordMsaaSurface(rva, is_lin ? 0u : msx, is_lin ? 0u : msy);
            const uint64_t span = PassRtSpanBytes(pb);
            const uint64_t end_va = (span > 0ull) ? (rva + span) : rva;
            RecordRecentRtVa(rva, end_va);
        }
        if (pb.zeta_va >= 0x100000ull) {
            const bool z_lin = ((regs_[kM3dZetaTileMode] >> 12) & 1u) != 0u;
            RecordMsaaSurface(pb.zeta_va, z_lin ? 0u : msx, z_lin ? 0u : msy);
            RecordRecentRtVa(pb.zeta_va);
        }
    }
    passes_.push_back(pb);
}

void Stage1FrontEnd::FlushInlineUbo() {
    if (inline_ubo_count_ == 0 || !ubo_ring_) {
        return;
    }
    DefaultDrawUbo ubo{};
    if (inline_ubo_count_ >= 8) {
        // Guest supplied real DrawUbo words (offset_scale[4] + color[4] + optional pad)
        const size_t copy_bytes = inline_ubo_count_ * 4 <= sizeof(ubo) ? inline_ubo_count_ * 4 : sizeof(ubo);
        std::memcpy(&ubo, inline_ubo_words_, copy_bytes);
    } else {
        const uint32_t idx = static_cast<uint32_t>(draws_.size());
        const float f = static_cast<float>(idx & 63u) / 64.0f;
        ubo.offset_scale[0] = (f * 1.8f) - 0.9f;
        ubo.offset_scale[1] = (static_cast<float>(passes_.size() & 15u) / 16.0f) * 1.6f - 0.8f;
        ubo.offset_scale[2] = 0.03f;
        ubo.offset_scale[3] = 0.03f;
        ubo.color[0] = f;
        ubo.color[1] = 1.0f - f;
        ubo.color[2] = 0.6f;
        ubo.color[3] = 1.0f;
    }

    uint64_t va = 0;
    if (ubo_ring_->PushCopySlot(cur_ubo_slot_, &ubo, sizeof(ubo), 256, &va)) {
        last_ubo_gpu_va_ = va;
        last_ubo_size_ = sizeof(ubo);
        const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
        if (cb_va != 0) {
            buffer_cache_.InsertStaging({cb_va, va, sizeof(ubo), stats_.submits});
            rcu_dirty_ = true;
        }
    }
    inline_ubo_count_ = 0;
}

[[gnu::noinline]] bool Stage1FrontEnd::ResolveDrawCbufTplDirty(
    DrawResources& res, uint32_t cur_draw_idx, CbufTplSlot& tpl,
    const uint32_t dirt_mask[3], const uint32_t rebind_mask[3]) {
    // Clearing cbuf_dirty_mask_ for tpl would hide updates from an earlier program cached in L0.
    last_cbuf_ver_ = 0u;
    last_cbuf_block_ = nullptr;
    const uint32_t total = tpl.total_entries;
    const DrawCbufEntry* src = tpl.blk->Entries();
    if (__builtin_expect((rebind_mask[0] | rebind_mask[1] | rebind_mask[2]) == 0u &&
                         ((dirt_mask[0] & ~tpl.inline_mask[0]) |
                          (dirt_mask[1] & ~tpl.inline_mask[1]) |
                          (dirt_mask[2] & ~tpl.inline_mask[2])) == 0u, 1)) {
        uint8_t dirty_ei[28];
        uint64_t dirty_hva[28];
        uint32_t dirty_cnt = 0u;
        uint64_t loc_snap_gva = 0ull, loc_snap_hva = 0ull;
        uint32_t loc_snap_sz = 0u;
        uint32_t nri = 0u;
        for (uint32_t ei = 0u; ei < total; ++ei) {
            const auto& e = src[ei];
            if (e.guest_va == 0ull) continue;
            const uint32_t cur_nri = nri++;
            const uint32_t bit = 1u << e.slot;
            if ((dirt_mask[e.stage] & bit) == 0u) continue;
            const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
            uint64_t hva = 0ull;
            if (e.guest_va == loc_snap_gva && e.size <= loc_snap_sz && loc_snap_hva != 0ull) {
                hva = loc_snap_hva;
            } else if (!LookupCbufFrameCache(e.guest_va, e.size, &hva)) {
                uint32_t ssz = e.size;
                if (cur_nri < 24u && tpl.snap_sz[cur_nri] > ssz) ssz = tpl.snap_sz[cur_nri];
                if (!SnapshotGuestCbuf(e.guest_va, ssz, &hva)) return false;
                StoreCbufFrameCache(e.guest_va, hva, ssz);
                loc_snap_gva = e.guest_va;
                loc_snap_hva = hva;
                loc_snap_sz = ssz;
            }
            cbuf_host_va_[hw_st][e.slot] = hva;
            cbuf_host_sz_[hw_st][e.slot] = e.size;
            cbuf_dirty_mask_[hw_st] &= ~bit;
            if (hva != e.host_va) {
                dirty_ei[dirty_cnt] = static_cast<uint8_t>(ei);
                dirty_hva[dirty_cnt] = hva;
                ++dirty_cnt;
            }
        }
        if (__builtin_expect(tpl.def_cnt != 0u, 0)) {
            for (uint32_t ei = 0u; ei < total; ++ei) {
                const auto& e = src[ei];
                if (e.guest_va == 0ull || (tpl.inline_mask[e.stage] & (1u << e.slot)) != 0u) continue;
                const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
                if (__builtin_expect(cbuf_tracked_size_[hw_st][e.slot] < e.size, 0)) {
                    TrackDeferredCbuf(hw_st, e.slot, e.guest_va, e.size);
                }
            }
        }
        if (dirty_cnt == 0u) {
            tpl.ver = cbuf_ver_;
            res.cbufs = tpl.blk;
            return true;
        }
        DrawCbufBlock* nb = draw_arenas_.AllocCbufBlock(total, cur_draw_idx);
        for (uint32_t st = 0u; st < 3u; ++st) {
            const uint32_t rb = (tpl.blk->valid_mask[st] & (1u << 17)) & ~tpl.blk->guest_mask[st];
            nb->guest_mask[st] = tpl.blk->guest_mask[st];
            nb->valid_mask[st] = tpl.inline_mask[st] | rb;
            nb->present_mask[st] = nb->guest_mask[st] | nb->valid_mask[st];
            nb->stage_off[st] = tpl.blk->stage_off[st];
        }
        DrawCbufEntry* dst = nb->Entries();
        std::memcpy(dst, src, total * sizeof(DrawCbufEntry));
        for (uint32_t k = 0u; k < dirty_cnt; ++k) {
            dst[dirty_ei[k]].host_va = dirty_hva[k];
        }
        tpl.blk = nb;
        tpl.ver = cbuf_ver_;
        res.cbufs = nb;
        def_cb_pending_ += tpl.def_cnt;
        return true;
    }
    uint64_t resolved_gva[28];
    uint64_t resolved_va[28];
    uint32_t resolved_sz[28];
    bool any_changed = false;
    uint32_t nri = 0u;
    for (uint32_t ei = 0u; ei < total; ++ei) {
        const auto& e = src[ei];
        if (e.guest_va == 0ull) {
            resolved_gva[ei] = 0ull;
            resolved_va[ei] = e.host_va;
            resolved_sz[ei] = e.size;
            continue;
        }
        const uint32_t cur_nri = nri++;
        const uint32_t bit = 1u << e.slot;
        const bool reb = (rebind_mask[e.stage] & bit) != 0u;
        const bool drt = (dirt_mask[e.stage] & bit) != 0u;
        if (!reb && !drt) {
            if (__builtin_expect((tpl.inline_mask[e.stage] & bit) == 0u, 0)) {
                const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
                if (__builtin_expect(cbuf_tracked_size_[hw_st][e.slot] < e.size, 0)) {
                    TrackDeferredCbuf(hw_st, e.slot, e.guest_va, e.size);
                }
            }
            resolved_gva[ei] = e.guest_va;
            resolved_va[ei] = e.host_va;
            resolved_sz[ei] = e.size;
            continue;
        }
        const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
        const uint64_t new_gva = reb ? bound_cbuf_va_[hw_st][e.slot] : e.guest_va;
        uint32_t sz = e.size;
        if (reb) {
            const uint32_t raw_sz = bound_cbuf_size_[hw_st][e.slot];
            tpl.raw_bound_sz[cur_nri] = raw_sz;
            sz = (raw_sz == 0u) ? 256u : (raw_sz > 65536u ? 65536u : raw_sz);
            const uint32_t need = tpl.need_sz[cur_nri];
            if (need > 0u && need < sz) sz = need;
            if (new_gva != e.guest_va) {
                uint32_t ssz = sz;
                if ((tpl.inline_mask[e.stage] & bit) != 0u) {
                    for (uint32_t oi = 0u; oi < total; ++oi) {
                        const auto& oe = src[oi];
                        if (oe.guest_va != 0ull && (tpl.inline_mask[oe.stage] & (1u << oe.slot)) != 0u) {
                            const uint32_t ohw = (oe.stage == 2u && res.mesh_has_task) ? 3u : oe.stage;
                            if (bound_cbuf_va_[ohw][oe.slot] == new_gva) {
                                uint32_t osz = bound_cbuf_size_[ohw][oe.slot];
                                if (osz == 0u) osz = 256u;
                                if (osz > 65536u) osz = 65536u;
                                if (osz > ssz) ssz = osz;
                            }
                        }
                    }
                }
                tpl.snap_sz[cur_nri] = ssz;
            } else if (sz > tpl.snap_sz[cur_nri]) {
                tpl.snap_sz[cur_nri] = sz;
            }
        }
        resolved_gva[ei] = new_gva;
        resolved_sz[ei] = sz;
        if ((tpl.inline_mask[e.stage] & bit) == 0u) {
            TrackDeferredCbuf(hw_st, e.slot, new_gva, sz);
            cbuf_dirty_mask_[hw_st] &= ~bit;
            resolved_va[ei] = 0ull;
            if (new_gva != e.guest_va || sz != e.size) any_changed = true;
            continue;
        }
        uint64_t hva = 0ull;
        if (!LookupCbufFrameCache(new_gva, sz, &hva)) {
            const uint32_t ssz = (tpl.snap_sz[cur_nri] >= sz) ? tpl.snap_sz[cur_nri] : sz;
            if (!SnapshotGuestCbuf(new_gva, ssz, &hva)) {
                return false;
            }
            StoreCbufFrameCache(new_gva, hva, ssz);
        }
        cbuf_host_va_[hw_st][e.slot] = hva;
        cbuf_host_sz_[hw_st][e.slot] = sz;
        cbuf_dirty_mask_[hw_st] &= ~bit;
        resolved_va[ei] = hva;
        if (hva != e.host_va || new_gva != e.guest_va || sz != e.size) any_changed = true;
    }
    if (!any_changed) {
        tpl.ver = cbuf_ver_;
        res.cbufs = tpl.blk;
        return true;
    }
    DrawCbufBlock* nb = draw_arenas_.AllocCbufBlock(total, cur_draw_idx);
    for (uint32_t st = 0u; st < 3u; ++st) {
        const uint32_t rb = (tpl.blk->valid_mask[st] & (1u << 17)) & ~tpl.blk->guest_mask[st];
        nb->guest_mask[st] = tpl.blk->guest_mask[st];
        nb->valid_mask[st] = tpl.inline_mask[st] | rb;
        nb->present_mask[st] = nb->guest_mask[st] | nb->valid_mask[st];
        nb->stage_off[st] = tpl.blk->stage_off[st];
    }
    DrawCbufEntry* dst = nb->Entries();
    std::memcpy(dst, src, total * sizeof(DrawCbufEntry));
    for (uint32_t ei = 0u; ei < total; ++ei) {
        if (src[ei].guest_va != 0ull) {
            dst[ei].guest_va = resolved_gva[ei];
            dst[ei].host_va = resolved_va[ei];
            dst[ei].size = resolved_sz[ei];
        }
    }
    tpl.blk = nb;
    tpl.ver = cbuf_ver_;
    res.cbufs = nb;
    def_cb_pending_ += tpl.def_cnt;
    return true;
}

bool Stage1FrontEnd::EmitSameProgDirtyCbufs(
    DrawResources& res, uint32_t cur_draw_idx, uint32_t num_cbuf_stages,
    uint32_t dirt0, uint32_t dirt1, uint32_t dirt2, bool can_fast_rebind) {
    const uint32_t dmasks[3] = {dirt0, dirt1, dirt2};
    uint64_t loc_snap_gva = 0ull, loc_snap_hva = 0ull;
    uint32_t loc_snap_sz = 0u;
    bool any_changed = false;
    for (uint32_t st = 0u; st < num_cbuf_stages; ++st) {
        uint32_t dm = dmasks[st];
        if (dm == 0u) continue;
        const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
        while (dm != 0u) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
            dm &= dm - 1u;
            const uint32_t bit = 1u << sl;
            const auto entry = last_cbuf_slot_idx_[st][sl];
            auto& ce = last_cbuf_entries_[entry];
            auto& sizes = last_cbuf_sizes_[entry];
            if (can_fast_rebind) {
                const uint64_t new_gva = bound_cbuf_va_[hw_st][sl];
                const bool gva_changed = (ce.guest_va != new_gva);
                if (gva_changed) any_changed = true;
                ce.guest_va = new_gva;
                uint32_t sz = bound_cbuf_size_[hw_st][sl];
                if (sz == 0u) sz = 256u;
                if (sz > 65536u) sz = 65536u;
                if (sizes.need > 0u && sizes.need < sz) sz = sizes.need;
                if (ce.size != sz) any_changed = true;
                ce.size = sz;
                if (!ce.host_va) {
                    sizes.snapshot = sz;
                } else if (gva_changed) {
                    uint32_t ssz = sz;
                    for (uint32_t oi = 0u; oi < last_inline_count_; ++oi) {
                        const auto& oe = last_cbuf_entries_[last_inline_indices_[oi]];
                        if (oe.host_va && oe.guest_va == new_gva && oe.size > ssz) ssz = oe.size;
                    }
                    sizes.snapshot = ssz;
                } else if (sz > sizes.snapshot) {
                    sizes.snapshot = sz;
                }
            }
            if (!ce.host_va) {
                TrackDeferredCbuf(hw_st, sl, ce.guest_va, ce.size);
                cbuf_dirty_mask_[hw_st] &= ~bit;
            } else {
                uint64_t host_va = 0ull;
                if (ce.guest_va == loc_snap_gva && ce.size <= loc_snap_sz && loc_snap_hva != 0ull) {
                    host_va = loc_snap_hva;
                } else if (!LookupCbufFrameCache(ce.guest_va, ce.size, &host_va)) {
                    const uint32_t snap_sz = (sizes.snapshot >= ce.size) ? sizes.snapshot : ce.size;
                    if (!SnapshotGuestCbuf(ce.guest_va, snap_sz, &host_va)) {
                        return false;
                    }
                    StoreCbufFrameCache(ce.guest_va, host_va, snap_sz);
                    loc_snap_gva = ce.guest_va;
                    loc_snap_hva = host_va;
                    loc_snap_sz = snap_sz;
                }
                if (ce.host_va != host_va) any_changed = true;
                ce.host_va = host_va;
                cbuf_host_va_[hw_st][sl] = host_va;
                cbuf_host_sz_[hw_st][sl] = ce.size;
                cbuf_dirty_mask_[hw_st] &= ~bit;
            }
        }
    }
    if (can_fast_rebind) last_cbuf_ver_ = cbuf_ver_;
    if (!any_changed && last_cbuf_block_ != nullptr) {
        res.cbufs = last_cbuf_block_;
        return true;
    }
    const uint32_t root_mask = last_cbuf_root_mask_;
    const uint32_t cnt = last_cbuf_count_;
    const uint32_t total = cnt + static_cast<uint32_t>(__builtin_popcount(root_mask));
    if (total == 0u) {
        res.cbufs = nullptr;
        last_cbuf_block_ = nullptr;
        return true;
    }
    DrawCbufBlock* blk = draw_arenas_.AllocCbufBlock(total, cur_draw_idx);
    const DrawCbufBlock* prev = last_cbuf_block_;
    for (uint32_t st = 0u; st < 3u; ++st) {
        blk->guest_mask[st] = prev->guest_mask[st];
        blk->valid_mask[st] = prev->valid_mask[st];
        blk->present_mask[st] = prev->present_mask[st];
        blk->stage_off[st] = prev->stage_off[st];
    }
    DrawCbufEntry* dst = blk->Entries();
    if (__builtin_expect(root_mask == 0u, 1)) {
        std::memcpy(dst, last_cbuf_entries_, cnt * sizeof(DrawCbufEntry));
    } else {
        uint32_t out = 0u;
        uint32_t in = 0u;
        for (uint32_t st = 0u; st < 3u; ++st) {
            while (in < cnt && last_cbuf_entries_[in].stage == st) dst[out++] = last_cbuf_entries_[in++];
            if (root_mask & (1u << st)) {
                dst[out++] = {0ull, root_tables_host_va_, static_cast<uint32_t>(sizeof(root_tables_)),
                              static_cast<uint8_t>(st), 17u, 0u, 0u};
            }
        }
    }
    res.cbufs = blk;
    last_cbuf_block_ = blk;
    def_cb_pending_ += last_cbuf_def_cnt_;
    return true;
}

[[gnu::noinline]] void Stage1FrontEnd::EmitDrawCbufSlow(
    DrawResources& res, const PassBatch& cur, uint32_t cur_draw_idx,
    uint64_t hk_vs, uint64_t hk_gs, uint64_t fs_va,
    uint32_t num_cbuf_stages, bool same_prog) {
    uint32_t emitted_blk_total = 0u;
    auto emit_cbuf_block = [&](const DrawCbufEntry* entries, uint32_t cnt,
                               const uint32_t gmask[3], const uint32_t vmask[3],
                               const uint32_t hmask[3], bool allow_cache) {
        uint32_t root_add_mask = 0u;
        if (__builtin_expect(root_tables_loaded_ && root_tables_host_va_ != 0ull, 0)) {
            constexpr uint32_t kRootBit = 1u << 17;
            for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
                const bool compile_input = (st == 0u && res.tex_cb_slot != 2u);
                if ((gmask[st] & kRootBit) == 0u && (vmask[st] & kRootBit) == 0u &&
                    (compile_input || (hmask[st] & kRootBit) != 0u)) {
                    root_add_mask |= (1u << st);
                }
            }
        }
        const uint32_t total = cnt + static_cast<uint32_t>(__builtin_popcount(root_add_mask));
        if (total == 0u) {
            res.cbufs = nullptr;
            last_cbuf_block_ = nullptr;
            return;
        }
        DrawCbufBlock* blk = draw_arenas_.AllocCbufBlock(total, cur_draw_idx);
        for (uint32_t st = 0; st < 3u; ++st) {
            const uint32_t rb = (root_add_mask & (1u << st)) ? (1u << 17) : 0u;
            blk->guest_mask[st] = gmask[st];
            blk->valid_mask[st] = vmask[st] | rb;
            blk->present_mask[st] = blk->guest_mask[st] | blk->valid_mask[st];
        }
        DrawCbufEntry* dst = blk->Entries();
        if (__builtin_expect(root_add_mask == 0u, 1)) {
            blk->stage_off[0] = 0u;
            blk->stage_off[1] = static_cast<uint8_t>(__builtin_popcount(gmask[0]));
            blk->stage_off[2] = static_cast<uint8_t>(blk->stage_off[1] + __builtin_popcount(gmask[1]));
            std::memcpy(dst, entries, cnt * sizeof(DrawCbufEntry));
        } else {
            uint32_t out = 0u;
            uint32_t in = 0u;
            for (uint32_t st = 0; st < 3u; ++st) {
                blk->stage_off[st] = static_cast<uint8_t>(out);
                while (in < cnt && entries[in].stage == st) dst[out++] = entries[in++];
                if (root_add_mask & (1u << st)) {
                    dst[out++] = {0ull, root_tables_host_va_, static_cast<uint32_t>(sizeof(root_tables_)),
                                  static_cast<uint8_t>(st), 17u, 0u, 0u};
                }
            }
        }
        res.cbufs = blk;
        if (allow_cache) {
            emitted_blk_total = total;
            last_cbuf_block_ = blk;
            last_cbuf_pass_idx_ = cur.pass_index;
            last_cbuf_tex_slot_ = res.tex_cb_slot;
            last_cbuf_f2i_ = res.f2i_nan_indefinite;
            last_cbuf_has_root_ = root_tables_loaded_;
            last_cbuf_root_va_ = root_tables_host_va_;
            last_cbuf_root_mask_ = root_add_mask;
        } else {
            last_cbuf_block_ = nullptr;
        }
    };
    if (__builtin_expect(ubo_ring_ == nullptr || gpu_va_fn_ == nullptr, 0)) {
        const uint32_t zero_mask[3]{};
        const uint32_t all_mask[3]{0x3FFFFu, 0x3FFFFu, 0x3FFFFu};
        emit_cbuf_block(nullptr, 0u, zero_mask, zero_mask, all_mask, false);
        return;
    }
    bool can_fast_rebind = false;
    if (same_prog && cbuf_ver_ != last_cbuf_ver_ && last_cbuf_ver_ != 0u) {
        if (__builtin_expect(num_cbuf_stages == 2u, 1)) {
            const uint32_t gm0 = cbuf_bound_mask_[0] & last_cbuf_hint_mask_[0];
            const uint32_t gm1 = cbuf_bound_mask_[1] & last_cbuf_hint_mask_[1];
            can_fast_rebind = (gm0 == last_cbuf_guest_mask_[0] && gm1 == last_cbuf_guest_mask_[1] &&
                               (cbuf_is_inline_mask_[0] & gm0) == last_cbuf_inline_mask_[0] &&
                               (cbuf_is_inline_mask_[1] & gm1) == last_cbuf_inline_mask_[1]);
        } else {
            can_fast_rebind = true;
            for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
                const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                const uint32_t gm = cbuf_bound_mask_[hw_st] & last_cbuf_hint_mask_[st];
                if (gm != last_cbuf_guest_mask_[st] ||
                    (cbuf_is_inline_mask_[hw_st] & gm) != last_cbuf_inline_mask_[st]) {
                    can_fast_rebind = false;
                    break;
                }
            }
        }
    }
    if (cbuf_ver_ != 0u && same_prog && (cbuf_ver_ == last_cbuf_ver_ || can_fast_rebind)) {
        uint32_t any_dirty = (cbuf_dirty_mask_[0] & last_cbuf_guest_mask_[0]) |
                             (cbuf_dirty_mask_[1] & last_cbuf_guest_mask_[1]);
        if (__builtin_expect(num_cbuf_stages > 2u, 0)) {
            const uint32_t hw2 = res.mesh_has_task ? 3u : 2u;
            any_dirty |= (cbuf_dirty_mask_[hw2] & last_cbuf_guest_mask_[2]);
        }
        uint32_t out_vmask[3] = {last_cbuf_valid_mask_[0], last_cbuf_valid_mask_[1], last_cbuf_valid_mask_[2]};
        bool rebind_ok = true;
        if (any_dirty != 0u) {
            for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
                const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                uint32_t dm = cbuf_dirty_mask_[hw_st] & last_cbuf_guest_mask_[st];
                while (dm != 0u) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                    dm &= dm - 1u;
                    const uint32_t bit = 1u << sl;
                    const auto entry = last_cbuf_slot_idx_[st][sl];
                    auto& ce = last_cbuf_entries_[entry];
                    auto& sizes = last_cbuf_sizes_[entry];
                    if (can_fast_rebind) {
                        const uint64_t new_gva = bound_cbuf_va_[hw_st][sl];
                        const bool gva_changed = (ce.guest_va != new_gva);
                        ce.guest_va = new_gva;
                        uint32_t sz = bound_cbuf_size_[hw_st][sl];
                        if (sz == 0u) sz = 256u;
                        if (sz > 65536u) sz = 65536u;
                        if (sizes.need > 0u && sizes.need < sz) sz = sizes.need;
                        ce.size = sz;
                        if (!ce.host_va) {
                            sizes.snapshot = sz;
                        } else if (gva_changed) {
                            uint32_t ssz = sz;
                            for (uint32_t oi = 0u; oi < last_inline_count_; ++oi) {
                                const auto& oe = last_cbuf_entries_[last_inline_indices_[oi]];
                                if (oe.host_va && oe.guest_va == new_gva && oe.size > ssz) ssz = oe.size;
                            }
                            sizes.snapshot = ssz;
                        } else if (sz > sizes.snapshot) {
                            sizes.snapshot = sz;
                        }
                    }
                    if (!ce.host_va) {
                        TrackDeferredCbuf(hw_st, sl, ce.guest_va, ce.size);
                        cbuf_dirty_mask_[hw_st] &= ~bit;
                    } else {
                        uint64_t host_va = 0;
                        if (!LookupCbufFrameCache(ce.guest_va, ce.size, &host_va)) {
                            const uint32_t snap_sz = (sizes.snapshot >= ce.size) ? sizes.snapshot : ce.size;
                            if (SnapshotGuestCbuf(ce.guest_va, snap_sz, &host_va)) {
                                StoreCbufFrameCache(ce.guest_va, host_va, snap_sz);
                            }
                        }
                        if (host_va != 0) {
                            ce.host_va = host_va;
                            cbuf_host_va_[hw_st][sl] = host_va;
                            cbuf_host_sz_[hw_st][sl] = ce.size;
                            cbuf_dirty_mask_[hw_st] &= ~bit;
                        } else {
                            ce.host_va = 0;
                            out_vmask[st] &= ~bit;
                            last_cbuf_ver_ = 0u;
                            rebind_ok = false;
                        }
                    }
                }
            }
            if (can_fast_rebind && rebind_ok) {
                last_cbuf_ver_ = cbuf_ver_;
            }
        } else if (can_fast_rebind) {
            last_cbuf_ver_ = cbuf_ver_;
        }
        emit_cbuf_block(last_cbuf_entries_, last_cbuf_count_, last_cbuf_guest_mask_, out_vmask,
                        last_cbuf_hint_mask_, rebind_ok);
        def_cb_pending_ += last_cbuf_def_cnt_;
        if (prof_frame_ && hk_vs != 0) {
            if (last_hint_ptr_ != nullptr) ++prof_hint_hits_;
            else ++prof_hint_misses_;
        }
        return;
    }
    const ShaderCbufHint* hint = nullptr;
    if (hk_vs != 0) {
        if (hk_vs == last_hint_vs_ && hk_gs == last_hint_gs_ && fs_va == last_hint_fs_) {
            hint = last_hint_ptr_;
        } else {
            const uint32_t l1_idx = static_cast<uint32_t>(
                ((hk_vs >> 8) ^ ((fs_va >> 8) * 31ull) ^ (hk_gs >> 8)) & (kHintL1Slots - 1u));
            auto& hl1 = hint_l1_[l1_idx];
            if (hl1.vs_va == hk_vs && hl1.gs_va == hk_gs && hl1.fs_va == fs_va) {
                hint = hl1.ptr;
            } else {
                const uint64_t kh = ((hk_vs >> 8) * 0x9e3779b97f4a7c15ull) ^
                                    ((hk_gs >> 8) * 0x517cc1b727220a95ull) ^
                                    ((fs_va >> 8) * 0xbf58476d1ce4e5b9ull);
                const uint32_t base = static_cast<uint32_t>((kh ^ (kh >> 33)) & (kCbufHintSlots - 1u));
                for (uint32_t p = 0; p < 16u; ++p) {
                    const auto& h = cbuf_hints_[(base + p) & (kCbufHintSlots - 1u)];
                    if (h.vs_va == 0) break;
                    if (h.vs_va == hk_vs && h.gs_va == hk_gs && h.fs_va == fs_va) {
                        hint = &h;
                        break;
                    }
                }
                hl1 = {hk_vs, hk_gs, fs_va, hint};
            }
            last_hint_vs_ = hk_vs;
            last_hint_gs_ = hk_gs;
            last_hint_fs_ = fs_va;
            last_hint_ptr_ = hint;
        }
        if (prof_frame_) {
            if (hint != nullptr) ++prof_hint_hits_;
            else ++prof_hint_misses_;
        }
    }
    uint32_t rec_cnt = 0;
    uint32_t rec_def = 0;
    uint32_t rec_inline_cnt = 0;
    auto& rec_inline_idx = last_inline_indices_;
    bool all_ok = true;
    uint32_t rec_gmask[3]{};
    uint32_t rec_vmask[3]{};
    uint32_t rec_inline_mask[3]{};
    uint32_t rec_hint_mask[3]{0x3FFFFu, 0x3FFFFu, 0x3FFFFu};
    for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
        const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
        const uint32_t hmask = hint ? hint->mask[st] : 0x3FFFFu;
        rec_hint_mask[st] = hmask;
        uint32_t bmask = cbuf_bound_mask_[hw_st] & hmask;
        rec_inline_mask[st] = cbuf_is_inline_mask_[hw_st] & bmask;
        while (bmask != 0) {
            const uint32_t slot = static_cast<uint32_t>(__builtin_ctz(bmask));
            bmask &= bmask - 1u;
            const uint64_t gva = bound_cbuf_va_[hw_st][slot];
            const uint32_t bit = 1u << slot;
            uint32_t sz = bound_cbuf_size_[hw_st][slot];
            if (sz == 0) sz = 256u;
            if (sz > 65536u) sz = 65536u;
            uint32_t clamped_need = 0u;
            if (hint != nullptr) {
                const uint32_t need = hint->sizes[st][slot];
                if (need > 0u) {
                    clamped_need = need;
                    if (need < sz) sz = need;
                }
            }
            rec_gmask[st] |= bit;
            if ((cbuf_is_inline_mask_[hw_st] & bit) == 0u) {
                // Defer non-inline cbufs: deduplicated & copied in parallel across 4 CCX-1 workers!
                TrackDeferredCbuf(hw_st, slot, gva, sz);
                cbuf_dirty_mask_[hw_st] &= ~bit;
                ++def_cb_pending_;
                ++rec_def;
                if (rec_cnt < 54u) {
                    last_cbuf_slot_idx_[st][slot] = static_cast<uint8_t>(rec_cnt);
                    last_cbuf_sizes_[rec_cnt] = {clamped_need, sz};
                    last_cbuf_entries_[rec_cnt++] = {gva, 0ull, sz, static_cast<uint8_t>(st),
                                                     static_cast<uint8_t>(slot), 0u, 0u};
                }
                continue;
            }
            uint32_t cross_max_sz = sz;
            uint64_t host_va = 0;
            if ((cbuf_dirty_mask_[hw_st] & bit) == 0 && cbuf_host_va_[hw_st][slot] != 0 && cbuf_host_sz_[hw_st][slot] >= sz) {
                host_va = cbuf_host_va_[hw_st][slot];
                rec_vmask[st] |= bit;
            } else {
                if (LookupCbufFrameCache(gva, sz, &host_va, &cross_max_sz)) {
                    rec_vmask[st] |= bit;
                    cbuf_host_va_[hw_st][slot] = host_va;
                    cbuf_host_sz_[hw_st][slot] = sz;
                    cbuf_dirty_mask_[hw_st] &= ~bit;
                } else {
                    if (hint != nullptr && st + 1u < num_cbuf_stages) {
                        for (uint32_t ost = st + 1u; ost < num_cbuf_stages; ++ost) {
                            const uint32_t ohw = (ost == 2u && res.mesh_has_task) ? 3u : ost;
                            uint32_t obm = cbuf_bound_mask_[ohw] & hint->mask[ost] & cbuf_is_inline_mask_[ohw];
                            if (obm == 0u) continue;
                            while (obm != 0u) {
                                const uint32_t osl = static_cast<uint32_t>(__builtin_ctz(obm));
                                obm &= obm - 1u;
                                if (bound_cbuf_va_[ohw][osl] == gva) {
                                    uint32_t osz = bound_cbuf_size_[ohw][osl];
                                    if (osz == 0u) osz = 256u;
                                    if (osz > 65536u) osz = 65536u;
                                    const uint32_t oneed = hint->sizes[ost][osl];
                                    if (oneed > 0u && oneed < osz) osz = oneed;
                                    if (osz > cross_max_sz) cross_max_sz = osz;
                                }
                            }
                        }
                    }
                    if (SnapshotGuestCbuf(gva, cross_max_sz, &host_va)) {
                        rec_vmask[st] |= bit;
                        cbuf_host_va_[hw_st][slot] = host_va;
                        cbuf_host_sz_[hw_st][slot] = sz;
                        cbuf_dirty_mask_[hw_st] &= ~bit;
                        StoreCbufFrameCache(gva, host_va, cross_max_sz);
                    } else {
                        all_ok = false;
                    }
                }
            }
            if (rec_cnt < 54u) {
                if (host_va != 0) rec_inline_idx[rec_inline_cnt++] = static_cast<uint8_t>(rec_cnt);
                last_cbuf_slot_idx_[st][slot] = static_cast<uint8_t>(rec_cnt);
                last_cbuf_sizes_[rec_cnt] = {clamped_need, cross_max_sz};
                last_cbuf_entries_[rec_cnt++] = {gva, host_va, sz, static_cast<uint8_t>(st),
                                                 static_cast<uint8_t>(slot), 0u, 0u};
            }
        }
    }
    if (rec_inline_cnt >= 2u) {
        uint64_t seen_bloom = 0ull;
        bool may_dup = false;
        for (uint32_t ii = 0; ii < rec_inline_cnt; ++ii) {
            const uint32_t ci = rec_inline_idx[ii];
            last_cbuf_sizes_[ci].snapshot = last_cbuf_entries_[ci].size;
            const uint64_t g = last_cbuf_entries_[ci].guest_va;
            const uint64_t bit = 1ull << (((g >> 8) ^ (g >> 16)) & 63u);
            if ((seen_bloom & bit) != 0ull) may_dup = true;
            seen_bloom |= bit;
        }
        if (__builtin_expect(may_dup, 0)) {
            for (uint32_t ii = 0; ii < rec_inline_cnt; ++ii) {
                const uint32_t ci = rec_inline_idx[ii];
                uint32_t msz = last_cbuf_entries_[ci].size;
                const uint64_t cgva = last_cbuf_entries_[ci].guest_va;
                for (uint32_t ij = 0; ij < rec_inline_cnt; ++ij) {
                    const auto& ej = last_cbuf_entries_[rec_inline_idx[ij]];
                    if (ej.guest_va == cgva && ej.size > msz) msz = ej.size;
                }
                last_cbuf_sizes_[ci].snapshot = msz;
            }
        }
    }
    emit_cbuf_block(last_cbuf_entries_, rec_cnt, rec_gmask, rec_vmask, rec_hint_mask, all_ok && cbuf_ver_ != 0u);
    if (all_ok && cbuf_ver_ != 0u) {
        last_cbuf_ver_ = cbuf_ver_;
        last_cbuf_vs_ = hk_vs;
        last_cbuf_gs_ = hk_gs;
        last_cbuf_fs_ = fs_va;
        last_cbuf_stages_ = num_cbuf_stages;
        last_cbuf_guest_mask_[0] = rec_gmask[0];
        last_cbuf_guest_mask_[1] = rec_gmask[1];
        last_cbuf_guest_mask_[2] = rec_gmask[2];
        last_cbuf_valid_mask_[0] = rec_vmask[0];
        last_cbuf_valid_mask_[1] = rec_vmask[1];
        last_cbuf_valid_mask_[2] = rec_vmask[2];
        last_cbuf_inline_mask_[0] = rec_inline_mask[0];
        last_cbuf_inline_mask_[1] = rec_inline_mask[1];
        last_cbuf_inline_mask_[2] = rec_inline_mask[2];
        last_cbuf_hint_mask_[0] = rec_hint_mask[0];
        last_cbuf_hint_mask_[1] = rec_hint_mask[1];
        last_cbuf_hint_mask_[2] = rec_hint_mask[2];
        last_cbuf_def_cnt_ = rec_def;
        last_cbuf_count_ = rec_cnt;
        last_inline_count_ = rec_inline_cnt;
        if (last_cbuf_block_ != nullptr && hk_vs != 0ull && rec_cnt <= 24u &&
            emitted_blk_total > 0u && emitted_blk_total <= 27u && rec_def <= 255u) {
            const uint32_t set_idx = static_cast<uint32_t>(
                ((hk_vs >> 8) ^ ((fs_va >> 8) * 31ull) ^ (hk_gs >> 8)) & (kCbufTplSets - 1u));
            const uint32_t sbase = set_idx << 1;
            auto& w0 = cbuf_tpl_cache_[sbase];
            auto& w1 = cbuf_tpl_cache_[sbase + 1u];
            uint32_t way = 0u;
            if (w0.blk != nullptr && w0.frame_epoch == cbuf_frame_epoch_ &&
                w0.vs_va == hk_vs && w0.gs_va == hk_gs && w0.fs_va == fs_va && w0.stages == num_cbuf_stages) {
                way = 0u;
            } else if (w1.blk != nullptr && w1.frame_epoch == cbuf_frame_epoch_ &&
                       w1.vs_va == hk_vs && w1.gs_va == hk_gs && w1.fs_va == fs_va && w1.stages == num_cbuf_stages) {
                way = 1u;
            } else if (w0.blk == nullptr || w0.frame_epoch != cbuf_frame_epoch_) {
                way = 0u;
            } else if (w1.blk == nullptr || w1.frame_epoch != cbuf_frame_epoch_) {
                way = 1u;
            } else {
                way = cbuf_tpl_mru_[set_idx] ^ 1u;
            }
            cbuf_tpl_mru_[set_idx] = static_cast<uint8_t>(way);
            auto& tpl = cbuf_tpl_cache_[sbase + way];
            tpl.frame_epoch = cbuf_frame_epoch_;
            tpl.ver = cbuf_ver_;
            tpl.mesh_task = res.mesh_has_task;
            tpl.vs_va = hk_vs;
            tpl.gs_va = hk_gs;
            tpl.fs_va = fs_va;
            tpl.root_va = root_tables_host_va_;
            tpl.blk = last_cbuf_block_;
            tpl.pass_idx = cur.pass_index;
            tpl.stages = static_cast<uint8_t>(num_cbuf_stages);
            tpl.tex_slot = res.tex_cb_slot;
            tpl.f2i = res.f2i_nan_indefinite;
            tpl.has_root = root_tables_loaded_;
            tpl.def_cnt = static_cast<uint8_t>(rec_def);
            tpl.total_entries = static_cast<uint8_t>(emitted_blk_total);
            for (uint32_t st = 0u; st < 3u; ++st) {
                tpl.hint_mask[st] = rec_hint_mask[st];
                tpl.inline_mask[st] = rec_inline_mask[st];
            }
            const auto* ents = last_cbuf_block_->Entries();
            uint32_t nri = 0u;
            for (uint32_t ei = 0u; ei < emitted_blk_total; ++ei) {
                if (ents[ei].guest_va == 0ull) continue;
                const uint32_t hw_st = (ents[ei].stage == 2u && res.mesh_has_task) ? 3u : ents[ei].stage;
                tpl.raw_bound_sz[nri] = bound_cbuf_size_[hw_st][ents[ei].slot];
                tpl.need_sz[nri] = last_cbuf_sizes_[nri].need;
                tpl.snap_sz[nri] = last_cbuf_sizes_[nri].snapshot;
                ++nri;
            }
        }
    } else {
        last_cbuf_ver_ = 0u;
    }
}

void Stage1FrontEnd::EmitDrawPacket(uint32_t vertex_count, uint32_t instance_count, bool indexed, uint64_t indirect_gva) {
    const uint64_t tp_ed0 = prof_frame_ ? platform::NowNs() : 0ull;
    struct EdProfGuard {
        Stage1FrontEnd* s; uint64_t t0;
        ~EdProfGuard() { if (t0 != 0ull) s->prof_emit_draw_ns_ += platform::NowNs() - t0; }
    } ed_prof{this, tp_ed0};
    if (__builtin_expect(vb_unreg_fold_mask_ != 0, 0)) MarkFoldedUnregVbs();
    InvalidateSubseqFold();
    if (indirect_gva && indexed && pending_indirect_kind_ == 2u && !vertex_count) {
        vertex_count = regs_[kM3dIndexCount];
    }
    if (indirect_gva == 0 && pending_indirect_gva_ != 0) {
        indirect_gva = pending_indirect_gva_;
    }
    const uint32_t re_ovr = regs_[0x651u];
    const uint32_t re_mode = regs_[0x556u];
    if (re_ovr == 2u || (re_ovr == 0u && re_mode == 0u)) {
        return;
    }
    if (draws_.size() >= kDrawCapacity) {
        return;
    }
    channels_[cur_channel_].producer_mask |= kProdGpuSsboWrite;
    wfi_pending_ = false;
    if (__builtin_expect(jit_ctx_.cb_fast_rem != 0u, 0)) jit_ctx_.cb_fast_rem = 0u;
    if (__builtin_expect(channel_rt_stale_, 0)) {
        jit_ctx_.state_dirty_mask &= ~kDirtyRt;
        UpdateActiveRt();
    } else {
        FlushActiveRt();
    }
    if (passes_.empty()) {
        StartNewPass(true, true);
    } else if (passes_.back().draw_count == 0 &&
               (passes_.back().clear_depth_on_load || passes_.back().clear_stencil_on_load) &&
               passes_.back().zeta_layer != static_cast<uint16_t>(regs_[kM3dZetaLayerOffset] & 0xFFFFu)) {
        // Never let a subsequent draw overwrite the target layer of an empty depth/stencil clear pass.
        StartNewPass(false, false);
    }

    PassBatch& cur = passes_.back();
    if (cur.draw_count == 0) {
        uint32_t rtw = 0, rth = 0;
        uint64_t vas[8]{};
        cur.rt_count = ActiveRts(vas, &rtw, &rth);
        std::memcpy(cur.rt_vas, vas, sizeof(vas));
        cur.rt_va = vas[0];
        {
            const uint32_t rtc0 = regs_[kM3dRtControl];
            const uint32_t idx0 = (rtc0 != 0u) ? ((rtc0 >> 4) & 7u) : 0u;
            const uint32_t rbase0 = kM3dRt0AddrHi + idx0 * 0x10u;
            const uint32_t rarr0 = regs_[rbase0 + 6u];
            cur.rt_depth = static_cast<uint16_t>((rarr0 & 0xFFFFu) > 0u ? (rarr0 & 0xFFFFu) : 1u);
            cur.rt_is_volume = (((rarr0 >> 16) & 1u) != 0u) || (((regs_[rbase0 + 5u] >> 16) & 1u) != 0u);
            uint16_t cur_rbl = static_cast<uint16_t>(regs_[rbase0 + 8u] & 0xFFFFu);
            if (((regs_[kM3dRtLayer] >> 16) & 1u) == 0u && cur.rt_depth > 1u) {
                const uint32_t sel_layer = regs_[kM3dRtLayer] & 0xFFFFu;
                const uint32_t clamped = (sel_layer < cur.rt_depth) ? sel_layer : static_cast<uint32_t>(cur.rt_depth - 1u);
                cur_rbl = static_cast<uint16_t>(cur_rbl + clamped);
            }
            cur.rt_base_layer = cur_rbl;
            cur.rt_layer_stride = regs_[rbase0 + 7u] * 4u;
            cur.rt0_fmt = static_cast<uint8_t>(regs_[rbase0 + 4u] & 0xFFu);
            uint8_t srgb_mask = 0u;
            for (uint32_t i = 0; i < cur.rt_count && i < 8u; ++i) {
                const uint32_t ridx = (rtc0 != 0u) ? ((rtc0 >> (4u + i * 3u)) & 7u) : 0u;
                const uint8_t rf = static_cast<uint8_t>(regs_[kM3dRt0AddrHi + ridx * 0x10u + 4u] & 0xFFu);
                cur.rt_fmts[i] = rf;
                if (tegra::IsSrgbRtFormat(rf)) srgb_mask |= static_cast<uint8_t>(1u << i);
            }
            cur.rt_srgb_mask = srgb_mask;
        }
        if (rtw >= 1u && rth >= 1u) {
            cur.width = (rtw <= ParallelRecorder::kMaxRtDimW) ? rtw : ParallelRecorder::kMaxRtDimW;
            cur.height = (rth <= ParallelRecorder::kMaxRtDimH) ? rth : ParallelRecorder::kMaxRtDimH;
        } else {
            float sx = 0.0f, sy = 0.0f;
            std::memcpy(&sx, &regs_[kM3dViewportScaleX], 4);
            std::memcpy(&sy, &regs_[kM3dViewportScaleY], 4);
            if (sx < 0.0f) sx = -sx;
            if (sy < 0.0f) sy = -sy;
            const uint32_t vw = static_cast<uint32_t>(sx * 2.0f + 0.5f);
            const uint32_t vh = static_cast<uint32_t>(sy * 2.0f + 0.5f);
            if (vw >= 16u && vw <= ParallelRecorder::kMaxRtDimW) cur.width = vw;
            if (vh >= 16u && vh <= ParallelRecorder::kMaxRtDimH) cur.height = vh;
        }
        if (current_zeta_va_ != 0 && ((regs_[tegra::kM3dZetaEnable] & 1u) != 0)) {
            cur.zeta_va = current_zeta_va_;
            cur.zeta_fmt = static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu);
            uint32_t zw = 0u, zh = 0u;
            ScaledZetaDims(zw, zh);
            const uint32_t zd_raw = regs_[kM3dZetaDepth];
            const uint32_t zlayers = ((zd_raw >> 16) & 1u) ? 1u : ((zd_raw & 0xFFFFu) > 0u ? (zd_raw & 0xFFFFu) : 1u);
            cur.zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
            cur.zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
            cur.zeta_layers = static_cast<uint16_t>(zlayers <= 8u ? zlayers : 8u);
            cur.zeta_layer = static_cast<uint16_t>(regs_[kM3dZetaLayerOffset] & 0xFFFFu);
            if (cur.rt_va == 0 && zw >= 16u && zh >= 16u) {
                cur.width = cur.zeta_width;
                cur.height = cur.zeta_height;
            }
        } else {
            cur.zeta_va = 0ull;
            cur.zeta_fmt = 0u;
        }
        {
            uint8_t msx = 0u, msy = 0u;
            MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
            for (uint32_t i = 0u; i < cur.rt_count && i < 8u; ++i) {
                const uint64_t rva = (i == 0u && cur.rt_vas[0] == 0ull) ? cur.rt_va : cur.rt_vas[i];
                if (rva < 0x100000ull) continue;
                const bool is_lin = ((cur.rt_linear_mask >> i) & 1u) != 0u;
                RecordMsaaSurface(rva, is_lin ? 0u : msx, is_lin ? 0u : msy);
                const uint64_t span = PassRtSpanBytes(cur);
                const uint64_t end_va = (span > 0ull) ? (rva + span) : rva;
                RecordRecentRtVa(rva, end_va);
            }
            if (cur.zeta_va >= 0x100000ull) {
                const bool z_lin = ((regs_[kM3dZetaTileMode] >> 12) & 1u) != 0u;
                RecordMsaaSurface(cur.zeta_va, z_lin ? 0u : msx, z_lin ? 0u : msy);
                RecordRecentRtVa(cur.zeta_va);
            }
        }
        jit_ctx_.state_dirty_mask |= (kDirtyVp | kDirtySc | kDirtyBlend);
    }
    const bool maxwell_3d = IsMaxwell3D();
    const uint32_t cur_draw_idx = static_cast<uint32_t>(draw_resources_.size());
    draw_resources_.emplace_back();
    DrawResources& res = draw_resources_.back();
    res.vb_snap = nullptr;
    res.tic_pool_va = tic_pool_va_;
    res.tsc_pool_va = tsc_pool_va_;
    res.host_ib_off = UINT64_MAX;
    res.indirect_gpu_va = indirect_gva;
    res.host_indirect_off = UINT64_MAX;
    res.indirect_count_gpu_va = (indirect_gva != 0ull) ? pending_indirect_count_gva_ : 0ull;
    res.host_indirect_count_off = UINT64_MAX;
    res.indirect_max_draws = (indirect_gva != 0ull && pending_indirect_count_gva_ != 0ull && pending_indirect_max_draws_ > 0u)
                                 ? pending_indirect_max_draws_
                                 : 1u;
    res.indirect_stride = (indirect_gva != 0ull && pending_indirect_count_gva_ != 0ull) ? pending_indirect_stride_ : 0u;
    res.indirect_count_in_ssbo = 0u;
    res.indexed_mv = 0u;
    res.vb_vertex_bias = 0;
    res.hle_cb_bank = pending_hle_cb_bank_;
    res.hle_bv_off = pending_hle_bv_off_;
    res.hle_bi_off = pending_hle_bi_off_;
    res.quad_tri_count = 0u;
    res.vb_in_ssbo_mask = 0u;
    res.indexed = indexed;
    res.indirect_in_ssbo = false;
    res.ib_in_ssbo = false;
    res.is_maxwell_sass = maxwell_3d;

    uint64_t vs_va = 0ull, fs_va = 0ull, draw_mesh_va = 0ull, draw_task_va = 0ull;
    if (__builtin_expect((jit_ctx_.state_dirty_mask & kDirtyProg) == 0u && cached_prog_simple_ &&
                         cached_prog_maxwell_ == maxwell_3d, 1)) {
        vs_va = cached_vs_va_;
        fs_va = cached_fs_va_;
        if (__builtin_expect(cached_prog_has_vs_, 1)) inline_ubo_count_ = 0u;
        else FlushInlineUbo();
        res.tex_cb_slot = cached_prog_tex_slot_;
        res.f2i_nan_indefinite = cached_prog_f2i_;
        res.is_mesh_draw = false;
        res.mesh_has_task = false;
        res.mesh = nullptr;
        res.gs_gpu_va = cached_gs_va_;
        res.tess = nullptr;
        res.xfb = nullptr;
    } else {
        auto stage_va = [&](uint32_t st) -> uint64_t {
            const uint32_t base = kM3dPipelineBase + st * 0x10u;
            if (maxwell_3d) {
                return (program_region_va_ >= 0x100000ull)
                           ? (program_region_va_ + static_cast<uint64_t>(regs_[base + 1u]))
                           : 0ull;
            }
            return (static_cast<uint64_t>(regs_[base + 5u] & 0xFFu) << 32) | regs_[base + 6u];
        };
        vs_va = stage_va(1u);
        const bool fs_enabled = (regs_[kM3dPipelineBase + 5 * 0x10] & 1u) != 0u;
        fs_va = fs_enabled ? stage_va(5u) : 0ull;
        const bool has_real_vs = (vs_va >= 0x100000ull && (maxwell_3d || (vs_va & 0xFFFFFFFFull) != 0));
        if (has_real_vs) {
            if (discovered_shaders_.size() < 256u) RecordShaderVa(1u, vs_va);
            inline_ubo_count_ = 0; // Real shaders use bound cbufs, not synthetic DefaultDrawUbo
        } else {
            FlushInlineUbo();
        }
        if (discovered_shaders_.size() < 256u && fs_va >= 0x100000ull && (maxwell_3d || (fs_va & 0xFFFFFFFFull) != 0)) {
            RecordShaderVa(5u, fs_va);
        }
        res.tex_cb_slot = static_cast<uint8_t>(regs_[tegra::kM3dBindlessTexCbSlot] & 0x1Fu);
        res.f2i_nan_indefinite = (regs_[tegra::kM3dShaderControl] >> 2u) & 1u;
    if (__builtin_expect(!maxwell_3d && (regs_[kM3dMeshControl] & 1u) != 0u, 0)) {
        const uint32_t te_base = kM3dPipelineBase + 3u * 0x10u;
        const uint32_t gm_base = kM3dPipelineBase + 4u * 0x10u;
        const bool has_task = (regs_[te_base] & 1u) != 0u;
        const uint64_t te_va = (static_cast<uint64_t>(regs_[te_base + 5] & 0xFFu) << 32) | regs_[te_base + 6];
        const uint64_t gm_va = ((regs_[gm_base] & 1u) != 0u)
                                   ? ((static_cast<uint64_t>(regs_[gm_base + 5] & 0xFFu) << 32) | regs_[gm_base + 6])
                                   : 0ull;
        res.is_mesh_draw = true;
        res.mesh_has_task = has_task && (te_va >= 0x100000ull);
        res.gs_gpu_va = 0ull;
        res.xfb = nullptr;
        res.tess = nullptr;
        res.vb_valid_mask = 0u;
        if (__builtin_expect(res.has_vb_limits, 0)) {
            res.has_vb_limits = false;
            std::memset(res.vb_limit_bytes, 0, sizeof(res.vb_limit_bytes));
        }
        draw_task_va = res.mesh_has_task ? vs_va : 0ull;
        draw_mesh_va = res.mesh_has_task ? te_va : vs_va;
        DrawMeshInfo* mi = draw_arenas_.AllocMesh();
        mi->task_gpu_va = draw_task_va;
        mi->mesh_gpu_va = draw_mesh_va;
        mi->mesh_prim_hdr_va = gm_va;
        mi->mesh_args_gpu_va = 0ull;
        mi->mesh_regs[0] = regs_[kM3dMeshShaderA];
        mi->mesh_regs[1] = regs_[kM3dMeshShaderB];
        mi->mesh_regs[2] = regs_[kM3dMeshInitShader];
        mi->pad_ = 0u;
        res.mesh = mi;
        cur.has_mesh_draws = true;
    } else {
        res.is_mesh_draw = false;
        res.mesh_has_task = false;
        res.mesh = nullptr;
        uint64_t gs_va = 0ull;
        const uint32_t gm_base = kM3dPipelineBase + 4u * 0x10u;
        if (__builtin_expect((regs_[gm_base] & 1u) != 0u, 0)) {
            const uint64_t gm_va = stage_va(4u);
            if (gm_va >= 0x100000ull) {
                gs_va = gm_va;
            }
        }
        res.gs_gpu_va = gs_va;
        res.tess = nullptr;
        const uint32_t tc_base = kM3dPipelineBase + 2u * 0x10u;
        const uint32_t te_base = kM3dPipelineBase + 3u * 0x10u;
        if (__builtin_expect((regs_[tc_base] & 1u) != 0u && (regs_[te_base] & 1u) != 0u, 0)) {
            const uint64_t tc_va = stage_va(2u);
            const uint64_t te_va = stage_va(3u);
            if (tc_va >= 0x100000ull && te_va >= 0x100000ull &&
                (maxwell_3d || ((tc_va & 0xFFFFFFFFull) != 0ull && (te_va & 0xFFFFFFFFull) != 0ull))) {
                if (discovered_shaders_.size() < 256u) {
                    RecordShaderVa(2u, tc_va);
                    RecordShaderVa(3u, te_va);
                }
                DrawTessInfo* ti = draw_arenas_.AllocTess();
                *ti = DrawTessInfo{};
                ti->tcs_gpu_va = tc_va;
                ti->tes_gpu_va = te_va;
                ti->tess_params = regs_[tegra::kM3dTessParams];
                ti->patch_vertices = regs_[tegra::kM3dPatchVertices];
                res.tess = ti;
            }
        }
        res.xfb = nullptr;
        if (__builtin_expect(regs_[kM3dXfbEnable] != 0u, 0)) {
            DrawXfbInfo* xi = draw_arenas_.AllocXfb();
            *xi = DrawXfbInfo{};
            xi->raster_discard = (regs_[kM3dRasterizeEnable] == 0u) ? 1u : 0u;
            uint64_t lh = 0xcbf29ce484222325ull ^ (static_cast<uint64_t>(xi->raster_discard) << 63);
            uint32_t any_layout = 0u;
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t b = kM3dXfbBufBase + i * 8u;
                const uint32_t c = kM3dXfbCtrlBase + i * 4u;
                const uint32_t en = regs_[b + 0u];
                const uint64_t va = (static_cast<uint64_t>(regs_[b + 1u]) << 32) | regs_[b + 2u];
                const uint32_t sz = regs_[b + 3u];
                const uint32_t off = regs_[b + 4u];
                const uint32_t st = regs_[c + 0u];
                const uint32_t vc = regs_[c + 1u];
                const uint32_t str = regs_[c + 2u];
                xi->buf_va[i] = va;
                xi->buf_size[i] = sz;
                xi->buf_start_off[i] = off;
                xi->stream[i] = st;
                xi->varying_count[i] = vc;
                xi->stride[i] = str;
                if (en != 0u && va >= 0x100000ull && sz > 0u && (vc > 0u || str > 0u)) {
                    xi->buf_enable_mask |= (1u << i);
                }
                if (vc > 0u && str > 0u) {
                    any_layout |= (1u << i);
                    lh = (lh ^ st) * 0x100000001b3ull;
                    lh = (lh ^ vc) * 0x100000001b3ull;
                    lh = (lh ^ str) * 0x100000001b3ull;
                    const uint32_t words = ((vc + 3u) / 4u <= 32u) ? ((vc + 3u) / 4u) : 32u;
                    const uint32_t loff = kM3dStreamOutLayout + i * 32u;
                    for (uint32_t w = 0u; w < words; ++w) {
                        const uint32_t lv = regs_[loff + w];
                        xi->layout[i][w] = lv;
                        lh = (lh ^ lv) * 0x100000001b3ull;
                    }
                }
            }
            if (any_layout != 0u) {
                xi->layout_hash = (lh != 0ull) ? lh : 1ull;
                res.xfb = xi;
            }
        }
    }
        if (!res.is_mesh_draw && res.tess == nullptr && res.xfb == nullptr) {
            cached_prog_simple_ = true;
            cached_prog_has_vs_ = has_real_vs;
            cached_prog_maxwell_ = maxwell_3d;
            cached_vs_va_ = vs_va;
            cached_fs_va_ = fs_va;
            cached_gs_va_ = res.gs_gpu_va;
            cached_prog_tex_slot_ = res.tex_cb_slot;
            cached_prog_f2i_ = res.f2i_nan_indefinite;
        } else {
            cached_prog_simple_ = false;
        }
        jit_ctx_.state_dirty_mask &= ~kDirtyProg;
    }
    const uint32_t num_cbuf_stages = (res.mesh_has_task || res.gs_gpu_va != 0) ? 3u : 2u;
    if (prof_frame_ && res.is_mesh_draw) ++prof_mesh_draws_;
    const uint64_t tp_cb0 = prof_frame_ ? platform::NowNs() : 0ull;
    if (__builtin_expect(root_tables_loaded_ && ubo_ring_ != nullptr, 0)) {
        if (root_tables_dirty_ || root_tables_host_va_ == 0ull) {
            if (ubo_ring_->PushCopySlot(cur_ubo_slot_, root_tables_, sizeof(root_tables_), 256, &root_tables_host_va_)) {
                root_tables_dirty_ = false;
            }
        }
    }
    if (__builtin_expect(res.tess != nullptr, 0)) {
        DrawTessInfo* ti = res.tess;
        static constexpr uint32_t kTessHwSt[2] = {4u, 3u}; // [0]=TCS (hw 4), [1]=TES (hw 3)
        for (uint32_t ts = 0u; ts < 2u; ++ts) {
            const uint32_t hw_st = kTessHwSt[ts];
            uint32_t bm = cbuf_bound_mask_[hw_st] & 0x3FFFFu;
            while (bm != 0u) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
                bm &= bm - 1u;
                const uint32_t bit = 1u << sl;
                const uint64_t gva = bound_cbuf_va_[hw_st][sl];
                if (gva < 0x100000ull) continue;
                uint32_t sz = bound_cbuf_size_[hw_st][sl];
                if (sz == 0u) sz = 256u;
                if (sz > 65536u) sz = 65536u;
                ti->cb_guest_mask[ts] |= bit;
                ti->cb_guest_va[ts][sl] = gva;
                ti->cb_size[ts][sl] = sz;
                if (ubo_ring_ != nullptr && gpu_va_fn_ != nullptr) {
                    uint64_t hva = 0ull;
                    if ((cbuf_dirty_mask_[hw_st] & bit) == 0u &&
                        cbuf_host_va_[hw_st][sl] != 0ull && cbuf_host_sz_[hw_st][sl] >= sz) {
                        hva = cbuf_host_va_[hw_st][sl];
                    } else if (LookupCbufFrameCache(gva, sz, &hva)) {
                        cbuf_host_va_[hw_st][sl] = hva;
                        cbuf_host_sz_[hw_st][sl] = sz;
                        cbuf_dirty_mask_[hw_st] &= ~bit;
                    } else if (SnapshotGuestCbuf(gva, sz, &hva)) {
                        cbuf_host_va_[hw_st][sl] = hva;
                        cbuf_host_sz_[hw_st][sl] = sz;
                        cbuf_dirty_mask_[hw_st] &= ~bit;
                        StoreCbufFrameCache(gva, hva, sz);
                    }
                    if (hva != 0ull) {
                        ti->cb_valid_mask[ts] |= bit;
                        ti->cb_host_va[ts][sl] = hva;
                    }
                }
            }
            if (root_tables_loaded_ && root_tables_host_va_ != 0ull &&
                ((ti->cb_guest_mask[ts] | ti->cb_valid_mask[ts]) & (1u << 17)) == 0u) {
                ti->cb_valid_mask[ts] |= (1u << 17);
                ti->cb_host_va[ts][17] = root_tables_host_va_;
                ti->cb_size[ts][17] = static_cast<uint32_t>(sizeof(root_tables_));
            }
        }
    }
    if (__builtin_expect(ubo_ring_ != nullptr && gpu_va_fn_ != nullptr, 1)) {
        const uint64_t hk_vs = res.is_mesh_draw ? (draw_mesh_va | 1ull) : vs_va;
        const uint64_t hk_gs = res.is_mesh_draw ? draw_task_va : res.gs_gpu_va;
        const bool same_prog = (last_cbuf_stages_ == num_cbuf_stages &&
                                hk_vs == last_cbuf_vs_ && hk_gs == last_cbuf_gs_ && fs_va == last_cbuf_fs_);
        bool reused = false;
        const bool same_prog_ctx =
            (cbuf_ver_ != 0u && same_prog && last_cbuf_block_ != nullptr &&
             cur.pass_index == last_cbuf_pass_idx_ &&
             res.tex_cb_slot == last_cbuf_tex_slot_ &&
             res.f2i_nan_indefinite == last_cbuf_f2i_ &&
             root_tables_loaded_ == last_cbuf_has_root_ &&
             root_tables_host_va_ == last_cbuf_root_va_);
        if (__builtin_expect(same_prog_ctx, 1)) {
            const uint32_t d0 = cbuf_dirty_mask_[0] & last_cbuf_guest_mask_[0];
            const uint32_t d1 = cbuf_dirty_mask_[1] & last_cbuf_guest_mask_[1];
            uint32_t d2 = 0u;
            if (__builtin_expect(num_cbuf_stages > 2u, 0)) {
                const uint32_t hw2 = res.mesh_has_task ? 3u : 2u;
                d2 = cbuf_dirty_mask_[hw2] & last_cbuf_guest_mask_[2];
            }
            const uint32_t any_dirty = d0 | d1 | d2;
            if (__builtin_expect(any_dirty == 0u, 1)) {
                if (__builtin_expect(cbuf_ver_ == last_cbuf_ver_, 1)) {
                    res.cbufs = last_cbuf_block_;
                    reused = true;
                } else if (last_cbuf_ver_ != 0u) {
                    bool masks_match = false;
                    if (__builtin_expect(num_cbuf_stages == 2u, 1)) {
                        const uint32_t gm0 = cbuf_bound_mask_[0] & last_cbuf_hint_mask_[0];
                        const uint32_t gm1 = cbuf_bound_mask_[1] & last_cbuf_hint_mask_[1];
                        masks_match = (gm0 == last_cbuf_guest_mask_[0] && gm1 == last_cbuf_guest_mask_[1] &&
                                       (cbuf_is_inline_mask_[0] & gm0) == last_cbuf_inline_mask_[0] &&
                                       (cbuf_is_inline_mask_[1] & gm1) == last_cbuf_inline_mask_[1]);
                    } else {
                        masks_match = true;
                        for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
                            const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                            const uint32_t gm = cbuf_bound_mask_[hw_st] & last_cbuf_hint_mask_[st];
                            if (gm != last_cbuf_guest_mask_[st] ||
                                (cbuf_is_inline_mask_[hw_st] & gm) != last_cbuf_inline_mask_[st]) {
                                masks_match = false;
                                break;
                            }
                        }
                    }
                    if (masks_match) {
                        last_cbuf_ver_ = cbuf_ver_;
                        res.cbufs = last_cbuf_block_;
                        reused = true;
                    }
                }
            } else {
                if (__builtin_expect(cbuf_ver_ == last_cbuf_ver_, 1)) {
                    reused = EmitSameProgDirtyCbufs(res, cur_draw_idx, num_cbuf_stages, d0, d1, d2, false);
                } else if (last_cbuf_ver_ != 0u) {
                    bool masks_match = false;
                    if (__builtin_expect(num_cbuf_stages == 2u, 1)) {
                        const uint32_t gm0 = cbuf_bound_mask_[0] & last_cbuf_hint_mask_[0];
                        const uint32_t gm1 = cbuf_bound_mask_[1] & last_cbuf_hint_mask_[1];
                        masks_match = (gm0 == last_cbuf_guest_mask_[0] && gm1 == last_cbuf_guest_mask_[1] &&
                                       (cbuf_is_inline_mask_[0] & gm0) == last_cbuf_inline_mask_[0] &&
                                       (cbuf_is_inline_mask_[1] & gm1) == last_cbuf_inline_mask_[1]);
                    } else {
                        masks_match = true;
                        for (uint32_t st = 0; st < num_cbuf_stages; ++st) {
                            const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                            const uint32_t gm = cbuf_bound_mask_[hw_st] & last_cbuf_hint_mask_[st];
                            if (gm != last_cbuf_guest_mask_[st] ||
                                (cbuf_is_inline_mask_[hw_st] & gm) != last_cbuf_inline_mask_[st]) {
                                masks_match = false;
                                break;
                            }
                        }
                    }
                    if (masks_match) {
                        reused = EmitSameProgDirtyCbufs(res, cur_draw_idx, num_cbuf_stages, d0, d1, d2, true);
                    }
                }
            }
        }
        if (!reused && !same_prog_ctx && hk_vs != 0ull) {
            auto tpl_hdr_match = [&](const CbufTplSlot& t) -> bool {
                return t.frame_epoch == cbuf_frame_epoch_ && t.blk != nullptr &&
                       t.vs_va == hk_vs && t.gs_va == hk_gs && t.fs_va == fs_va &&
                       t.pass_idx == cur.pass_index && t.stages == num_cbuf_stages &&
                       t.tex_slot == res.tex_cb_slot && t.f2i == res.f2i_nan_indefinite &&
                       t.has_root == root_tables_loaded_ && t.root_va == root_tables_host_va_ &&
                       t.mesh_task == res.mesh_has_task;
            };
            CbufTplSlot* tpl_ptr = nullptr;
            if (last_tpl_hit_ != nullptr && tpl_hdr_match(*last_tpl_hit_)) {
                tpl_ptr = last_tpl_hit_;
            } else {
                const uint32_t set_idx = static_cast<uint32_t>(
                    ((hk_vs >> 8) ^ ((fs_va >> 8) * 31ull) ^ (hk_gs >> 8)) & (kCbufTplSets - 1u));
                const uint32_t sbase = set_idx << 1;
                const uint32_t mru = cbuf_tpl_mru_[set_idx] & 1u;
                if (tpl_hdr_match(cbuf_tpl_cache_[sbase + mru])) {
                    tpl_ptr = &cbuf_tpl_cache_[sbase + mru];
                } else if (tpl_hdr_match(cbuf_tpl_cache_[sbase + (mru ^ 1u)])) {
                    cbuf_tpl_mru_[set_idx] = static_cast<uint8_t>(mru ^ 1u);
                    tpl_ptr = &cbuf_tpl_cache_[sbase + (mru ^ 1u)];
                }
                last_tpl_hit_ = tpl_ptr;
            }
            if (tpl_ptr != nullptr) {
                auto& tpl = *tpl_ptr;
                bool tpl_ok = true;
                uint32_t dirt_mask[3]{};
                uint32_t rebind_mask[3]{};
                uint32_t any_dirt = 0u;
                uint32_t any_rebind = 0u;
                const bool same_ver = (tpl.ver == cbuf_ver_ && cbuf_ver_ != 0u);
                if (same_ver) {
                    for (uint32_t st = 0u; st < num_cbuf_stages; ++st) {
                        const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                        const uint32_t gm = tpl.blk->guest_mask[st];
                        if ((tpl.blk->valid_mask[st] & gm) != tpl.inline_mask[st]) {
                            tpl_ok = false;
                            break;
                        }
                        const uint32_t dm = cbuf_dirty_mask_[hw_st] & gm;
                        dirt_mask[st] = dm;
                        any_dirt |= dm;
                    }
                } else {
                    for (uint32_t st = 0u; st < num_cbuf_stages; ++st) {
                        const uint32_t hw_st = (st == 2u && res.mesh_has_task) ? 3u : st;
                        const uint32_t gm = cbuf_bound_mask_[hw_st] & tpl.hint_mask[st];
                        if (gm != tpl.blk->guest_mask[st] ||
                            (cbuf_is_inline_mask_[hw_st] & gm) != tpl.inline_mask[st] ||
                            (tpl.blk->valid_mask[st] & gm) != tpl.inline_mask[st]) {
                            tpl_ok = false;
                            break;
                        }
                        const uint32_t dm = cbuf_dirty_mask_[hw_st] & gm;
                        dirt_mask[st] = dm;
                        any_dirt |= dm;
                    }
                }
                if (tpl_ok) {
                    const auto* ents = tpl.blk->Entries();
                    const bool check_rebind = !same_ver;
                    const bool check_inline = (tpl.inline_mask[0] | tpl.inline_mask[1] | tpl.inline_mask[2]) != 0u;
                    if (check_rebind || check_inline) {
                        uint32_t nri = 0u;
                        for (uint32_t ei = 0u; ei < tpl.total_entries; ++ei) {
                            const auto& e = ents[ei];
                            if (e.guest_va == 0ull) continue;
                            const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
                            const uint32_t bit = 1u << e.slot;
                            if (check_rebind &&
                                (bound_cbuf_va_[hw_st][e.slot] != e.guest_va ||
                                 bound_cbuf_size_[hw_st][e.slot] != tpl.raw_bound_sz[nri])) {
                                rebind_mask[e.stage] |= bit;
                                any_rebind |= bit;
                            }
                            if ((tpl.inline_mask[e.stage] & bit) != 0u &&
                                (cbuf_host_va_[hw_st][e.slot] != e.host_va ||
                                 cbuf_host_sz_[hw_st][e.slot] != e.size)) {
                                dirt_mask[e.stage] |= bit;
                                any_dirt |= bit;
                            }
                            ++nri;
                        }
                    }
                    if (tpl_ok) {
                        if (__builtin_expect((any_dirt | any_rebind) == 0u, 1)) {
                            if (__builtin_expect(!same_ver && tpl.def_cnt != 0u, 0)) {
                                for (uint32_t ei = 0u; ei < tpl.total_entries; ++ei) {
                                    const auto& e = ents[ei];
                                    if (e.guest_va == 0ull || (tpl.inline_mask[e.stage] & (1u << e.slot)) != 0u) continue;
                                    const uint32_t hw_st = (e.stage == 2u && res.mesh_has_task) ? 3u : e.stage;
                                    if (__builtin_expect(cbuf_tracked_size_[hw_st][e.slot] < e.size, 0)) {
                                        TrackDeferredCbuf(hw_st, e.slot, e.guest_va, e.size);
                                    }
                                }
                            }
                            if (!same_ver) tpl.ver = cbuf_ver_;
                            res.cbufs = tpl.blk;
                            reused = true;
                        } else if (ResolveDrawCbufTplDirty(res, cur_draw_idx, tpl, dirt_mask, rebind_mask)) {
                            reused = true;
                        }
                    }
                }
            }
        }
        if (__builtin_expect(reused, 1)) {
            if (__builtin_expect(prof_frame_ && hk_vs != 0, 0)) {
                if (last_hint_ptr_ != nullptr) ++prof_hint_hits_;
                else ++prof_hint_misses_;
            }
        } else {
            EmitDrawCbufSlow(res, cur, cur_draw_idx, hk_vs, hk_gs, fs_va, num_cbuf_stages, same_prog);
        }
    } else if (__builtin_expect(root_tables_loaded_ && root_tables_host_va_ != 0ull, 0)) {
        EmitDrawCbufSlow(res, cur, cur_draw_idx, 0ull, 0ull, 0ull, num_cbuf_stages, false);
    } else {
        res.cbufs = nullptr;
    }
    if (tp_cb0 != 0ull) prof_emit_cbuf_ns_ += platform::NowNs() - tp_cb0;
    const uint64_t tp_vb0 = tp_ed0 ? platform::NowNs() : 0ull;
    if (++cb_inline_epoch_ == 0u) cb_inline_epoch_ = 1u;
    const uint32_t dirty = jit_ctx_.state_dirty_mask;
    if (!res.is_mesh_draw) {
        bool populated_res_vb = false;
        if ((dirty & (kDirtyVbAddr | kDirtyVtxLayout)) != 0u) {
            if ((dirty & kDirtyVtxLayout) == 0u && ds_cache_.vi_gen != 0u) {
                uint16_t vb_mask = 0u;
                bool stride_changed = false;
                uint32_t em = cached_vb_enabled_mask_;
                while (em != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(em));
                    em &= em - 1u;
                    const uint32_t sb = kM3dVertexStreamBase + s * 4u;
                    const uint64_t va = (static_cast<uint64_t>(regs_[sb + 1] & 0xFFu) << 32) | regs_[sb + 2];
                    uint32_t eff_stride = 0u;
                    if (__builtin_expect(va >= 0x100000ull, 1)) {
                        cached_vb_gpu_va_[s] = va;
                        res.host_vb_off[s] = UINT64_MAX;
                        res.vb_gpu_va[s] = va;
                        eff_stride = cached_vb_raw_stride_[s];
                        vb_mask |= static_cast<uint16_t>(1u << s);
                    } else {
                        cached_vb_gpu_va_[s] = 0ull;
                    }
                    if (__builtin_expect(eff_stride != ds_cache_.vb_stride[s], 0)) {
                        ds_cache_.vb_stride[s] = eff_stride;
                        stride_changed = true;
                    }
                }
                if (__builtin_expect(vb_mask != ds_cache_.vb_enabled_mask, 0)) {
                    ds_cache_.vb_enabled_mask = vb_mask;
                    stride_changed = true;
                }
                cached_vb_valid_mask_ = vb_mask;
                cached_vb_max_s_ = (vb_mask != 0u)
                                       ? static_cast<uint8_t>(32u - static_cast<uint32_t>(__builtin_clz(static_cast<uint32_t>(vb_mask))))
                                       : 0u;
                if (__builtin_expect(stride_changed, 0)) {
                    if (++ds_cache_.vi_gen == 0u) ds_cache_.vi_gen = 1u;
                    ds_state_dirty_ = true;
                }
                jit_ctx_.state_dirty_mask &= ~kDirtyVbAddr;
                populated_res_vb = true;
            } else {
                uint16_t vb_mask = 0u;
                uint16_t en_mask = 0u;
                uint16_t inst_mask = 0u;
                uint32_t new_stride[kMaxVbStreams]{};
                uint32_t new_divisor[kMaxVbStreams];
                for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
                    cached_vb_gpu_va_[s] = 0;
                    const uint32_t sb = kM3dVertexStreamBase + s * 4u;
                    const uint32_t fmt = regs_[sb];
                    const uint32_t raw_st = fmt & 0xFFFu;
                    cached_vb_raw_stride_[s] = raw_st;
                    if ((fmt & (1u << 12)) != 0 || raw_st != 0) {
                        en_mask |= static_cast<uint16_t>(1u << s);
                        const uint64_t va = (static_cast<uint64_t>(regs_[sb + 1] & 0xFFu) << 32) | regs_[sb + 2];
                        if (va >= 0x100000ull) {
                            cached_vb_gpu_va_[s] = va;
                            new_stride[s] = raw_st;
                            vb_mask |= static_cast<uint16_t>(1u << s);
                        }
                    }
                    if (__builtin_expect(regs_[kM3dVertexStreamInstBase + s] != 0u, 0)) {
                        inst_mask |= static_cast<uint16_t>(1u << s);
                        new_divisor[s] = regs_[sb + 3u];
                    } else {
                        new_divisor[s] = 1u;
                    }
                }
                cached_vb_enabled_mask_ = en_mask;
                cached_vb_valid_mask_ = vb_mask;
                cached_vb_max_s_ = (vb_mask != 0u)
                                       ? static_cast<uint8_t>(32u - static_cast<uint32_t>(__builtin_clz(static_cast<uint32_t>(vb_mask))))
                                       : 0u;
                const bool attrib_changed =
                    (ds_cache_.vi_gen == 0u) ||
                    (((dirty & kDirtyVtxAttrib) != 0u) &&
                     std::memcmp(&regs_[kM3dVertexAttribBase], ds_cache_.vtx_attrib_regs, sizeof(ds_cache_.vtx_attrib_regs)) != 0);
                const bool vi_changed =
                    attrib_changed || (inst_mask != ds_cache_.vb_instanced_mask) ||
                    (vb_mask != ds_cache_.vb_enabled_mask) ||
                    (std::memcmp(new_stride, ds_cache_.vb_stride, sizeof(new_stride)) != 0) ||
                    (std::memcmp(new_divisor, ds_cache_.vb_divisor, sizeof(new_divisor)) != 0);
                if (vi_changed) {
                    std::memcpy(ds_cache_.vb_stride, new_stride, sizeof(ds_cache_.vb_stride));
                    std::memcpy(ds_cache_.vb_divisor, new_divisor, sizeof(ds_cache_.vb_divisor));
                    ds_cache_.vb_instanced_mask = inst_mask;
                    ds_cache_.vb_enabled_mask = vb_mask;
                    if (attrib_changed) {
                        std::memcpy(ds_cache_.vtx_attrib_regs, &regs_[kM3dVertexAttribBase], sizeof(ds_cache_.vtx_attrib_regs));
                        ds_cache_.vi_type_key = tegra::PackVtxAttribTypeKey(ds_cache_.vtx_attrib_regs);
                    }
                    if (++ds_cache_.vi_gen == 0u) ds_cache_.vi_gen = 1u;
                    ds_state_dirty_ = true;
                }
                jit_ctx_.state_dirty_mask &= ~(kDirtyVbAddr | kDirtyVtxLayout);
            }
        }
        res.vb_valid_mask = cached_vb_valid_mask_;
        const uint32_t vb_ms = cached_vb_max_s_;
        if (!populated_res_vb) {
            uint32_t vbm = cached_vb_valid_mask_;
            while (vbm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vbm));
                vbm &= vbm - 1u;
                res.host_vb_off[s] = UINT64_MAX;
                res.vb_gpu_va[s] = cached_vb_gpu_va_[s];
            }
        }
        if (__builtin_expect(indirect_gva != 0, 0)) {
            res.has_vb_limits = true;
            std::memset(res.vb_limit_bytes, 0, sizeof(res.vb_limit_bytes));
            for (uint32_t s = 0; s < vb_ms; ++s) {
                const uint64_t va = cached_vb_gpu_va_[s];
                if (va >= 0x100000ull) {
                    const uint64_t vlim = (static_cast<uint64_t>(regs_[0x7C0u + s * 2u] & 0xFFu) << 32) |
                                          regs_[0x7C0u + s * 2u + 1u];
                    if (vlim >= va && (vlim - va + 1ull) <= 64ull * 1024 * 1024) {
                        res.vb_limit_bytes[s] = static_cast<uint32_t>(vlim - va + 1ull);
                    } else if (vlim == 0ull) {
                        const uint64_t vsz =
                            (static_cast<uint64_t>(regs_[kAmpereVbSizeBase + s * 2u] & 0xFFu) << 32) |
                            regs_[kAmpereVbSizeBase + s * 2u + 1u];
                        if (vsz > 0ull && vsz <= 64ull * 1024 * 1024) {
                            res.vb_limit_bytes[s] = static_cast<uint32_t>(vsz);
                        }
                    }
                }
            }
        } else if (__builtin_expect(res.has_vb_limits, 0)) {
            res.has_vb_limits = false;
            std::memset(res.vb_limit_bytes, 0, sizeof(res.vb_limit_bytes));
        }
    }
    const uint64_t tp_st0 = tp_ed0 ? platform::NowNs() : 0ull;
    if (tp_vb0 != 0ull) prof_ed_vb_ns_ += tp_st0 - tp_vb0;
    bool dyn_changed = (ds_cache_.dyn_state_gen == 0u);
    if (__builtin_expect((dirty & (kDirtyCmask | kDirtyVp | kDirtySc | kDirtyBlend | kDirtyStencil | kDirtyRaster)) != 0u, 0)) {
        if ((dirty & kDirtyCmask) != 0u) {
            uint32_t cmask_packed = 0u;
            const bool cmask_common = (regs_[kM3dColorMaskCommon] & 1u) != 0u;
            if (cmask_common) {
                const uint32_t raw = regs_[kM3dColorMask0];
                const uint32_t bits = (raw & 1u) | (((raw >> 4) & 1u) << 1) |
                                      (((raw >> 8) & 1u) << 2) | (((raw >> 12) & 1u) << 3);
                cmask_packed = bits * 0x11111111u;
            } else {
                for (uint32_t r = 0; r < 8u; ++r) {
                    const uint32_t raw = regs_[kM3dColorMask0 + r];
                    const uint32_t bits = (raw & 1u) | (((raw >> 4) & 1u) << 1) |
                                          (((raw >> 8) & 1u) << 2) | (((raw >> 12) & 1u) << 3);
                    cmask_packed |= (bits << (r * 4u));
                }
            }
            if (cmask_packed != ds_cache_.color_mask_packed) {
                ds_cache_.color_mask_packed = cmask_packed;
                ds_state_dirty_ = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtyCmask;
        }

        // Decode real Maxwell3D viewport (0x280..0x286) and scissor (0x380..0x382) ONLY when dirty!
        if ((dirty & kDirtyVp) != 0u) {
            float vx = 0.0f, vy = 0.0f, vw = 0.0f, vh = 0.0f, min_z = 0.0f, max_z = 1.0f;
            bool has_vp = false;
            const uint8_t vp_en = ((regs_[kM3dViewportScaleOffsetEnable] & 1u) != 0u) ? 1u : 0u;
            const bool lower_left = (regs_[kM3dWindowOrigin] & 1u) != 0u;
            const uint32_t clip_x = regs_[kM3dSurfaceClipX] & 0xFFFFu;
            const uint32_t clip_w = (regs_[kM3dSurfaceClipX] >> 16) & 0xFFFFu;
            const uint32_t clip_y = regs_[kM3dSurfaceClipY] & 0xFFFFu;
            const uint32_t clip_h = ((regs_[kM3dSurfaceClipY] >> 16) & 0xFFFFu) != 0u
                                        ? ((regs_[kM3dSurfaceClipY] >> 16) & 0xFFFFu)
                                        : cur.height;
            if (vp_en == 0u) {
                vx = static_cast<float>(clip_x);
                vy = static_cast<float>(clip_y);
                vw = clip_w > 0u ? static_cast<float>(clip_w) : static_cast<float>(cur.width);
                vh = clip_h > 0u ? static_cast<float>(clip_h) : static_cast<float>(cur.height);
                if (lower_left) {
                    vy += vh;
                    vh = -vh;
                }
                has_vp = (vw != 0.0f && vh != 0.0f);
            } else {
                float sx = 0.0f, sy = 0.0f, sz = 0.5f, tx = 0.0f, ty = 0.0f, tz = 0.5f;
                std::memcpy(&sx, &regs_[kM3dViewportScaleX], 4);
                std::memcpy(&sy, &regs_[kM3dViewportScaleY], 4);
                std::memcpy(&sz, &regs_[kM3dViewportScaleZ], 4);
                std::memcpy(&tx, &regs_[kM3dViewportTransX], 4);
                std::memcpy(&ty, &regs_[kM3dViewportTransY], 4);
                std::memcpy(&tz, &regs_[kM3dViewportTransZ], 4);
                if (sx != 0.0f && sy != 0.0f) {
                    vx = tx - sx;
                    vw = sx * 2.0f;
                    vy = ty - sy;
                    vh = sy * 2.0f;
                    const bool y_negate = (((regs_[kM3dViewportSwizzle] >> 4) & 7u) == 3u);
                    if (lower_left) {
                        vy += static_cast<float>(clip_h);
                        vh = -vh;
                    }
                    if (y_negate) {
                        vy += vh;
                        vh = -vh;
                    }
                    const float reduce_z = ((regs_[kM3dDepthMode] & 1u) == 0u) ? 1.0f : 0.0f;
                    min_z = tz - sz * reduce_z;
                    max_z = tz + sz;
                    if (min_z < 0.0f) min_z = 0.0f;
                    if (min_z > 1.0f) min_z = 1.0f;
                    if (max_z < 0.0f) max_z = 0.0f;
                    if (max_z > 1.0f) max_z = 1.0f;
                    has_vp = true;
                }
            }
            if (ds_cache_.vp_x != vx || ds_cache_.vp_y != vy || ds_cache_.vp_w != vw ||
                ds_cache_.vp_h != vh || ds_cache_.vp_min_z != min_z || ds_cache_.vp_max_z != max_z ||
                ds_cache_.has_viewport != has_vp || ds_cache_.vp_transform_enabled != vp_en) {
                ds_cache_.vp_x = vx;
                ds_cache_.vp_y = vy;
                ds_cache_.vp_w = vw;
                ds_cache_.vp_h = vh;
                ds_cache_.vp_min_z = min_z;
                ds_cache_.vp_max_z = max_z;
                ds_cache_.has_viewport = has_vp;
                ds_cache_.vp_transform_enabled = vp_en;
                ds_state_dirty_ = true;
                dyn_changed = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtyVp;
        }

        if ((dirty & kDirtySc) != 0u) {
            bool new_has_sc = false;
            int32_t new_sc_x = 0, new_sc_y = 0;
            uint32_t new_sc_w = 0, new_sc_h = 0;
            if ((regs_[kM3dScissor0Enable] & 1u) != 0u) {
                const bool lower_left = (regs_[kM3dWindowOrigin] & 1u) != 0u;
                const uint32_t clip_h = ((regs_[kM3dSurfaceClipY] >> 16) & 0xFFFFu) != 0u
                                            ? ((regs_[kM3dSurfaceClipY] >> 16) & 0xFFFFu)
                                            : cur.height;
                const int32_t min_x = static_cast<int32_t>(regs_[kM3dScissor0Horiz] & 0xFFFFu);
                const int32_t max_x = static_cast<int32_t>((regs_[kM3dScissor0Horiz] >> 16) & 0xFFFFu);
                const int32_t raw_min_y = static_cast<int32_t>(regs_[kM3dScissor0Vert] & 0xFFFFu);
                const int32_t raw_max_y = static_cast<int32_t>((regs_[kM3dScissor0Vert] >> 16) & 0xFFFFu);
                int32_t min_y = lower_left ? (static_cast<int32_t>(clip_h) - raw_max_y) : raw_min_y;
                int32_t max_y = lower_left ? (static_cast<int32_t>(clip_h) - raw_min_y) : raw_max_y;
                if (min_y < 0) min_y = 0;
                if (max_y < min_y) max_y = min_y;
                new_sc_x = min_x >= 0 ? min_x : 0;
                new_sc_y = min_y;
                new_sc_w = (max_x > new_sc_x) ? static_cast<uint32_t>(max_x - new_sc_x) : 0u;
                new_sc_h = (max_y > min_y) ? static_cast<uint32_t>(max_y - min_y) : 0u;
                new_has_sc = true;
            }
            if (ds_cache_.has_scissor != new_has_sc || ds_cache_.sc_x != new_sc_x ||
                ds_cache_.sc_y != new_sc_y || ds_cache_.sc_w != new_sc_w || ds_cache_.sc_h != new_sc_h) {
                ds_cache_.has_scissor = new_has_sc;
                ds_cache_.sc_x = new_sc_x;
                ds_cache_.sc_y = new_sc_y;
                ds_cache_.sc_w = new_sc_w;
                ds_cache_.sc_h = new_sc_h;
                ds_state_dirty_ = true;
                dyn_changed = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtySc;
        }

        if ((dirty & kDirtyBlend) != 0u) {
            uint32_t new_rt_blend[8]{};
            const bool per_target = (regs_[tegra::kM3dBlendPerTargetEnable] & 1u) != 0u;
            const uint32_t rt_lim = (cur.rt_count >= 1u && cur.rt_count <= 8u) ? cur.rt_count : 1u;
            if (!per_target && (regs_[kM3dBlendEnable0] & 1u) == 0u && rt_lim == 1u) {
                bl_cache_blend_bits_ = 0u;
            } else {
                const uint32_t common_blend =
                    (!per_target && (regs_[kM3dBlendEnable0] & 1u) != 0)
                        ? tegra::PackRtBlend(true, regs_[kM3dBlendBase + 0], regs_[kM3dBlendBase + 1],
                                             regs_[kM3dBlendBase + 2], regs_[kM3dBlendBase + 3],
                                             regs_[kM3dBlendBase + 4], regs_[kM3dBlendBase + 5], regs_[kM3dBlendBase + 7])
                        : 0u;
                for (uint32_t r = 0; r < rt_lim; ++r) {
                    const bool en = (regs_[kM3dBlendEnable0 + r] & 1u) != 0;
                    if (!en) {
                        new_rt_blend[r] = 0u;
                    } else if (per_target) {
                        const uint32_t b = kM3dBlendPerTarget0 + r * 8u;
                        new_rt_blend[r] = tegra::PackRtBlend(true, regs_[b + 0], regs_[b + 1], regs_[b + 2], regs_[b + 3],
                                                             regs_[b + 4], regs_[b + 5], regs_[b + 6]);
                    } else {
                        new_rt_blend[r] = common_blend
                                              ? common_blend
                                              : tegra::PackRtBlend(true, regs_[kM3dBlendBase + 0], regs_[kM3dBlendBase + 1],
                                                                   regs_[kM3dBlendBase + 2], regs_[kM3dBlendBase + 3],
                                                                   regs_[kM3dBlendBase + 4], regs_[kM3dBlendBase + 5],
                                                                   regs_[kM3dBlendBase + 7]);
                    }
                }
                const uint32_t b0 = new_rt_blend[0];
                bl_cache_blend_bits_ = (b0 & 1u)
                                           ? ((((b0 >> 1) & 0xFu) << 12) | (((b0 >> 6) & 0xFu) << 16) |
                                              (((b0 >> 11) & 7u) << 20) | (((b0 >> 14) & 0xFu) << 23) |
                                              (((b0 >> 19) & 0xFu) << 27))
                                           : 0u;
            }
            if (std::memcmp(ds_cache_.rt_blend, new_rt_blend, sizeof(new_rt_blend)) != 0) {
                std::memcpy(ds_cache_.rt_blend, new_rt_blend, sizeof(new_rt_blend));
                ds_state_dirty_ = true;
            }
            if (std::memcmp(ds_cache_.blend_const, &regs_[kM3dBlendColorR], sizeof(ds_cache_.blend_const)) != 0) {
                std::memcpy(ds_cache_.blend_const, &regs_[kM3dBlendColorR], sizeof(ds_cache_.blend_const));
                ds_state_dirty_ = true;
                dyn_changed = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtyBlend;
        }

        if ((dirty & kDirtyStencil) != 0u) {
            const bool zeta_en = (regs_[tegra::kM3dZetaEnable] & 1u) != 0;
            const bool zeta_has_stencil =
                tegra::ZetaFormatHasStencil(static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu));
            const bool stencil_en = zeta_en && zeta_has_stencil && ((regs_[tegra::kM3dStencilEnable] & 1u) != 0);
            const bool stencil_two = (regs_[tegra::kM3dStencilTwoSideEnable] & 1u) != 0;
            const uint32_t geom_clip = (regs_[tegra::kM3dViewportClipControl] >> 11) & 7u;
            const bool depth_clamp_en = (geom_clip != 1u && geom_clip != 3u && geom_clip != 5u);
            const bool alpha_to_cov = (regs_[tegra::kM3dAlphaToCoverage] & 1u) != 0;
            const bool prov_last = (regs_[tegra::kM3dProvokingVertex] & 1u) != 0;
            const uint32_t flags_key = (stencil_en ? 1u : 0u) | (stencil_two ? 2u : 0u) |
                                       (depth_clamp_en ? 4u : 0u) | (alpha_to_cov ? 8u : 0u) |
                                       (prov_last ? 16u : 0u);
            const uint32_t* const fops = &regs_[tegra::kM3dStencilFrontOp];
            const uint32_t* const bops = &regs_[tegra::kM3dStencilBackOp];
            if (!st_cache_raw_valid_ || st_cache_raw_[0] != flags_key ||
                (stencil_en &&
                 (std::memcmp(st_cache_raw_ + 1, fops, 16u) != 0 ||
                  (stencil_two && std::memcmp(st_cache_raw_ + 5, bops, 16u) != 0)))) {
                st_cache_raw_[0] = flags_key;
                if (stencil_en) {
                    std::memcpy(st_cache_raw_ + 1, fops, 16u);
                    if (stencil_two) std::memcpy(st_cache_raw_ + 5, bops, 16u);
                }
                st_cache_raw_valid_ = true;
                const uint32_t ns = tegra::PackStencilAndExtraState(
                    stencil_en, stencil_two, fops, bops, depth_clamp_en, alpha_to_cov, prov_last);
                if (ns != ds_cache_.stencil_state) {
                    ds_cache_.stencil_state = ns;
                    ds_state_dirty_ = true;
                }
            }
            const uint8_t sf_ref = static_cast<uint8_t>(regs_[tegra::kM3dStencilFrontRef] & 0xFFu);
            const uint8_t sf_cmp = static_cast<uint8_t>(regs_[tegra::kM3dStencilFrontFuncMask] & 0xFFu);
            const uint8_t sf_wr = static_cast<uint8_t>(regs_[tegra::kM3dStencilFrontMask] & 0xFFu);
            const uint8_t sb_ref = stencil_two ? static_cast<uint8_t>(regs_[tegra::kM3dStencilBackRef] & 0xFFu) : sf_ref;
            const uint8_t sb_cmp = stencil_two ? static_cast<uint8_t>(regs_[tegra::kM3dStencilBackFuncMask] & 0xFFu) : sf_cmp;
            const uint8_t sb_wr = stencil_two ? static_cast<uint8_t>(regs_[tegra::kM3dStencilBackMask] & 0xFFu) : sf_wr;
            if (ds_cache_.stencil_front_ref != sf_ref || ds_cache_.stencil_front_cmp_mask != sf_cmp ||
                ds_cache_.stencil_front_write_mask != sf_wr || ds_cache_.stencil_back_ref != sb_ref ||
                ds_cache_.stencil_back_cmp_mask != sb_cmp || ds_cache_.stencil_back_write_mask != sb_wr) {
                ds_cache_.stencil_front_ref = sf_ref;
                ds_cache_.stencil_front_cmp_mask = sf_cmp;
                ds_cache_.stencil_front_write_mask = sf_wr;
                ds_cache_.stencil_back_ref = sb_ref;
                ds_cache_.stencil_back_cmp_mask = sb_cmp;
                ds_cache_.stencil_back_write_mask = sb_wr;
                ds_state_dirty_ = true;
                dyn_changed = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtyStencil;
        }

        if ((dirty & kDirtyRaster) != 0u) {
            const bool zeta_en = (regs_[tegra::kM3dZetaEnable] & 1u) != 0;
            const uint32_t vk_cmp = tegra::PackCompareOp(regs_[kM3dDepthTestFunc], 3u);
            uint32_t cull_bits = 0u;
            if ((regs_[kM3dCullFaceEnable] & 1u) != 0) {
                const uint32_t cf = regs_[kM3dCullFace];
                if (cf == 0x0404u) cull_bits = 1u;      // FRONT
                else if (cf == 0x0408u) cull_bits = 3u; // FRONT_AND_BACK
                else cull_bits = 2u;                    // BACK (0x0405 or default)
            }
            const bool flip_y = ((regs_[kM3dWindowOrigin] >> 4) & 1u) != 0u;
            const uint32_t y_negate_bit = (regs_[kM3dWindowOrigin] & 1u);
            uint32_t ff_bit = (regs_[kM3dFrontFace] == 0x0900u) ? 1u : 0u;
            if (flip_y) ff_bit ^= 1u;
            const uint32_t z01_bit = (regs_[kM3dDepthMode] & 1u);
            static bool s_logged_z01 = false;
            if (z01_bit != 0 && !s_logged_z01) {
                s_logged_z01 = true;
                platform::Log("stage1: guest set Maxwell3D depth_mode = ZeroToOne (0x35F=1)");
            }
            raster_cache_flags_ = ((zeta_en && (regs_[kM3dDepthTestEnable] & 1u)) ? (1u << 1) : 0u) |
                                  ((zeta_en && (regs_[kM3dDepthWriteEnable] & 1u)) ? (1u << 2) : 0u) |
                                  ((regs_[kM3dBlendEnable0] & 1u) << 3) |
                                  ((vk_cmp & 7u) << 4) |
                                  (cull_bits << 7) |
                                  (ff_bit << 9) |
                                  (z01_bit << 10) |
                                  (y_negate_bit << 31);
            raster_cache_po_mask_ = static_cast<uint8_t>(
                ((regs_[tegra::kM3dPolygonOffsetPointEnable] & 1u) << 0) |
                ((regs_[tegra::kM3dPolygonOffsetLineEnable] & 1u) << 1) |
                ((regs_[tegra::kM3dPolygonOffsetFillEnable] & 1u) << 2));
            float new_ps = 0.0f, db_units = 0.0f, db_slope = 0.0f, db_clamp = 0.0f;
            std::memcpy(&new_ps, &regs_[kM3dPointSize], sizeof(float));
            std::memcpy(&db_units, &regs_[kM3dDepthBias], 4);
            std::memcpy(&db_slope, &regs_[kM3dSlopeScaleDepthBias], 4);
            std::memcpy(&db_clamp, &regs_[tegra::kM3dDepthBiasClamp], 4);
            const float new_dbc = db_units * 0.5f;
            if (ds_cache_.point_size != new_ps || ds_cache_.depth_bias_const != new_dbc ||
                ds_cache_.depth_bias_clamp != db_clamp || ds_cache_.depth_bias_slope != db_slope) {
                ds_cache_.point_size = new_ps;
                ds_cache_.depth_bias_const = new_dbc;
                ds_cache_.depth_bias_clamp = db_clamp;
                ds_cache_.depth_bias_slope = db_slope;
                ds_state_dirty_ = true;
                dyn_changed = true;
            }
            jit_ctx_.state_dirty_mask &= ~kDirtyRaster;
        }
    }

    if (dyn_changed) {
        if (++ds_cache_.dyn_state_gen == 0u) ds_cache_.dyn_state_gen = 1u;
        ds_state_dirty_ = true;
    }
    if (__builtin_expect(res.is_mesh_draw != last_state_was_mesh_, 0)) {
        last_state_was_mesh_ = res.is_mesh_draw;
        ds_state_dirty_ = true;
    }
    if (__builtin_expect(ds_state_dirty_ || cur_draw_state_ == nullptr, 0)) {
        DrawRenderState* st = draw_arenas_.AllocState();
        *st = ds_cache_;
        if (__builtin_expect(res.is_mesh_draw, 0)) {
            st->vb_instanced_mask = 0u;
            st->vi_type_key = 0ull;
            st->vi_gen = 0u;
        }
        cur_draw_state_ = st;
        ds_state_dirty_ = false;
    }
    res.state = cur_draw_state_;

    if (indexed) {
        const uint64_t ib_va = (static_cast<uint64_t>(regs_[kM3dIndexAddrHi] & 0xFFu) << 32) | regs_[kM3dIndexAddrLo];
        res.ib_gpu_va = ib_va;
        res.ib_format = regs_[kM3dIndexFormat] & 3u;
        res.ib_first = (indirect_gva != 0 && vertex_count == 0u) ? 0u : regs_[kM3dIndexFirst];
        int32_t bv = (indirect_gva != 0 && vertex_count == 0u) ? 0 : static_cast<int32_t>(regs_[kM3dGlobalBaseVertex]);
        if (indirect_gva != 0 && bv == 0 && pending_indirect_bv_hint_ > 0) {
            bv = pending_indirect_bv_hint_;
        }
        res.base_vertex = bv;
        uint32_t ilim_bytes = 0u;
        if (indirect_gva != 0 && ib_va != 0) {
            const uint64_t ilim = (static_cast<uint64_t>(regs_[0x5F4u] & 0xFFu) << 32) | regs_[0x5F5u];
            if (ilim >= ib_va && (ilim - ib_va + 1ull) <= 64ull * 1024 * 1024) {
                ilim_bytes = static_cast<uint32_t>(ilim - ib_va + 1ull);
            } else if (ilim == 0ull) {
                const uint64_t isz =
                    (static_cast<uint64_t>(regs_[kAmpereIbSizeHi] & 0xFFu) << 32) | regs_[kAmpereIbSizeLo];
                if (isz > 0ull && isz <= 64ull * 1024 * 1024) {
                    ilim_bytes = static_cast<uint32_t>(isz);
                }
            }
        }
        res.ib_limit_bytes = ilim_bytes;
    } else {
        res.ib_gpu_va = 0ull;
        res.ib_format = 1u;
        res.ib_first = 0u;
        res.base_vertex = 0;
        res.ib_limit_bytes = 0u;
    }

    const uint32_t cur_pkt_idx = static_cast<uint32_t>(draws_.size());
    draws_.emplace_back();
    DrawPacket& pkt = draws_.back();
    pkt.pass_index = cur.pass_index;
    pkt.pipeline_id = 0;
    pkt.vertex_count = (vertex_count > 0 || indirect_gva != 0) ? vertex_count : 3;
    pkt.instance_count = instance_count > 0 ? instance_count : 1;
    pkt.first_vertex = indexed ? regs_[kM3dIndexFirst] : regs_[kM3dVertexFirst];
    pkt.first_instance = regs_[kM3dGlobalBaseInstance] + jit_ctx_.cur_instance_idx;
    pkt.descriptor_offset = static_cast<uint32_t>(cur_pkt_idx * desc_stride_);
    pkt.ubo_size = last_ubo_size_;
    pkt.ubo_gpu_va = last_ubo_gpu_va_;
    pkt.vs_gpu_va = vs_va;
    pkt.fs_gpu_va = fs_va;
    pkt.topology = regs_[kM3dDrawBegin] & 0xFu;

    // The same VA can acquire a different limit, divisor or first vertex
    // without a stream-address write. Use the completed packet for both filters.
    vb_unreg_fold_mask_ = 0;
    if (!res.is_mesh_draw) {
        for (uint32_t vm = res.vb_valid_mask; vm; vm &= vm - 1) {
            const unsigned s = __builtin_ctz(vm);
            MarkUnregVb(res.vb_gpu_va[s], DrawVbSpan(res, pkt, s).bytes);
        }
        if (indexed) MarkUnregVb(res.ib_gpu_va, DrawIbBytes(res, pkt));
        if (!indirect_gva) {
            vb_unreg_fold_mask_ = res.vb_valid_mask & res.State().vb_instanced_mask;
            vb_unreg_instances_ = pkt.instance_count;
        }
    }

    const uint32_t po_cls = tegra::PolygonOffsetClassForTopology(pkt.topology);
    const uint32_t dbias_bit = (raster_cache_po_mask_ >> po_cls) & 1u;
    pkt.draw_flags = (indexed ? 1u : 0u) | raster_cache_flags_ | (dbias_bit << 11) | bl_cache_blend_bits_;
    if (__builtin_expect(zpass_enabled_ || (!zpass_ever_set_ && zpass_cleared_this_frame_), 0)) {
        if (zpass_seg_start_ == UINT32_MAX) {
            zpass_seg_start_ = cur_pkt_idx;
        }
    }
    if (tp_st0 != 0ull) prof_ed_state_ns_ += platform::NowNs() - tp_st0;
    ++cur.draw_count;
    MarkComputeBarrier(6u);
    if (__builtin_expect(last_fold_vb_count_ != 0u, 0)) ExpandFoldedInstancedVbRanges();
    if (__builtin_expect(indirect_gva == 0ull && pkt.vertex_count > 0u && pkt.vertex_count <= 1048576u, 1)) {
        jit_ctx_.subseq_fold_ptr = &pkt.instance_count;
        jit_ctx_.subseq_fold_vcnt = pkt.vertex_count;
        jit_ctx_.subseq_fold_indexed = indexed ? 1u : 0u;
        last_fold_vb_count_ = 0u;
    }
    // Subsequent instances can extend the newest packet. Publish only the
    // preceding full batches, backed by fixed-capacity storage until retirement.
    const uint32_t stable = cur_pkt_idx;
    if ((stable % kBatchDraws) == 0 && stable >= kBatchDraws && draw_prefix_fn_) {
        draw_prefix_fn_({draws_.data(), draw_resources_.data(), stable, passes_.data(),
                         static_cast<uint32_t>(passes_.size())}, draw_prefix_user_);
    }
}

[[gnu::noinline]] void Stage1FrontEnd::ProbeDirectDrawParamMacro(uint32_t slot, uint32_t method,
                                                                  const uint32_t* params,
                                                                  size_t param_count) {
    if (slot >= 256u || !mme64_.HasMacro(slot)) {
        if (slot < 256u) mme_direct_dp_kind_[slot] = 2u;
        return;
    }
    if (param_count == 5u) {
        struct Ib5Probe {
            const Stage1FrontEnd* self;
            bool unexpected_method;
            uint32_t draw_count;
            uint32_t draw_begin_val;
            uint32_t ib_hi_val;
            uint32_t ib_lo_val;
            uint32_t ib_fmt_val;
            uint32_t first_val;
            uint32_t icnt_val;
            bool wrote_first;
        };
        auto run5 = [&](uint32_t topo, uint32_t hi, uint32_t lo, uint32_t fmt, uint32_t icnt, Ib5Probe* out) {
            *out = Ib5Probe{};
            out->self = this;
            const uint32_t p[5] = {topo, hi, lo, fmt, icnt};
            auto p_read = [](uint32_t m, void* u) -> uint32_t {
                const auto* pc = static_cast<const Ib5Probe*>(u);
                return m < kNumRegs ? pc->self->regs_[m] : 0u;
            };
            auto p_emit = [](uint32_t m, uint32_t v, void* u) {
                auto* pc = static_cast<Ib5Probe*>(u);
                if (m == kM3dDrawBegin) pc->draw_begin_val = v;
                else if (m == kM3dIndexAddrHi) pc->ib_hi_val = v;
                else if (m == kM3dIndexAddrLo) pc->ib_lo_val = v;
                else if (m == kM3dIndexFormat) pc->ib_fmt_val = v;
                else if (m == kM3dIndexFirst) { pc->first_val = v; pc->wrote_first = true; }
                else if (m == kM3dIndexCount) pc->icnt_val = v;
                else if (m == kM3dDrawEnd) ++pc->draw_count;
                else pc->unexpected_method = true;
            };
            uint32_t probe_regs[kNumRegs];
            std::memcpy(probe_regs, regs_, kNumRegs * sizeof(uint32_t));
            mme64_.Execute(slot, p, 5u, p_read, p_emit, out, probe_regs, method_needs_action_, kNumRegs);
        };
        const uint32_t t0 = (params[0] & 0xFu) ? (params[0] & 0xFu) : 4u;
        Ib5Probe a{}, b{};
        run5(t0, 0x11u, 0x22220000u, 1u, 12u, &a);
        run5(t0, 0x22u, 0x33330000u, 2u, 24u, &b);
        if (!a.unexpected_method && !b.unexpected_method &&
            a.draw_count == 1u && b.draw_count == 1u &&
            a.draw_begin_val == t0 && b.draw_begin_val == t0 &&
            a.ib_hi_val == 0x11u && b.ib_hi_val == 0x22u &&
            a.ib_lo_val == 0x22220000u && b.ib_lo_val == 0x33330000u &&
            a.ib_fmt_val == 1u && b.ib_fmt_val == 2u &&
            a.wrote_first && b.wrote_first && a.first_val == 0u && b.first_val == 0u &&
            a.icnt_val == 12u && b.icnt_val == 24u) {
            mme_direct_dp_kind_[slot] = 4u;
            mme_direct_dp_fast_[slot] = 1u;
            platform::Log("stage1: MME64 direct 5-param indexed+IB draw macro slot=%u (m=0x%03x) fast=1",
                          slot, method);
            return;
        }
        mme_direct_dp_kind_[slot] = 2u;
        return;
    }
    struct DirProbe {
        const Stage1FrontEnd* self;
        uint32_t cb_pos0;
        uint32_t cb_pos;
        bool wrote_cb_pos;
        bool wrote_cb_addr;
        bool wrote_draw;
        bool wrote_icnt;
        bool wrote_446;
        bool unexpected_method;
        uint32_t first_val;
        uint32_t bv_reg_val;
        uint32_t bi_reg_val;
        uint32_t bv_final;
        uint32_t bi_final;
        uint32_t reg446_final;
        uint32_t draw_count;
        uint32_t draw_begin_n;
        uint32_t draw_begin_vals[4];
        uint32_t icnt_n;
        uint32_t icnt_vals[4];
        uint32_t cb_before_n;
        uint32_t cb_after_n;
        uint32_t cb_before_pos[4];
        uint32_t cb_before_val[4];
        uint32_t cb_after_pos[4];
        uint32_t cb_after_val[4];
    };
    auto run_probe = [&](uint32_t topo, uint32_t icnt, uint32_t inst, uint32_t first_idx,
                         uint32_t bv_val, uint32_t bi_val, DirProbe* out) {
        *out = DirProbe{};
        out->self = this;
        out->cb_pos0 = regs_[kM3dCbPos];
        out->cb_pos = regs_[kM3dCbPos];
        out->bv_final = UINT32_MAX;
        out->bi_final = UINT32_MAX;
        out->reg446_final = 0u;
        const uint32_t p[6] = {topo, icnt, inst, first_idx, bv_val, bi_val};
        auto p_read = [](uint32_t m, void* u) -> uint32_t {
            const auto* pc = static_cast<const DirProbe*>(u);
            return m < kNumRegs ? pc->self->regs_[m] : 0u;
        };
        auto p_emit = [](uint32_t m, uint32_t v, void* u) {
            auto* pc = static_cast<DirProbe*>(u);
            if (m == kM3dCbAddrHi || m == kM3dCbAddrLo) {
                pc->wrote_cb_addr = true;
                pc->unexpected_method = true;
            } else if (m == kM3dCbPos) {
                pc->cb_pos = v;
                pc->wrote_cb_pos = true;
            } else if (m >= kM3dCbDataFirst && m <= kM3dCbDataLast) {
                if (!pc->wrote_draw) {
                    if (pc->cb_before_n < 4u) {
                        pc->cb_before_pos[pc->cb_before_n] = pc->cb_pos;
                        pc->cb_before_val[pc->cb_before_n] = v;
                    }
                    ++pc->cb_before_n;
                } else {
                    if (pc->cb_after_n < 4u) {
                        pc->cb_after_pos[pc->cb_after_n] = pc->cb_pos;
                        pc->cb_after_val[pc->cb_after_n] = v;
                    }
                    ++pc->cb_after_n;
                }
                pc->cb_pos += 4u;
            } else if (m == kM3dIndexFirst) {
                pc->first_val = v;
            } else if (m == 0x446u) {
                pc->wrote_446 = true;
                pc->reg446_final = v;
            } else if (m == kM3dGlobalBaseVertex) {
                if (!pc->wrote_draw) pc->bv_reg_val = v;
                pc->bv_final = v;
            } else if (m == kM3dGlobalBaseInstance) {
                if (!pc->wrote_draw) pc->bi_reg_val = v;
                pc->bi_final = v;
            } else if (m == kM3dDrawBegin) {
                if (pc->draw_begin_n < 4u) pc->draw_begin_vals[pc->draw_begin_n] = v;
                ++pc->draw_begin_n;
            } else if (m == kM3dIndexCount) {
                pc->wrote_icnt = true;
                if (pc->icnt_n < 4u) pc->icnt_vals[pc->icnt_n] = v;
                ++pc->icnt_n;
            } else if (m == kM3dDrawEnd) {
                pc->wrote_draw = true;
                ++pc->draw_count;
            } else {
                pc->unexpected_method = true;
                if (m == kAmpereDrawIndexCount ||
                    m == kM3dIndex32First || m == kM3dIndex16First || m == kM3dIndex8First) {
                    pc->wrote_icnt = true;
                    pc->wrote_draw = true;
                    ++pc->draw_count;
                }
            }
        };
        uint32_t probe_regs[kNumRegs];
        std::memcpy(probe_regs, regs_, kNumRegs * sizeof(uint32_t));
        mme64_.Execute(slot, p, 6u, p_read, p_emit, out, probe_regs, method_needs_action_, kNumRegs);
    };
    const uint32_t probe_topo = (params[0] & 0xFu) ? (params[0] & 0xFu) : 4u;
    DirProbe p1{}, p2{}, p0{}, p3{};
    run_probe(probe_topo, 3u, 1u, 0x3333u, 0x4444u, 0x5555u, &p1);
    run_probe(probe_topo, 7u, 1u, 0x3335u, 0x6666u, 0x7777u, &p2);
    run_probe(probe_topo, 3u, 0u, 0x3333u, 0x4444u, 0x5555u, &p0);
    run_probe(probe_topo, 3u, 2u, 0x3333u, 0x4444u, 0x5555u, &p3);
    const bool fast_contract_ok =
        !p1.unexpected_method && !p2.unexpected_method && !p0.unexpected_method && !p3.unexpected_method &&
        p1.draw_count == 1u && p2.draw_count == 1u && p0.draw_count == 0u && p3.draw_count == 2u &&
        p1.first_val == 0x3333u && p2.first_val == 0x3335u &&
        p1.icnt_n == 1u && p1.icnt_vals[0] == 3u &&
        p2.icnt_n == 1u && p2.icnt_vals[0] == 7u &&
        p3.icnt_n == 2u && p3.icnt_vals[0] == 3u && p3.icnt_vals[1] == 3u &&
        p1.draw_begin_n == 1u && p1.draw_begin_vals[0] == probe_topo &&
        p3.draw_begin_n == 2u && p3.draw_begin_vals[0] == probe_topo &&
        p3.draw_begin_vals[1] == (probe_topo | (1u << 26)) &&
        p1.bv_reg_val == 0x4444u && p2.bv_reg_val == 0x6666u &&
        p1.bi_reg_val == 0x5555u && p2.bi_reg_val == 0x7777u &&
        p1.bv_final == 0u && p1.bi_final == 0u && p2.bv_final == 0u && p2.bi_final == 0u &&
        (!p1.wrote_446 || (p1.reg446_final == 0u && p2.reg446_final == 0u));
    const bool ok_hle =
        !p1.wrote_cb_addr && !p2.wrote_cb_addr &&
        p1.wrote_draw && p1.wrote_icnt && p2.wrote_draw && p2.wrote_icnt &&
        p1.bv_reg_val == 0x4444u && p2.bv_reg_val == 0x6666u &&
        p1.bi_reg_val == 0x5555u && p2.bi_reg_val == 0x7777u &&
        p1.cb_before_n == 2u && p2.cb_before_n == 2u &&
        p1.cb_after_n == 2u && p2.cb_after_n == 2u &&
        p1.cb_before_pos[0] == p2.cb_before_pos[0] && p1.cb_before_pos[1] == p2.cb_before_pos[1] &&
        p1.cb_before_pos[0] == p1.cb_after_pos[0] && p1.cb_before_pos[1] == p1.cb_after_pos[1] &&
        p1.cb_after_val[0] == 0u && p1.cb_after_val[1] == 0u &&
        p2.cb_after_val[0] == 0u && p2.cb_after_val[1] == 0u &&
        ((p1.cb_before_val[0] == 0x4444u && p2.cb_before_val[0] == 0x6666u &&
          p1.cb_before_val[1] == 0x5555u && p2.cb_before_val[1] == 0x7777u) ||
         (p1.cb_before_val[0] == 0x5555u && p2.cb_before_val[0] == 0x7777u &&
          p1.cb_before_val[1] == 0x4444u && p2.cb_before_val[1] == 0x6666u));
    if (ok_hle) {
        const uint32_t bv_abs = (p1.cb_before_val[0] == 0x4444u) ? p1.cb_before_pos[0] : p1.cb_before_pos[1];
        const uint32_t bi_abs = (p1.cb_before_val[0] == 0x4444u) ? p1.cb_before_pos[1] : p1.cb_before_pos[0];
        const int32_t bv_enc = p1.wrote_cb_pos ? static_cast<int32_t>(bv_abs)
                                               : static_cast<int32_t>(bv_abs - p1.cb_pos0);
        const int32_t bi_enc = p1.wrote_cb_pos ? static_cast<int32_t>(bi_abs)
                                               : static_cast<int32_t>(bi_abs - p1.cb_pos0);
        if (bv_enc >= 0 && bv_enc < 32768 && bi_enc >= 0 && bi_enc < 32768) {
            mme_direct_dp_kind_[slot] = 1u;
            mme_direct_dp_abs_[slot] = p1.wrote_cb_pos ? 1u : 0u;
            mme_direct_dp_bv_off_[slot] = static_cast<int16_t>(bv_enc);
            mme_direct_dp_bi_off_[slot] = static_cast<int16_t>(bi_enc);
            if (fast_contract_ok && p1.wrote_cb_pos && p1.cb_pos < 65536u &&
                p1.cb_pos == p2.cb_pos && p3.cb_before_n == 2u && p3.cb_after_n == 2u) {
                mme_direct_dp_fast_[slot] = 1u;
                mme_direct_dp_wrote_446_[slot] = p1.wrote_446 ? 1u : 0u;
                mme_direct_dp_final_cb_pos_[slot] = static_cast<uint16_t>(p1.cb_pos);
            }
            platform::Log("stage1: MME64 direct HLE draw-param macro slot=%u (m=0x%03x) abs=%u bv=0x%x bi=0x%x fast=%u",
                          slot, method, p1.wrote_cb_pos ? 1u : 0u, bv_enc, bi_enc, mme_direct_dp_fast_[slot]);
            return;
        }
    }
    if (fast_contract_ok && !p1.wrote_cb_pos && !p2.wrote_cb_pos &&
        p1.cb_before_n == 0u && p2.cb_before_n == 0u &&
        p1.cb_after_n == 0u && p2.cb_after_n == 0u &&
        p3.cb_before_n == 0u && p3.cb_after_n == 0u) {
        mme_direct_dp_kind_[slot] = 3u;
        mme_direct_dp_fast_[slot] = 1u;
        mme_direct_dp_wrote_446_[slot] = p1.wrote_446 ? 1u : 0u;
        platform::Log("stage1: MME64 direct plain indexed draw macro slot=%u (m=0x%03x) fast=1",
                      slot, method);
        return;
    }
    mme_direct_dp_kind_[slot] = 2u;
}




[[gnu::noinline]] bool Stage1FrontEnd::TryExecSplit3dMacro(
    uint32_t method, const uint32_t* p0, uint32_t p0_cnt, const uint32_t* p1, uint32_t k) {
    const uint32_t total = p0_cnt + k;
    if (total > 36u) return false;
    uint32_t comb[36];
    std::memcpy(comb, p0, p0_cnt * sizeof(uint32_t));
    std::memcpy(comb + p0_cnt, p1, k * sizeof(uint32_t));
    return TryExec3dMacroFast(method, comb, total);
}

[[gnu::noinline]] void Stage1FrontEnd::FlushPendingMacro() {
    if (pending_macro_method_ == 0) return;
    const uint32_t m = pending_macro_method_;
    const uint32_t sc = pending_macro_subch_;
    const uint32_t n = pending_macro_count_;
    pending_macro_method_ = 0;
    pending_macro_count_ = 0;
    if (__builtin_expect(!pending_macro_has_gva_, 1)) {
        if (sc == 0u && TryExec3dMacroFast(m, pending_macro_buf_, n)) return;
        ExecuteMacroCall(m, pending_macro_buf_, n, sc, 0ull, false, 0ull, false, 0ull, false, 0ull, false);
        return;
    }
    const uint64_t p0_gva = pending_macro_p0_gva_;
    const bool p0_ind = pending_macro_p0_indirect_;
    const uint64_t p1_gva = pending_macro_p1_gva_;
    const bool p1_ind = pending_macro_p1_indirect_;
    const uint64_t p4_gva = pending_macro_p4_gva_;
    const bool p4_ind = pending_macro_p4_indirect_;
    const uint64_t p5_gva = pending_macro_p5_gva_;
    const bool p5_ind = pending_macro_p5_indirect_;
    pending_macro_p0_gva_ = 0;
    pending_macro_p1_gva_ = 0;
    pending_macro_p4_gva_ = 0;
    pending_macro_p5_gva_ = 0;
    pending_macro_p0_indirect_ = false;
    pending_macro_p1_indirect_ = false;
    pending_macro_p4_indirect_ = false;
    pending_macro_p5_indirect_ = false;
    pending_macro_has_gva_ = false;
    ExecuteMacroCall(m, pending_macro_buf_, n, sc, p0_gva, p0_ind, p1_gva, p1_ind, p4_gva, p4_ind, p5_gva, p5_ind);
}


} // namespace mariachii::gpu
