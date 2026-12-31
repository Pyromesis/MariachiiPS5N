// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/frame_limits.h"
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


void Stage1FrontEnd::MarkFoldedUnregVbs() {
    // The JIT can extend the newest packet in place without calling Stage 1.
    // Refresh its span before both a DMA lookup and the next packet.
    const auto& pkt = draws_.back();
    if (pkt.instance_count == vb_unreg_instances_) return;
    vb_unreg_instances_ = pkt.instance_count;
    const auto& res = draw_resources_.back();
    for (uint32_t m = vb_unreg_fold_mask_; m; m &= m - 1) {
        const unsigned s = __builtin_ctz(m);
        MarkUnregVb(s, res.vb_gpu_va[s], DrawVbSpan(res, pkt, s).bytes);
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


} // namespace mariachii::gpu
