// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/attachment_plan.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/descriptor_plan.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include "platform/memory_account.h"
#include "gpu/tegra_swizzle.h"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

namespace mariachii::gpu {

bool ParallelRecorder::Has2DArrayPromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                                 uint32_t depth, const uint32_t tic[8],
                                                 VkFormat want_vk_fmt, uint32_t tic_fmt, bool srgb) const {
    const uint32_t nmip_a = ((tic[3] >> 28) & 0xFu) + 1u;
    if (want_vk_fmt == VK_FORMAT_UNDEFINED || nmip_a > 8u) return false;
    const uint32_t bpp_a = SurfaceFormatBpp(want_vk_fmt);
    if (bpp_a == 0u) return true;
    const uint32_t bh_a = 1u << ((tic[3] >> 3) & 7u);
    const uint32_t tws_a = (tic[3] >> 10) & 7u;
    TegraMipLevelInfo tmi_a[16]{};
    size_t tic_stride_a = 0u;
    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_a, bh_a, 1u, tws_a, nmip_a, false, tmi_a, &tic_stride_a);
    if (tic_stride_a == 0u) return false;

    const auto& entries = image_registry_.Entries();
    if (entries.empty()) return false;
    const uint64_t stride = static_cast<uint64_t>(tic_stride_a);
    const uint64_t cand_end = tex_gva + static_cast<uint64_t>(depth) * stride;
    size_t lo = 0u, hi = entries.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (entries[mid].gpu_va < tex_gva) lo = mid + 1u;
        else hi = mid;
    }

    auto match_slice = [&](uint64_t rva, uint32_t rw, uint32_t rh, uint32_t* out_lyr, uint32_t* out_mip) -> bool {
        if (rva < tex_gva) return false;
        const uint64_t rel = rva - tex_gva;
        const uint64_t lyr = rel / stride;
        if (lyr >= depth) return false;
        const uint64_t in_layer = rel % stride;
        for (uint32_t m = 0u; m < nmip_a; ++m) {
            const uint64_t moff = (m == 0u) ? 0ull : static_cast<uint64_t>(tmi_a[m].src_offset);
            if (in_layer != moff) continue;
            const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
            const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
            if (GobPaddedDimScore(rw, rh, mw, mh, bpp_a) < 256u) {
                *out_lyr = static_cast<uint32_t>(lyr);
                *out_mip = m;
                return true;
            }
        }
        return false;
    };

    uint64_t hit_lo = 0ull, hit_hi = 0ull;
    auto mark_hit = [&](uint32_t ml) -> int {
        if (ml < 64u) hit_lo |= (1ull << ml);
        else if (ml < 128u) hit_hi |= (1ull << (ml - 64u));
        return __builtin_popcountll(hit_lo) + __builtin_popcountll(hit_hi);
    };

    for (size_t idx = lo; idx < entries.size(); ++idx) {
        const auto& e = entries[idx];
        if (e.gpu_va >= cand_end) break;
        if (e.kind == SurfaceKind::Rt) {
            if (e.slot == 0u) continue;
            if (!SurfaceFmtCompatible(e.vk_fmt, (e.flags & ImageRegistry::kFlagIsSrgb) != 0u,
                                      want_vk_fmt, tic_fmt, srgb,
                                      (e.flags & ImageRegistry::kFlagHasR32Uint) != 0u,
                                      (e.flags & ImageRegistry::kFlagHasE5B9G9R9) != 0u)) {
                continue;
            }
            uint32_t ml = 0u, mm = 0u;
            if (match_slice(e.gpu_va, e.width, e.height, &ml, &mm)) {
                if ((ml == 0u && mm == 0u) || mark_hit(ml) >= 2) {
                    return true;
                }
            }
        } else if (e.kind == SurfaceKind::Vol) {
            if (e.tex_type == 2u || e.array_layers != 1u) continue;
            if (!SurfaceFmtCompatible(e.vk_fmt, false, want_vk_fmt, tic_fmt, srgb, false, false)) {
                continue;
            }
            uint32_t ml = 0u, mm = 0u;
            if (match_slice(e.gpu_va, e.width, e.height, &ml, &mm)) {
                if ((ml == 0u && mm == 0u) || e.tex_type == 5u || mark_hit(ml) >= 2) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool ParallelRecorder::HasCubePromoCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                             uint32_t depth, uint32_t tex_type, const uint32_t tic[8],
                                             VkFormat want_vk_fmt, uint32_t tic_fmt) const {
    const uint32_t bpp_g = SurfaceFormatBpp(want_vk_fmt);
    if (bpp_g == 0u) return false;
    const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
    const uint32_t tws_g = (tic[3] >> 10) & 7u;
    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
    TegraMipLevelInfo tmi[16]{};
    size_t tic_stride = 0u;
    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
    for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
        const auto& ovl = vol_pool_[ovs];
        if (ovl.gpu_va == 0ull || ovl.image == VK_NULL_HANDLE ||
            (ovl.tex_type != 3u && ovl.tex_type != 8u) || ovl.layer_stride == 0ull) continue;
        if (ovl.gpu_va == tex_gva) {
            if (ovl.width == width && ovl.height == height &&
                (ovl.layer_stride == tic_stride || tic_stride == 0u) &&
                (nmip_g <= 1u || ovl.mip_levels >= std::min(nmip_g, 8u))) {
                return false;
            }
        } else if (tex_gva > ovl.gpu_va && ovl.CubeCovers(tex_gva)) {
            const uint64_t in_face = (tex_gva - ovl.gpu_va) % ovl.layer_stride;
            const uint32_t nm = std::min(ovl.mip_levels, 8u);
            for (uint32_t m = 0u; m < nm; ++m) {
                if (in_face == ovl.cube_offsets[m] &&
                    std::max(1u, ovl.width >> m) == width &&
                    std::max(1u, ovl.height >> m) == height) {
                    return false;
                }
            }
        }
    }
    if (has_6rt_mrt_pass_) return true;
    if (tic_stride == 0u) return false;

    const auto& entries = image_registry_.Entries();
    if (entries.empty()) return false;
    const uint64_t stride = static_cast<uint64_t>(tic_stride);
    const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * stride;
    size_t lo = 0u, hi = entries.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (entries[mid].gpu_va < tex_gva) lo = mid + 1u;
        else hi = mid;
    }
    for (size_t idx = lo; idx < entries.size(); ++idx) {
        const auto& e = entries[idx];
        if (e.gpu_va >= cube_end) break;
        if (e.kind != SurfaceKind::Rt || e.slot == 0u) continue;
        if (CubeSide(e.width, e.height, SurfaceFormatBpp(e.vk_fmt)) != width) continue;
        if (!SurfaceFmtCompatible(e.vk_fmt, (e.flags & ImageRegistry::kFlagIsSrgb) != 0u,
                                  want_vk_fmt, tic_fmt, false,
                                  (e.flags & ImageRegistry::kFlagHasR32Uint) != 0u,
                                  (e.flags & ImageRegistry::kFlagHasE5B9G9R9) != 0u)) {
            continue;
        }
        if (((e.gpu_va - tex_gva) % stride) == 0ull) return true;
    }
    return false;
}

void ParallelRecorder::RunWorkerResolveTextures(Worker& w) {
    // Aliasing consults the published offsets, never the ring bytes. Workers
    // can start descriptor resolution as soon as all transfers are claimed.
    // The dispatch join covers the final streaming stores and their sfences.
    const bool prof_w0 = job_prof_tex_ && (w.id == 0u);
    const uint64_t t_w0_copy0 = prof_w0 ? platform::NowNs() : 0ull;
    if (!pending_vtx_copies_.empty()) CopyVertexTransfers();
    if (prof_w0) job_prof_par_w0_ns_[0] += platform::NowNs() - t_w0_copy0;
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint64_t cur_rt_frame = static_cast<uint64_t>(cur_frame);
    const auto& passes = *cur_passes_;
    const auto& draws = *cur_draws_;
    auto& draw_res = *cur_draw_res_mut_;
    const uint32_t n = static_cast<uint32_t>(draws.size() < draw_res.size() ? draws.size() : draw_res.size());
    uint8_t* ephem_ssbo_cpu = nullptr;
    uint64_t ephem_ssbo_gpu = 0ull;
    uint32_t ephem_ssbo_rem = 0u;
    auto alloc_ephem_ssbo = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
        const uint32_t al = (sz + 63u) & ~63u;
        if (al <= ephem_ssbo_rem) {
            *out_cpu = ephem_ssbo_cpu;
            *out_gpu = ephem_ssbo_gpu;
            ephem_ssbo_cpu += al;
            ephem_ssbo_gpu += al;
            ephem_ssbo_rem -= al;
            return true;
        }
        constexpr uint32_t kChunk = 131072u;
        const size_t ubo_used = ubo_ring_.UsedBytesSlot(cur_ubo_slot_);
        const size_t ubo_lim = ubo_ring_.LimitSlot(cur_ubo_slot_);
        const size_t ubo_reserve = (ubo_ring_.Capacity() >= (128ull << 20)) ? (32ull << 20) : 0u;
        if (ubo_used + al + ubo_reserve > ubo_lim) return false;
        void* c_ptr = nullptr;
        uint64_t g_va = 0ull;
        if (al < kChunk / 2u && ubo_used + kChunk + ubo_reserve <= ubo_lim &&
            ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, kChunk, 64u, &c_ptr, &g_va)) {
            *out_cpu = c_ptr;
            *out_gpu = g_va;
            ephem_ssbo_cpu = static_cast<uint8_t*>(c_ptr) + al;
            ephem_ssbo_gpu = g_va + al;
            ephem_ssbo_rem = kChunk - al;
            return true;
        }
        return ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, al, 64u, out_cpu, out_gpu);
    };
    const bool has_ssbo_hash = !ssbo_hash_.empty();

    auto translate_ro = [&](uint64_t gva) -> uint64_t {
        uint64_t dummy = 0;
        return tspan(gva, &dummy, wid, user);
    };
    auto find_ssbo_ro = [&](uint64_t ssbo_gva, uint32_t want_sz, bool is_written, uint32_t* out_sz,
                            uint32_t write_pass = 0u) -> uint64_t {
        if (!has_ssbo_hash || ssbo_gva < 0x100000ull) return 0ull;
        if (want_sz < 256u) want_sz = 256u;
        if (want_sz > 64u * 1024u * 1024u) want_sz = 64u * 1024u * 1024u;
        uint64_t h = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == ssbo_gva) {
                if (e.gpu_written && !e.cpu_no_access && e.last_presync_frame != cur_frame) return 0ull;
                if (is_written && !e.gpu_written) return 0ull;
                if (!e.gpu_written && (want_sz > e.size || e.last_checked_frame != cur_frame)) return 0ull;
                e.TouchFromWorker(cur_frame);
                if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                    gw_small_reactivated_.store(true, std::memory_order_relaxed);
                }
                if (is_written && e.gpu_written) {
                    MarkGwWrittenFromWorker(wid, static_cast<uint32_t>(idx), cur_frame, write_pass);
                    if (__atomic_load_n(&e.last_gpu_write_cs_idx, __ATOMIC_RELAXED) != UINT32_MAX) {
                        __atomic_store_n(&e.last_gpu_write_cs_idx, UINT32_MAX, __ATOMIC_RELAXED);
                    }
                }
                const uint32_t ret_s = e.gpu_written ? 0u : ((e.host_va[e.active_slot] != 0) ? e.active_slot : 0u);
                if (out_sz) *out_sz = e.size;
                return e.host_va[ret_s];
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        // Sub-range aliasing into immutable GPU-written ranges (both RO and pre-synced RW!)
        // and large RO pools (eliminates hundreds of serial-fallback draws per frame with zero mutations!)
        if (!gpu_written_ranges_.empty() && ssbo_gva >= gpu_written_min_g_ && ssbo_gva < gpu_written_max_e_) {
            const auto& gss = gpu_written_ranges_;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            const GpuSsboRange* best_r = nullptr;
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva > ssbo_gva) break;
                if (r.entry_idx >= ssbo_entries_.size()) continue;
                auto& re = ssbo_entries_[r.entry_idx];
                if (ssbo_gva < r.end && (re.cpu_no_access || re.last_presync_frame == cur_frame)) {
                    const uint64_t off = ssbo_gva - r.gva;
                    const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                    if (avail >= want_sz || (want_sz == 65536u && off < 4096u && avail >= 256u)) {
                        if (best_r == nullptr || (r.end - r.gva) < (best_r->end - best_r->gva) ||
                            ((r.end - r.gva) == (best_r->end - best_r->gva) && r.gva == ssbo_gva && best_r->gva != ssbo_gva)) {
                            best_r = &r;
                        }
                    }
                }
            }
            if (best_r != nullptr) {
                const auto& r = *best_r;
                auto& re = ssbo_entries_[r.entry_idx];
                const uint64_t off = ssbo_gva - r.gva;
                const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                if (re.UsesLargeShadow()) {
                    const uint32_t chk_sz =
                        (want_sz <= kLargeShadowFullRangeMaxBytes)
                            ? ((want_sz < avail) ? want_sz : avail)
                            : 4096u;
                    if (!re.large_shadow || !re.large_shadow->HasRange(off, chk_sz, re.size)) {
                        return 0ull; // one-time serial fallback to seed sparse 4 KiB shadow pages
                    }
                }
                re.TouchFromWorker(cur_frame);
                if (is_written) {
                    MarkGwWrittenFromWorker(wid, r.entry_idx, cur_frame, write_pass);
                    if (__atomic_load_n(&re.last_gpu_write_cs_idx, __ATOMIC_RELAXED) != UINT32_MAX) {
                        __atomic_store_n(&re.last_gpu_write_cs_idx, UINT32_MAX, __ATOMIC_RELAXED);
                    }
                }
                if (out_sz) *out_sz = avail;
                return r.hva + off;
            }
        }
        if (!is_written) {
            for (const uint32_t ridx : large_ro_ssbo_indices_) {
                auto& e = ssbo_entries_[ridx];
                if (e.gpu_written || e.size < 4u * 1024u * 1024u) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    const uint32_t min_accept = (e.clamped_ro || want_sz >= 64u * 1024u * 1024u)
                                                    ? std::min<uint32_t>(want_sz, 16u * 1024u * 1024u)
                                                    : want_sz;
                    if (avail >= min_accept ||
                        (want_sz >= 256u * 1024u * 1024u && avail >= 64u * 1024u * 1024u)) {
                        if (e.last_checked_frame != cur_frame) return 0ull;
                        e.TouchFromWorker(cur_frame);
                        const uint32_t ret_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                        if (out_sz) *out_sz = avail;
                        return e.host_va[ret_s] + off;
                    }
                }
            }
        }
        return 0ull;
    };

    WorkerTicSlot* const l_tic = worker_tic_[wid].data();
    SharedTicSlot* const s_tic = shared_tic_.get();
    WorkerTscSlot* const l_tsc = worker_tsc_[wid].data();
    WorkerSsboSlot* const l_ssbo = worker_ssbo_[wid].data();
    WorkerBindSetSlot* const l_bset = worker_bset_[wid];
    WorkerBindSetSlot* const l_sbset = worker_ssbo_bset_[wid];
    WorkerBindSetSlot* const l_tbset = worker_tex_bset_[wid];
    const uint32_t epoch = worker_tex_epoch_;
    const uint32_t s_tic_claim = (epoch << 2) | 1u;
    const uint32_t s_tic_ready = (epoch << 2) | 2u;
    uint64_t l_tic_pool_va = 0ull;
    const TicTscSnapView* const snap_view = g_active_tic_tsc_snaps.load(std::memory_order_acquire);
    const bool gw_bloom_all = gpu_written_bloom_all_;
    const bool allow_bset_cache = (capture_reads_ == nullptr);
    const bool patch_views = HOT_PARAM(defer_image_views) != 0u;
    auto& pending = pending_views_[wid];
    pending.Reset();
    struct LocalBindlessTbl {
        uint64_t tbl_gva = 0ull;
        uint64_t heap_base = 0ull;
        uint32_t heap_sz = 0u;
        uint32_t tbl_sz = 0u;
        bool ok = false;
    } l_btbl[4]{};
    uint32_t l_btbl_cnt = 0u;
    auto resolve_bindless_tbl = [&](uint64_t tgva, uint64_t thint,
                                    uint64_t* ob, uint32_t* os, uint32_t* ot) -> bool {
        for (uint32_t i = 0u; i < l_btbl_cnt; ++i) {
            if (l_btbl[i].tbl_gva == tgva) {
                if (!l_btbl[i].ok) return false;
                if (ob) *ob = l_btbl[i].heap_base;
                if (os) *os = l_btbl[i].heap_sz;
                if (ot) *ot = l_btbl[i].tbl_sz;
                return true;
            }
        }
        uint64_t hb = 0ull;
        uint32_t hsz = 0u, tsz = 0u;
        const bool ok = ResolveBindlessCbufTableSpan(
            tgva, thint, fastmem, nullptr, nullptr, tspan, wid, user, &hb, &hsz, &tsz);
        if (l_btbl_cnt < 4u) l_btbl[l_btbl_cnt++] = {tgva, hb, hsz, tsz, ok};
        if (!ok) return false;
        if (ob) *ob = hb;
        if (os) *os = hsz;
        if (ot) *ot = tsz;
        return true;
    };

    auto match_cbufs = [&](const DrawResources& a, const DrawResources& b, const uint32_t mask[5]) -> bool {
        const DrawCbufBlock* ab = a.cbufs;
        const DrawCbufBlock* bb = b.cbufs;
        if (ab != bb) {
            if (ab == nullptr || bb == nullptr) {
                const DrawCbufBlock* nb = ab ? ab : bb;
                for (uint32_t st = 0; st < 3u; ++st) {
                    if ((nb->present_mask[st] & mask[st]) != 0u) return false;
                }
            } else {
                for (uint32_t st = 0; st < 3u; ++st) {
                    uint32_t m = mask[st];
                    if (m == 0u) continue;
                    if (((ab->guest_mask[st] ^ bb->guest_mask[st]) & m) != 0u) return false;
                    const uint32_t am = ab->present_mask[st] & m;
                    const uint32_t bm = bb->present_mask[st] & m;
                    if (am != bm) return false;
                    m = am;
                    while (m != 0u) {
                        const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= m - 1u;
                        const uint32_t bit = 1u << sl;
                        const auto& ace = ab->Entry(st, sl);
                        const auto& bce = bb->Entry(st, sl);
                        const bool a_ring = ((ab->valid_mask[st] & bit) != 0u) && (ace.host_va != 0ull);
                        const bool b_ring = ((bb->valid_mask[st] & bit) != 0u) && (bce.host_va != 0ull);
                        if (a_ring != b_ring) return false;
                        if (a_ring) {
                            if (ace.host_va != bce.host_va || ace.size != bce.size) return false;
                        }
                        if ((ab->guest_mask[st] & bit) != 0u && ace.guest_va != bce.guest_va) {
                            return false;
                        }
                    }
                }
            }
        }
        if (__builtin_expect((mask[3] | mask[4]) != 0u, 0)) {
            const DrawTessInfo* at = a.tess;
            const DrawTessInfo* bt = b.tess;
            if (at == bt) return true;
            if (at == nullptr || bt == nullptr) {
                const DrawTessInfo* nt = at ? at : bt;
                for (uint32_t ts = 0u; ts < 2u; ++ts) {
                    if (((nt->cb_valid_mask[ts] | nt->cb_guest_mask[ts]) & mask[3u + ts]) != 0u) return false;
                }
                return true;
            }
            for (uint32_t ts = 0u; ts < 2u; ++ts) {
                uint32_t m = mask[3u + ts];
                if (m == 0u) continue;
                if (((at->cb_guest_mask[ts] ^ bt->cb_guest_mask[ts]) & m) != 0u) return false;
                const uint32_t am = (at->cb_valid_mask[ts] | at->cb_guest_mask[ts]) & m;
                const uint32_t bm = (bt->cb_valid_mask[ts] | bt->cb_guest_mask[ts]) & m;
                if (am != bm) return false;
                m = am;
                while (m != 0u) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                    m &= m - 1u;
                    const uint32_t bit = 1u << sl;
                    const bool a_ring = ((at->cb_valid_mask[ts] & bit) != 0u) && (at->cb_host_va[ts][sl] != 0ull);
                    const bool b_ring = ((bt->cb_valid_mask[ts] & bit) != 0u) && (bt->cb_host_va[ts][sl] != 0ull);
                    if (a_ring != b_ring) return false;
                    if (a_ring) {
                        if (at->cb_host_va[ts][sl] != bt->cb_host_va[ts][sl] ||
                            at->cb_size[ts][sl] != bt->cb_size[ts][sl]) return false;
                    }
                    if ((at->cb_guest_mask[ts] & bit) != 0u &&
                        at->cb_guest_va[ts][sl] != bt->cb_guest_va[ts][sl]) {
                        return false;
                    }
                }
            }
        }
        return true;
    };

    uint64_t last_tic_pool_va = 0, last_tic_pool_cpu = 0, last_tic_pool_contig = 0;
    uint64_t last_tsc_pool_va = 0, last_tsc_pool_cpu = 0, last_tsc_pool_contig = 0;
    uint32_t last_pid = 0;
    const shader::CompiledPipeline* last_cp = nullptr;
    const GpuSsboRange* gw_hit_cache[64]{};
    struct GwMissEntry { uint64_t gva = 0ull; uint32_t need = 0u; uint32_t pad = 0u; };
    GwMissEntry gw_miss_cache[64]{};
    auto find_gw_cached = [&](uint64_t gva, uint32_t need_bytes, bool* out_miss_hit = nullptr) -> const GpuSsboRange* {
        if (out_miss_hit) *out_miss_hit = false;
        const uint32_t h_idx = static_cast<uint32_t>(((gva >> 16) ^ (gva >> 28)) & 63u);
        const GpuSsboRange*& cslot = gw_hit_cache[h_idx];
        if (cslot != nullptr && gva >= cslot->gva && gva + need_bytes <= cslot->end) {
            return cslot;
        }
        const uint32_t m_idx = static_cast<uint32_t>(((gva >> 4) ^ (gva >> 18)) & 63u);
        GwMissEntry& mslot = gw_miss_cache[m_idx];
        if (mslot.gva == gva && mslot.need == need_bytes) {
            if (out_miss_hit) *out_miss_hit = true;
            return nullptr;
        }
        if (const GpuSsboRange* r = FindCoveringGpuWrittenRange(gva, need_bytes)) {
            cslot = r;
            return r;
        }
        mslot = {gva, need_bytes, 0u};
        return nullptr;
    };
    VbPointChecks points;
    const bool share_points = pending_vb_assign_fn_ && !gpu_written_ranges_.empty();
    uint64_t last_gw_ib_miss_pg = 0;
    uint32_t prev_ok_di = UINT32_MAX;
    uint32_t prev_ok_pid = 0;
    uint32_t prev_ok_pass = UINT32_MAX;
    bool prev_ok_wd = false;
    uint32_t prev_ok_live_flags = 0;
    uint64_t prev_ok_tic_key = 0ull;
    uint64_t prev_ok_tsc_key = 0ull;
    uint32_t prev_bh_pid = 0u;
    const DrawCbufBlock* prev_bh_cbufs = nullptr;
    uint64_t prev_bh_tic = 0ull;
    uint64_t prev_bh_tsc = 0ull;
    bool prev_bh_mw = false;
    uint64_t prev_bh_all = 0ull;
    uint64_t prev_bh_ssbo = 0ull;
    uint64_t prev_bh_tex = 0ull;
    auto is_depth_pool_tex = [&](const CachedTexture* t) -> bool {
        return t != nullptr && t >= &depth_pool_[0].tex && t <= &depth_pool_[kMaxDepthSlots - 2u].tex_array;
    };
    auto& w_ps = worker_pass_sampled_[wid];
    const uintptr_t ps_rt_lo = reinterpret_cast<uintptr_t>(&rt_pool_[0]);
    const uintptr_t ps_rt_hi = reinterpret_cast<uintptr_t>(&rt_pool_[rt_pool_active_]);
    const uintptr_t ps_vol_lo = reinterpret_cast<uintptr_t>(&vol_pool_[0]);
    const uintptr_t ps_vol_hi = reinterpret_cast<uintptr_t>(&vol_pool_[vol_pool_active_]);
    const uintptr_t ps_dp_lo = reinterpret_cast<uintptr_t>(&depth_pool_[0]);
    const uintptr_t ps_dp_hi = reinterpret_cast<uintptr_t>(&depth_pool_[depth_pool_active_]);
    auto record_live_tex = [&](uint32_t pidx, const CachedTexture* t) {
        if (t == nullptr || pidx >= w_ps.size()) return;
        auto& ps = w_ps[pidx];
        const uintptr_t tv = reinterpret_cast<uintptr_t>(t);
        if (tv >= ps_rt_lo && tv < ps_rt_hi) {
            ps.AddRt(static_cast<uint16_t>((tv - ps_rt_lo) / sizeof(RtSlot)));
        } else if (tv >= ps_vol_lo && tv < ps_vol_hi) {
            ps.AddVol(static_cast<uint16_t>((tv - ps_vol_lo) / sizeof(VolSlot)));
        } else if (tv >= ps_dp_lo && tv < ps_dp_hi) {
            ps.AddDepth(static_cast<uint16_t>((tv - ps_dp_lo) / sizeof(DepthSlot)));
        } else if (image_registry_.HasAnyCpuVa()) {
            ps.overflow_mask = PassSampledSlots::kOvAll;
        } else {
            const uint64_t gva = t->gpu_va;
            uint8_t ov = 0u;
            if (BloomMayContain(rt_va_bloom_, gva)) ov |= PassSampledSlots::kOvRt;
            if (BloomMayContain(vol_va_bloom_, gva)) ov |= PassSampledSlots::kOvVol;
            if (BloomMayContain(depth_va_bloom_, gva)) ov |= PassSampledSlots::kOvDepth;
            ps.overflow_mask |= (ov != 0u) ? ov : PassSampledSlots::kOvAll;
        }
    };
    auto record_sm_slot = [&](uint32_t pidx, const SurfaceMatch& m) {
        if (pidx >= w_ps.size()) return;
        auto& ps = w_ps[pidx];
        if (m.kind == SurfaceKind::Rt) ps.AddRt(static_cast<uint16_t>(m.slot));
        else if (m.kind == SurfaceKind::Vol) ps.AddVol(static_cast<uint16_t>(m.slot));
        else if (m.kind == SurfaceKind::Depth) ps.AddDepth(static_cast<uint16_t>(m.slot));
    };

    static const CachedTexture* const kUnmappedTexSentinel =
        reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(1u));

    bool needs_bindings = false;
    const uint32_t tex_chunk = (n >= 4096u) ? VbPointChecks::kChunk : ((n >= 512u) ? 64u : 32u);
    TextureCache::SourceHints sources;
    const bool warm_sources = HOT_PARAM(tex_warm_sources) && fastmem;
    for (;;) {
        const uint32_t base = next_tex_draw_.fetch_add(tex_chunk, std::memory_order_relaxed);
        if (base >= n) break;
        const uint32_t end = (base + tex_chunk < n) ? (base + tex_chunk) : n;
        if (pending_vb_assign_fn_ != nullptr) {
            pending_vb_assign_fn_(base, end, pending_vb_assign_user_, share_points ? &points : nullptr);
        }
        for (uint32_t di = base; di < end; ++di) {
            if (di + 8u < end) {
                __builtin_prefetch(&draws[di + 8u], 0, 1);
                __builtin_prefetch(&draw_res[di + 8u], 0, 1);
            }
            const auto& d = draws[di];
            if (__builtin_expect(d.topology == 7u || d.topology == 8u, 0)) {
                frame_has_quad_draws_.store(1u, std::memory_order_relaxed);
            }
            auto& dr = draw_res[di];
            // Transform feedback can have a target even on an unresolved pipeline.
            if (snapshot_draw_reads_.feedback.enabled && __builtin_expect(dr.xfb != nullptr, 0))
                snapshot_draw_reads_.feedback.Add(di);
            uint32_t db_cnt = 0u;
            DrawBoundSlot* const db = MutableDrawBoundsFor(di, &db_cnt);
            const bool indirect_ib = dr.indirect_gpu_va && dr.ib_in_ssbo;
            if (d.pipeline_id == 0) {
                needs_bindings |= indirect_ib;
                continue;
            }
            const shader::CompiledPipeline* cp = (d.pipeline_id == last_pid)
                                                     ? last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            last_pid = d.pipeline_id;
            last_cp = cp;
            if (cp == nullptr) {
                needs_bindings = true;
                snapshot_draw_reads_.AddFill(di);
                continue;
            }
            const bool fill = cp->ptr_list_fill.valid;
            needs_bindings |= SnapshotDrawReads::NeedsBindings(cp->uses_bindless_tic_heap, fill, indirect_ib);
            if (__builtin_expect(fill, 0)) snapshot_draw_reads_.AddFill(di);
            if (__builtin_expect(cp->has_bda_span_table, 0)) {
                frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
                worker_bda_span_draws_[wid].push_back(di);
            }

            // Parallel per-draw IB/VB aliasing to GPU-written SSBOs (resolve IB before VB so
            // ComputeIndexedVbBytes never inspects stale CPU IB bytes when IB is GPU-written).
            const uint64_t t_w0_gw0 = prof_w0 ? platform::NowNs() : 0ull;
            if (!gpu_written_ranges_.empty()) {
                const uint64_t min_g = gpu_written_min_g_;
                const uint64_t max_e = gpu_written_max_e_;
                const uint64_t ssbo_base = ssbo_pool_.GpuBase();
                if (dr.indexed && dr.indirect_gpu_va == 0 && dr.ib_gpu_va != 0 &&
                    dr.ib_format != kIbWidenedFromU8) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    const uint64_t ib_va = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz;
                    const uint64_t ib_pg = ib_va & ~0xFFFFull;
                    bool ib_may_gw = (ib_va >= min_g && ib_va < max_e);
                    if (ib_may_gw && !gw_bloom_all) {
                        if (ib_pg == last_gw_ib_miss_pg) {
                            ib_may_gw = false;
                        } else if (!GwBloomMayContain(gpu_written_bloom_, ib_pg)) {
                            last_gw_ib_miss_pg = ib_pg;
                            ib_may_gw = false;
                        }
                    }
                    if (ib_may_gw) {
                        const uint64_t ib_need64 = (d.vertex_count > 0u)
                                                       ? (static_cast<uint64_t>(d.vertex_count) * isz)
                                                       : 4ull;
                        const uint32_t ib_need = static_cast<uint32_t>(ib_need64 > 0xFFFFFFFFull ? 0xFFFFFFFFull : (ib_need64 < 4ull ? 4ull : ib_need64));
                        const GpuSsboRange* r = find_gw_cached(ib_va, ib_need);
                        if (r != nullptr && !r->xfb_only && r->hva >= ssbo_base) {
                            const bool has_ib_snap = (dr.vb_snap != nullptr && dr.vb_snap->ib_snap != 0u);
                            const bool written_now = IsSsboWrittenAtOrBeforePass(r->entry_idx, cur_frame, d.pass_index);
                            if (!has_ib_snap || written_now) {
                                if (r->entry_idx < ssbo_entries_.size()) {
                                    ssbo_entries_[r->entry_idx].TouchFromWorker(cur_frame);
                                }
                                dr.host_ib_off = (r->hva - ssbo_base) + (ib_va - r->gva);
                                dr.ib_in_ssbo = true;
                            }
                        }
                    }
                }
                const auto known = share_points ? points.draws[di - base] : VbPointChecks::Result{};
                uint32_t vm = dr.vb_valid_mask & ~known.misses;
                if (vm != 0u) {
                    const bool has_bias = (dr.vb_vertex_bias > 0);
                    const DrawRenderState* st_vb_ptr = has_bias ? &dr.State() : nullptr;
                    while (vm != 0u) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                        vm &= vm - 1u;
                        uint64_t vb_bias_b = 0ull;
                        if (__builtin_expect(has_bias, 0)) {
                            const bool is_inst_b = ((st_vb_ptr->vb_instanced_mask & (1u << s)) != 0u);
                            if (!is_inst_b) {
                                vb_bias_b = static_cast<uint64_t>(dr.vb_vertex_bias) * st_vb_ptr->vb_stride[s];
                            }
                        }
                        const uint64_t vgva = dr.vb_gpu_va[s] + vb_bias_b;
                        if (!(known.possible & (1u << s)) &&
                            !points.MayHit(s, vgva, [this](uint64_t va) { return MayPointHitGpuWrittenFast(va); }))
                            continue;
                        if (st_vb_ptr == nullptr) st_vb_ptr = &dr.State();
                        const DrawRenderState& st_vb = *st_vb_ptr;
                        const bool is_inst = ((st_vb.vb_instanced_mask & (1u << s)) != 0u);
                        const uint32_t stride = st_vb.vb_stride[s];
                        uint64_t tight_need = 4ull;
                        if (stride == 0u) {
                            tight_need = tegra::ZeroStrideStreamBytes(st_vb.vtx_attrib_regs, s, kMaxVtxAttribs);
                        } else if (is_inst) {
                            const uint32_t div = st_vb.vb_divisor[s];
                            uint64_t ic = static_cast<uint64_t>(d.first_instance) + d.instance_count;
                            if (div == 0u) ic = 1ull;
                            else if (div > 1u) ic = (ic + div - 1ull) / div;
                            tight_need = (ic > 0ull ? ic : 1ull) * stride;
                        } else if (!dr.indexed && d.vertex_count > 0u) {
                            const uint64_t end_v = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
                            const uint64_t bias_v = has_bias ? static_cast<uint64_t>(dr.vb_vertex_bias) : 0ull;
                            tight_need = (end_v > bias_v ? (end_v - bias_v) : 1ull) * stride;
                        } else {
                            tight_need = stride;
                        }
                        if (tight_need < 4ull) tight_need = 4ull;
                        uint64_t vb_need = tight_need;
                        bool used_limit = false;
                        if (stride != 0u && dr.has_vb_limits && dr.vb_limit_bytes[s] > vb_bias_b) {
                            vb_need = static_cast<uint64_t>(dr.vb_limit_bytes[s]) - vb_bias_b;
                            if (vb_need < 4ull) vb_need = 4ull;
                            used_limit = true;
                        }
                        const uint32_t vb_need32 = static_cast<uint32_t>(vb_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : vb_need);
                        uint32_t matched_need32 = vb_need32;
                        const GpuSsboRange* r = find_gw_cached(vgva, vb_need32);
                        if (r == nullptr && used_limit) {
                            // Oversized whole-ring VB limit missed; retry only with a proven exact footprint
                            // (never shrink to a single-vertex fallback stride when IB is GPU-written/indirect).
                            bool retry_exact = (stride == 0u) || is_inst || (!dr.indexed && d.vertex_count > 0u);
                            uint64_t retry_need = tight_need;
                            if (dr.indexed && !is_inst && stride > 0u) {
                                retry_need = ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b, &retry_exact);
                                if (retry_need < 4ull) retry_need = 4ull;
                            }
                            if (retry_exact && retry_need < vb_need) {
                                matched_need32 = static_cast<uint32_t>(
                                    retry_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : retry_need);
                                r = find_gw_cached(vgva, matched_need32);
                            }
                        }
                        if (r != nullptr && r->hva >= ssbo_base && !r->xfb_only) {
                            bool span_ok = true;
                            if (dr.indexed && !is_inst && stride > 0u && (!used_limit || matched_need32 < vb_need32)) {
                                const uint64_t exact_need = ComputeIndexedVbBytes(d, dr, st_vb, stride, vb_bias_b);
                                if (exact_need > matched_need32 && vgva + exact_need > r->end) {
                                    const uint32_t exact32 = static_cast<uint32_t>(
                                        exact_need > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_need);
                                    const GpuSsboRange* r2 = find_gw_cached(vgva, exact32);
                                    if (r2 != nullptr && r2->hva >= ssbo_base && !r2->xfb_only) {
                                        r = r2;
                                    } else {
                                        span_ok = false;
                                    }
                                }
                            }
                            if (span_ok) {
                                const bool has_vb_snap =
                                    (dr.vb_snap != nullptr && (dr.vb_snap->vb_mask & (1u << s)) != 0u);
                                const bool written_now = IsSsboWrittenAtOrBeforePass(r->entry_idx, cur_frame, d.pass_index);
                                if (!has_vb_snap || written_now) {
                                    if (r->entry_idx < ssbo_entries_.size()) {
                                        ssbo_entries_[r->entry_idx].TouchFromWorker(cur_frame);
                                    }
                                    dr.host_vb_off[s] = (r->hva - ssbo_base) + (vgva - r->gva);
                                    dr.vb_in_ssbo_mask |= static_cast<uint16_t>(1u << s);
                                }
                            }
                        }
                    }
                }
            }
            if (prof_w0) job_prof_par_w0_ns_[1] += platform::NowNs() - t_w0_gw0;
            const uint16_t cur_tic_snap_id = snap_view ? snap_view->DrawTicId(di) : 0u;
            const uint16_t cur_tsc_snap_id = snap_view ? snap_view->DrawTscId(di) : 0u;
            if (cur_tic_snap_id == 0u && dr.tic_pool_va != last_tic_pool_va) {
                last_tic_pool_va = dr.tic_pool_va;
                last_tic_pool_contig = 0;
                last_tic_pool_cpu = (dr.tic_pool_va != 0)
                                        ? tspan(dr.tic_pool_va, &last_tic_pool_contig, wid, user)
                                        : 0ull;
            }
            if (cur_tsc_snap_id == 0u && dr.tsc_pool_va != last_tsc_pool_va) {
                last_tsc_pool_va = dr.tsc_pool_va;
                last_tsc_pool_contig = 0;
                last_tsc_pool_cpu = (dr.tsc_pool_va != 0)
                                        ? tspan(dr.tsc_pool_va, &last_tsc_pool_contig, wid, user)
                                        : 0ull;
            }
            const uint64_t tic_pool_key = dr.tic_pool_va | (static_cast<uint64_t>(cur_tic_snap_id) << 48);
            const uint64_t tsc_pool_key = dr.tsc_pool_va | (static_cast<uint64_t>(cur_tsc_snap_id) << 48);
            const bool has_tic_pool = (cur_tic_snap_id != 0u) ||
                                      (last_tic_pool_cpu >= 0x100000ull && last_tic_pool_cpu < 0x4000000000ull);
            const bool has_tsc_pool = (cur_tsc_snap_id != 0u) ||
                                      (last_tsc_pool_cpu >= 0x100000ull && last_tsc_pool_cpu < 0x4000000000ull);
            auto read_tic_w = [&](uint32_t tidx, uint32_t out_tic[8]) -> bool {
                if (cur_tic_snap_id != 0u) {
                    if (const uint8_t* sp = snap_view->ReadEntry(false, cur_tic_snap_id, dr.tic_pool_va, tidx)) {
                        std::memcpy(out_tic, sp, 32);
                        return true;
                    }
                }
                if (dr.tic_pool_va != last_tic_pool_va) {
                    last_tic_pool_va = dr.tic_pool_va;
                    last_tic_pool_contig = 0;
                    last_tic_pool_cpu = (dr.tic_pool_va != 0)
                                            ? tspan(dr.tic_pool_va, &last_tic_pool_contig, wid, user)
                                            : 0ull;
                }
                const uint64_t off = static_cast<uint64_t>(tidx) * 32ull;
                const uint64_t ecpu = (off + 32ull <= last_tic_pool_contig)
                                          ? (last_tic_pool_cpu + off)
                                          : ((dr.tic_pool_va != 0) ? translate_ro(dr.tic_pool_va + off) : 0ull);
                if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
                if (capture_reads_) capture_reads_->Observe(ecpu, 32);
                std::memcpy(out_tic, fastmem + ecpu, 32);
                return true;
            };
            auto read_tsc_w = [&](uint32_t sidx, uint32_t out_tsc[8]) -> bool {
                if (cur_tsc_snap_id != 0u) {
                    if (const uint8_t* sp = snap_view->ReadEntry(true, cur_tsc_snap_id, dr.tsc_pool_va, sidx)) {
                        std::memcpy(out_tsc, sp, 32);
                        return true;
                    }
                }
                if (dr.tsc_pool_va != last_tsc_pool_va) {
                    last_tsc_pool_va = dr.tsc_pool_va;
                    last_tsc_pool_contig = 0;
                    last_tsc_pool_cpu = (dr.tsc_pool_va != 0)
                                            ? tspan(dr.tsc_pool_va, &last_tsc_pool_contig, wid, user)
                                            : 0ull;
                }
                const uint64_t off = static_cast<uint64_t>(sidx) * 32ull;
                const uint64_t ecpu = (off + 32ull <= last_tsc_pool_contig)
                                          ? (last_tsc_pool_cpu + off)
                                          : ((dr.tsc_pool_va != 0) ? translate_ro(dr.tsc_pool_va + off) : 0ull);
                if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
                std::memcpy(out_tsc, fastmem + ecpu, 32);
                return true;
            };
            const uint64_t cur_pass_rt = (d.pass_index < passes.size()) ? passes[d.pass_index].rt_va : 0ull;
            const bool draw_writes_depth = ((d.draw_flags & 2u) != 0u) && ((d.draw_flags & 4u) != 0u);
            const uint64_t cur_pass_zeta = (draw_writes_depth && d.pass_index < passes.size())
                                               ? passes[d.pass_index].zeta_va
                                               : 0ull;
            auto is_cur_pass_rt = [&](uint64_t gva) -> bool {
                if (gva == 0ull || d.pass_index >= passes.size()) return false;
                if (gva == cur_pass_rt) return true;
                const auto& pb_chk = passes[d.pass_index];
                const uint32_t rc = (pb_chk.rt_count <= 8u) ? pb_chk.rt_count : 8u;
                for (uint32_t ri = 0u; ri < rc; ++ri) {
                    if (pb_chk.rt_vas[ri] == gva) return true;
                }
                return false;
            };

            if (__builtin_expect(cp->uses_bindless_tic_heap && d.pass_index < w_ps.size(), 0)) {
                w_ps[d.pass_index].overflow_mask = PassSampledSlots::kOvAll;
            }
            if (db == nullptr || (cp->ssbo_binding_indices.empty() && cp->tex_binding_indices.empty())) {
                continue;
            }
            uint64_t ssbo_bset_h = 0;
            uint64_t tex_bset_h = 0;
            uint64_t all_bset_h = 0;
            bool ssbo_cached = false;
            bool tex_cached = false;
            uint32_t draw_live_flags = 0u; // bit 0 = live surf, bit 1 = depth_pool tex
            const uint64_t t_w0_bset0 = prof_w0 ? platform::NowNs() : 0ull;
            const bool can_ssbo_cache = allow_bset_cache && !cp->ssbo_binding_indices.empty() && !cp->has_ssbo_handle_program;
            const bool can_tex_cache = allow_bset_cache && !cp->tex_binding_indices.empty() &&
                                       !cp->ssbo_binding_indices.empty() && !cp->has_ssbo_handle_program;
            auto copy_tex_slots = [&](const DrawBoundSlot* cdb) {
                for (uint8_t bi_u8 : cp->tex_binding_indices) db[bi_u8] = cdb[bi_u8];
                if (__builtin_expect(cp->extra_array_slot_count > 0u, 0)) {
                    const size_t base_nb = (cp->bindings.size() < 128u) ? cp->bindings.size() : 128u;
                    const size_t extra = (db_cnt > base_nb)
                                             ? std::min<size_t>(cp->extra_array_slot_count, db_cnt - base_nb)
                                             : 0u;
                    if (extra > 0u) std::memcpy(db + base_nb, cdb + base_nb, extra * sizeof(DrawBoundSlot));
                }
            };
            if (allow_bset_cache && prev_ok_di != UINT32_MAX && d.pipeline_id == prev_ok_pid &&
                ((prev_ok_live_flags & 1u) == 0u || (prev_ok_pass == d.pass_index && prev_ok_wd == draw_writes_depth))) {
                const auto& cdr = draw_res[prev_ok_di];
                if (prev_ok_tic_key == tic_pool_key && prev_ok_tsc_key == tsc_pool_key &&
                    cdr.is_maxwell_sass == dr.is_maxwell_sass &&
                    match_cbufs(dr, cdr, cp->binding_cbuf_mask)) {
                    const DrawBoundSlot* const cdb = DrawBoundsFor(prev_ok_di);
                    for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                    if (cp->bindless_table_count > 0u && (di * 2u + 1u) < draw_bindless_table_bases_.size()) {
                        draw_bindless_table_bases_[di * 2u] = draw_bindless_table_bases_[prev_ok_di * 2u];
                        draw_bindless_table_bases_[di * 2u + 1u] = draw_bindless_table_bases_[prev_ok_di * 2u + 1u];
                    }
                    copy_tex_slots(cdb);
                    if (!draw_writes_depth && (prev_ok_live_flags & 2u) != 0u &&
                        d.pass_index < pass_has_depth_sample_.size()) {
                        __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                    }
                    continue;
                }
            }
            if (allow_bset_cache) {
                if (dr.tess == nullptr && dr.cbufs != nullptr && dr.cbufs == prev_bh_cbufs &&
                    d.pipeline_id == prev_bh_pid && tic_pool_key == prev_bh_tic && tsc_pool_key == prev_bh_tsc &&
                    dr.is_maxwell_sass == prev_bh_mw) {
                    all_bset_h = prev_bh_all;
                    ssbo_bset_h = prev_bh_ssbo;
                    tex_bset_h = prev_bh_tex;
                } else {
                const uint64_t pid_h = static_cast<uint64_t>(d.pipeline_id) * 0x9e3779b97f4a7c15ull;
                const uint64_t pool_h = (tic_pool_key * 0x517cc1b727220a95ull) ^
                                        (tsc_pool_key * 0x2545f4914f6cdd1dull) ^
                                        (dr.is_maxwell_sass ? 0x94d049bb133111ebull : 0ull);
                all_bset_h = pid_h ^ pool_h;
                ssbo_bset_h = pid_h;
                tex_bset_h = pid_h ^ pool_h;
                if (const DrawCbufBlock* blk = dr.cbufs) {
                    const DrawCbufEntry* entries = blk->Entries();
                    const uint32_t cnt = blk->count;
                    for (uint32_t ei = 0; ei < cnt; ++ei) {
                        const auto& ce = entries[ei];
                        const uint32_t st = ce.stage;
                        const uint32_t bit = 1u << ce.slot;
                        if ((cp->binding_cbuf_mask[st] & bit) == 0u) continue;
                        const bool ring = ((blk->valid_mask[st] & bit) != 0u) && (ce.host_va != 0ull);
                        const uint64_t v = ring ? (ce.host_va ^ (static_cast<uint64_t>(ce.size) << 40))
                                                : (((blk->guest_mask[st] & bit) != 0u) ? ce.guest_va : 0ull);
                        const uint64_t term = v + (static_cast<uint64_t>((st << 5) | ce.slot) << 56);
                        all_bset_h = (all_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                        if (can_ssbo_cache && (cp->ssbo_cbuf_mask[st] & bit) != 0u) {
                            ssbo_bset_h = (ssbo_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                        }
                        if (can_tex_cache && (cp->tex_cbuf_mask[st] & bit) != 0u) {
                            tex_bset_h = (tex_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                        }
                    }
                    if (dr.tess == nullptr) {
                        prev_bh_pid = d.pipeline_id;
                        prev_bh_cbufs = blk;
                        prev_bh_tic = tic_pool_key;
                        prev_bh_tsc = tsc_pool_key;
                        prev_bh_mw = dr.is_maxwell_sass;
                        prev_bh_all = all_bset_h;
                        prev_bh_ssbo = ssbo_bset_h;
                        prev_bh_tex = tex_bset_h;
                    }
                }
                }
                if (__builtin_expect(dr.tess != nullptr, 0)) {
                    const DrawTessInfo* ti = dr.tess;
                    for (uint32_t ts = 0u; ts < 2u; ++ts) {
                        const uint32_t st = 3u + ts;
                        uint32_t pm = (ti->cb_valid_mask[ts] | ti->cb_guest_mask[ts]) & cp->binding_cbuf_mask[st];
                        while (pm != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(pm));
                            pm &= pm - 1u;
                            const uint32_t bit = 1u << sl;
                            const bool ring = ((ti->cb_valid_mask[ts] & bit) != 0u) && (ti->cb_host_va[ts][sl] != 0ull);
                            const uint64_t v = ring ? (ti->cb_host_va[ts][sl] ^ (static_cast<uint64_t>(ti->cb_size[ts][sl]) << 40))
                                                    : (((ti->cb_guest_mask[ts] & bit) != 0u) ? ti->cb_guest_va[ts][sl] : 0ull);
                            const uint64_t term = v + (static_cast<uint64_t>((st << 5) | sl) << 56);
                            all_bset_h = (all_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                            if (can_ssbo_cache && (cp->ssbo_cbuf_mask[st] & bit) != 0u) {
                                ssbo_bset_h = (ssbo_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                            }
                            if (can_tex_cache && (cp->tex_cbuf_mask[st] & bit) != 0u) {
                                tex_bset_h = (tex_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                            }
                        }
                    }
                }
                all_bset_h ^= all_bset_h >> 33;
                const auto& bs = l_bset[all_bset_h & (kWorkerBindSetSlots - 1u)];
                if ((bs.epoch_flags >> 2) == epoch && bs.hash == all_bset_h) {
                    const uint32_t cdi = bs.draw_idx;
                    const uint8_t bs_live = static_cast<uint8_t>(bs.epoch_flags & 3u);
                    const auto& cd = draws[cdi];
                    const auto& cdr = draw_res[cdi];
                    const bool cd_wd = ((cd.draw_flags & 2u) != 0u) && ((cd.draw_flags & 4u) != 0u);
                    if (cd.pipeline_id == d.pipeline_id &&
                        ((bs_live & 1u) == 0u || (cd.pass_index == d.pass_index && cd_wd == draw_writes_depth)) &&
                        cdr.is_maxwell_sass == dr.is_maxwell_sass &&
                        (cdr.tic_pool_va | (static_cast<uint64_t>(snap_view ? snap_view->DrawTicId(cdi) : 0u) << 48)) == tic_pool_key &&
                        (cdr.tsc_pool_va | (static_cast<uint64_t>(snap_view ? snap_view->DrawTscId(cdi) : 0u) << 48)) == tsc_pool_key &&
                        match_cbufs(dr, cdr, cp->binding_cbuf_mask)) {
                        const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                        for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                        if (cp->bindless_table_count > 0u && (di * 2u + 1u) < draw_bindless_table_bases_.size()) {
                            draw_bindless_table_bases_[di * 2u] = draw_bindless_table_bases_[cdi * 2u];
                            draw_bindless_table_bases_[di * 2u + 1u] = draw_bindless_table_bases_[cdi * 2u + 1u];
                        }
                        copy_tex_slots(cdb);
                        if (!draw_writes_depth && (bs_live & 2u) != 0u &&
                            d.pass_index < pass_has_depth_sample_.size()) {
                            __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                        }
                        prev_ok_di = cdi;
                        prev_ok_pid = d.pipeline_id;
                        prev_ok_pass = d.pass_index;
                        prev_ok_wd = draw_writes_depth;
                        prev_ok_live_flags = bs_live;
                        prev_ok_tic_key = tic_pool_key;
                        prev_ok_tsc_key = tsc_pool_key;
                        continue;
                    }
                }
                if (can_ssbo_cache || can_tex_cache) {
                    ssbo_bset_h ^= ssbo_bset_h >> 33;
                    tex_bset_h ^= tex_bset_h >> 33;
                }
                if (can_ssbo_cache) {
                    const auto& sbs = l_sbset[ssbo_bset_h & (kWorkerBindSetSlots - 1u)];
                    if ((sbs.epoch_flags >> 2) == epoch && sbs.hash == ssbo_bset_h) {
                        const uint32_t cdi = sbs.draw_idx;
                        const auto& cd = draws[cdi];
                        const auto& cdr = draw_res[cdi];
                        if (cd.pipeline_id == d.pipeline_id && match_cbufs(dr, cdr, cp->ssbo_cbuf_mask)) {
                            const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                            for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                            if (cp->bindless_table_count > 0u && (di * 2u + 1u) < draw_bindless_table_bases_.size()) {
                                draw_bindless_table_bases_[di * 2u] = draw_bindless_table_bases_[cdi * 2u];
                                draw_bindless_table_bases_[di * 2u + 1u] = draw_bindless_table_bases_[cdi * 2u + 1u];
                            }
                            ssbo_cached = true;
                        }
                    }
                }
                if (can_tex_cache) {
                    const auto& tbs = l_tbset[tex_bset_h & (kWorkerBindSetSlots - 1u)];
                    if ((tbs.epoch_flags >> 2) == epoch && tbs.hash == tex_bset_h) {
                        const uint32_t cdi = tbs.draw_idx;
                        const uint8_t tbs_live = static_cast<uint8_t>(tbs.epoch_flags & 3u);
                        const auto& cd = draws[cdi];
                        const auto& cdr = draw_res[cdi];
                        const bool cd_wd = ((cd.draw_flags & 2u) != 0u) && ((cd.draw_flags & 4u) != 0u);
                        if (cd.pipeline_id == d.pipeline_id &&
                            ((tbs_live & 1u) == 0u || (cd.pass_index == d.pass_index && cd_wd == draw_writes_depth)) &&
                            cdr.is_maxwell_sass == dr.is_maxwell_sass &&
                            (cdr.tic_pool_va | (static_cast<uint64_t>(snap_view ? snap_view->DrawTicId(cdi) : 0u) << 48)) == tic_pool_key &&
                            (cdr.tsc_pool_va | (static_cast<uint64_t>(snap_view ? snap_view->DrawTscId(cdi) : 0u) << 48)) == tsc_pool_key &&
                            match_cbufs(dr, cdr, cp->tex_cbuf_mask)) {
                            const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                            copy_tex_slots(cdb);
                            tex_cached = true;
                            draw_live_flags |= tbs_live;
                        }
                    }
                }
            }

            uint64_t stage_ssbo_gva[5][kMaxShaderBindings];
            uint32_t stage_ssbo_cnt[5]{};
            uint8_t need_serial = 0u;
            const uint32_t view_begin = pending.Size();
            uint32_t cached_cb_key = UINT32_MAX;
            const uint8_t* cached_cb_ptr = nullptr;
            uint32_t cached_cb_sz = 0;
            const uint64_t t_w0_ssbo0 = prof_w0 ? platform::NowNs() : 0ull;
            if (prof_w0) job_prof_par_w0_ns_[2] += t_w0_ssbo0 - t_w0_bset0;

            if (!ssbo_cached) {
                for (uint8_t bi_u8 : cp->ssbo_binding_indices) {
                    const size_t bi = bi_u8;
                    const auto& b = cp->bindings[bi];
                    db[bi] = {0ull, 0ull};
                    const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
                    const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
                    const bool is_hp_indirect = shader::IsHandleProgramSsboBinding(b);
                    if (shader::IsBdaSpanTableBinding(b)) {
                        frame_has_gfx_bda_span_table_.store(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (!is_fixed_va && !is_hp_indirect && b.cbuf_index >= 18u) continue;
                    const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                    const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                    const bool is_bda_table = shader::IsBdaBufferTableBinding(b);
                    const bool has_indirect = shader::IsIndirectSsboBinding(b) || is_hp_indirect;
                    const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                    uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                    if (is_hp_indirect) {
                        if (b.handle_program < cp->handle_programs.size() && fastmem != nullptr) {
                            struct SsboHpCtxW {
                                const ParallelRecorder* self;
                                const DrawResources* dr;
                                uint32_t st_idx;
                                const uint8_t* fm;
                                TranslateSpanWorkerFn ts;
                                uint32_t w;
                                void* u;
                            } hctx{this, &dr, st_idx, fastmem, tspan, wid, user};
                            const uint64_t ptr_va = shader::descriptor::ResolveAddress64(
                                cp->handle_programs[b.handle_program],
                                [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                                    const auto* c = static_cast<SsboHpCtxW*>(u);
                                    uint32_t v = 0u;
                                    if (ci < 18u) {
                                        const auto slot = c->dr->GetCbufSlot(c->st_idx, ci);
                                        if (slot.has_valid && co + 4u <= slot.size) {
                                            if (const uint8_t* p = c->self->TryMapCbufHostPtr(slot.host_va, co, 4u)) {
                                                std::memcpy(&v, p, 4);
                                                return v;
                                            }
                                        }
                                        if (slot.has_guest && slot.guest_va != 0ull) {
                                            uint64_t cg = 0ull;
                                            const uint64_t cpu = c->ts(slot.guest_va + co, &cg, c->w, c->u);
                                            if (cpu >= 0x100000ull && cpu < 0x4000000000ull && cg >= 4ull) {
                                                std::memcpy(&v, c->fm + cpu, 4);
                                            }
                                        }
                                    }
                                    return v;
                                },
                                &hctx, fastmem, [&](uint64_t address) {
                                    uint64_t cg = 0ull;
                                    return tspan(address, &cg, wid, user);
                                });
                            if (ptr_va >= 0x100000ull) {
                                const uint64_t h_cpu = translate_ro(ptr_va);
                                if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                                    std::memcpy(&ssbo_gva, fastmem + h_cpu, 8);
                                    ssbo_gva &= 0xFFFFFFFFFFull;
                                    ssbo_sz_raw = 0ull;
                                }
                            }
                        }
                    } else if (is_fixed_va) {
                        ssbo_gva = shader::FixedGpuVaOf(b);
                    } else if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                        const auto slot = dr.GetCbufSlot(st_idx, b.cbuf_index);
                        ssbo_gva = slot.guest_va;
                        ssbo_sz_raw = slot.size;
                    } else {
                        const auto slot = dr.GetCbufSlot(st_idx, b.cbuf_index);
                        const uint8_t* cb_ptr =
                            (slot.has_valid && b.cbuf_offset + 8u <= slot.size)
                                ? TryMapCbufHostPtr(slot.host_va, b.cbuf_offset, 8u)
                                : nullptr;
                        if (cb_ptr != nullptr) {
                            std::memcpy(&ssbo_gva, cb_ptr, 8);
                            if (!is_bindless_cbuf && b.cbuf_offset + 16u <= slot.size) {
                                if (const uint8_t* sz_ptr = TryMapCbufHostPtr(slot.host_va, b.cbuf_offset + 8u, 8u)) {
                                    std::memcpy(&ssbo_sz_raw, sz_ptr, 8);
                                }
                            }
                        } else if (slot.has_guest && slot.guest_va != 0ull) {
                            const uint64_t cb_cpu = translate_ro(slot.guest_va);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                std::memcpy(&ssbo_gva, fastmem + cb_cpu + b.cbuf_offset, 8);
                                if (!is_bindless_cbuf) {
                                    std::memcpy(&ssbo_sz_raw, fastmem + cb_cpu + b.cbuf_offset + 8u, 8);
                                }
                            }
                        }
                        if (is_bindless_cbuf) {
                            shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
                        }
                    }
                    ssbo_gva &= 0xFFFFFFFFFFull;
                    if (is_bda_table) {
                        uint64_t shva = 0ull;
                        uint32_t ssz = 0u;
                        const uint32_t bda_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
                        if (LookupBdaBufferTable(this, ssbo_gva, bda_frame, &shva, &ssz)) {
                            db[bi] = {shva, ssz};
                        }
                        continue;
                    }
                    if (is_bindless_table) {
                        uint64_t heap_base = 0ull;
                        uint32_t heap_sz = 0u;
                        if (resolve_bindless_tbl(ssbo_gva, ssbo_sz_raw, &heap_base, &heap_sz, nullptr)) {
                            ssbo_gva = heap_base;
                            ssbo_sz_raw = heap_sz;
                            for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                                const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                                if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                    tb.cbuf_offset == b.cbuf_offset &&
                                    (di * 2u + k) < draw_bindless_table_bases_.size()) {
                                    draw_bindless_table_bases_[di * 2u + k] = heap_base;
                                }
                            }
                        } else {
                            ssbo_gva = 0ull;
                            ssbo_sz_raw = 0ull;
                        }
                    } else if (!is_hp_indirect && ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                        const uint64_t h_cpu = translate_ro(is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset));
                        if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                            std::memcpy(&ssbo_gva, fastmem + h_cpu, 8);
                            ssbo_gva &= 0xFFFFFFFFFFull;
                            ssbo_sz_raw = 0;
                        } else {
                            ssbo_gva = 0;
                        }
                    }
                    ssbo_gva &= ~15ull;
                    if (stage_ssbo_cnt[st_idx] < kMaxShaderBindings) stage_ssbo_gva[st_idx][stage_ssbo_cnt[st_idx]++] = ssbo_gva;
                    if (ssbo_gva >= 0x100000ull) {
                        uint32_t want_sz = 65536u;
                        if (!has_indirect && !is_fixed_va && ssbo_sz_raw >= 4u && (ssbo_sz_raw & 3u) == 0u &&
                            ssbo_sz_raw <= 64u * 1024u * 1024u) {
                            want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                        } else if (!is_fixed_va && ssbo_sz_raw >= 16u && ssbo_sz_raw <= 64u * 1024u * 1024u) {
                            want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                        } else if (!is_fixed_va && ssbo_sz_raw > 64u * 1024u * 1024u && ssbo_sz_raw <= 256ull * 1024u * 1024u) {
                            want_sz = 64u * 1024u * 1024u;
                        }
                        if (!is_bindless_table && !is_fixed_va && !has_indirect && cp->bindless_table_count > 0u) {
                            for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                                const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                                if (tb.stage_mask == b.stage_mask && tb.cbuf_index == b.cbuf_index &&
                                    tb.cbuf_offset == b.cbuf_offset) {
                                    uint32_t tbl_sz = 0u;
                                    if (resolve_bindless_tbl(ssbo_gva, ssbo_sz_raw, nullptr, nullptr, &tbl_sz) &&
                                        tbl_sz > want_sz) {
                                        want_sz = tbl_sz;
                                    }
                                    break;
                                }
                            }
                        }
                        const uint32_t ss = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b9u) >> 21) & (kWorkerSsboSlots - 1u));
                        if (l_ssbo[ss].epoch == epoch && l_ssbo[ss].gva == ssbo_gva &&
                            l_ssbo[ss].wr >= (b.is_written ? 1u : 0u) && l_ssbo[ss].hsz >= want_sz) {
                            db[bi] = {l_ssbo[ss].hva, l_ssbo[ss].hsz};
                        } else {
                            uint32_t hsz = 0;
                            const uint64_t hva = find_ssbo_ro(ssbo_gva, want_sz, b.is_written, &hsz, d.pass_index + 1u);
                            if (hva == 0ull) {
                                if (!b.is_written) {
                                    uint64_t first_cg = 0u;
                                    const uint64_t scpu = tspan(ssbo_gva, &first_cg, wid, user);
                                    if (scpu < 0x100000ull || scpu >= 0x4000000000ull) continue;
                                    if (job_allow_ephemeral_ro_ssbo_ && !has_indirect && !is_fixed_va &&
                                        (ssbo_sz_raw >> 32) == 0ull && ssbo_sz_raw >= 4ull &&
                                        (ssbo_sz_raw & 3ull) == 0ull && ssbo_sz_raw <= 131072ull &&
                                        fastmem != nullptr) {
                                        const uint32_t copy_sz = static_cast<uint32_t>(ssbo_sz_raw);
                                        const uint32_t alloc_sz = ((copy_sz < 256u ? 256u : copy_sz) + 63u) & ~63u;
                                        if (!OverlapsAllGwRanges(ssbo_gva, alloc_sz) &&
                                            !OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                                            void* dcpu = nullptr;
                                            uint64_t dhva = 0ull;
                                            if (alloc_ephem_ssbo(alloc_sz, &dcpu, &dhva) && dcpu != nullptr) {
                                                uint8_t* dst = static_cast<uint8_t*>(dcpu);
                                                size_t copied = 0u;
                                                while (copied < copy_sz) {
                                                    uint64_t cg = 0u;
                                                    const uint64_t cva = (copied == 0u)
                                                                             ? (cg = first_cg, scpu)
                                                                             : tspan(ssbo_gva + copied, &cg, wid, user);
                                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0u) break;
                                                    const size_t rem = copy_sz - copied;
                                                    const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                                    std::memcpy(dst + copied, fastmem + cva, take);
                                                    if (capture_reads_) capture_reads_->Observe(cva, take);
                                                    copied += take;
                                                }
                                                if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                                db[bi] = {dhva, alloc_sz};
                                                l_ssbo[ss] = {ssbo_gva, dhva, alloc_sz, epoch, 0u};
                                                continue;
                                            }
                                        }
                                    }
                                }
                                need_serial = 2u;
                                break;
                            }
                            db[bi] = {hva, hsz};
                            l_ssbo[ss] = {ssbo_gva, hva, hsz, epoch, static_cast<uint8_t>(b.is_written ? 1u : 0u)};
                        }
                    }
                }
                if (need_serial == 0u && can_ssbo_cache) {
                    l_sbset[ssbo_bset_h & (kWorkerBindSetSlots - 1u)] = {ssbo_bset_h, di, epoch << 2};
                }
            }

            const uint64_t t_w0_tex0 = prof_w0 ? platform::NowNs() : 0ull;
            if (prof_w0) job_prof_par_w0_ns_[3] += t_w0_tex0 - t_w0_ssbo0;
            if (need_serial == 0u && !tex_cached) for (uint8_t bi_u8 : cp->tex_binding_indices) {
                const size_t bi = bi_u8;
                const auto& b = cp->bindings[bi];
                const uint32_t arr_cnt =
                    (b.type == 2u && b.count > 1u && bi < cp->binding_array_base.size() && cp->binding_array_base[bi] != 0u)
                        ? ((b.count <= 256u) ? b.count : 256u)
                        : 1u;
                const uint32_t arr_base = (arr_cnt > 1u) ? cp->binding_array_base[bi] : 0u;
                db[bi] = {0ull, 0ull};
                for (uint32_t ai = 1u; ai < arr_cnt; ++ai) {
                    if (arr_base + (ai - 1u) < db_cnt) db[arr_base + (ai - 1u)] = {0ull, 0ull};
                }
                if (!has_tic_pool || b.cbuf_index >= 18u) continue;
                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                auto read_cb_u32 = [&](uint32_t cidx, uint32_t coff, bool* ok_out) -> uint32_t {
                    uint32_t v = 0;
                    if (cidx < 18u) {
                        const uint32_t cb_key = (st_idx << 5) | cidx;
                        if (cb_key == cached_cb_key && cached_cb_ptr != nullptr && coff + 4u <= cached_cb_sz) {
                            std::memcpy(&v, cached_cb_ptr + coff, 4);
                            if (ok_out) *ok_out = true;
                            return v;
                        }
                        const auto slot = dr.GetCbufSlot(st_idx, cidx);
                        const uint8_t* ptr =
                            (slot.has_valid && coff + 4u <= slot.size)
                                ? TryMapCbufHostPtr(slot.host_va, 0u, slot.size)
                                : nullptr;
                        if (ptr != nullptr) {
                            cached_cb_key = cb_key;
                            cached_cb_ptr = ptr;
                            cached_cb_sz = slot.size;
                            std::memcpy(&v, ptr + coff, 4);
                            if (ok_out) *ok_out = true;
                        } else if (slot.has_valid && coff + 4u <= slot.size) {
                            if (const uint8_t* p4 = TryMapCbufHostPtr(slot.host_va, coff, 4u)) {
                                std::memcpy(&v, p4, 4);
                                if (ok_out) *ok_out = true;
                            }
                        } else if (slot.has_guest && slot.guest_va != 0ull) {
                            const uint64_t cb_cpu = translate_ro(slot.guest_va + coff);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                std::memcpy(&v, fastmem + cb_cpu, 4);
                                if (ok_out) *ok_out = true;
                            }
                        }
                    }
                    return v;
                };
                for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
                if (ai > 0u && arr_base + (ai - 1u) >= db_cnt) break;
                DrawBoundSlot& out_slot = (ai == 0u) ? db[bi] : db[arr_base + (ai - 1u)];
                uint32_t handle = 0;
                bool got_handle = false;
                if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                    struct HpCtxW {
                        const decltype(read_cb_u32)* rc;
                        const uint64_t* ssbos;
                        uint32_t ssbo_cnt;
                        const uint8_t* fm;
                        TranslateSpanWorkerFn ts;
                        uint32_t w;
                        void* u;
                    } hctx{&read_cb_u32, stage_ssbo_gva[st_idx], stage_ssbo_cnt[st_idx], fastmem, tspan, wid, user};
                    handle = shader::descriptor::Resolve(
                        cp->handle_programs[b.handle_program],
                        [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                            return (*static_cast<HpCtxW*>(u)->rc)(ci, co, nullptr);
                        },
                        [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                            const auto* c = static_cast<HpCtxW*>(u);
                            if (sb >= c->ssbo_cnt || c->ssbos[sb] < 0x100000ull) return 0u;
                            uint64_t dummy = 0;
                            const uint64_t cpu = c->ts(c->ssbos[sb] + off, &dummy, c->w, c->u);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                            uint32_t v = 0;
                            std::memcpy(&v, c->fm + cpu, 4);
                            return v;
                        },
                        &hctx, ai, fastmem, [&](uint64_t address) {
                            uint64_t extent = 0;
                            return tspan(address,&extent,wid,user);
                        });
                    got_handle = (handle != 0u);
                } else {
                    const uint32_t elem_off = (arr_cnt > 1u)
                                                  ? shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift)
                                                  : b.cbuf_offset;
                    const uint32_t prim = read_cb_u32(b.cbuf_index, elem_off, &got_handle);
                    handle = prim << b.shift_left;
                    if (b.has_secondary) {
                        const uint32_t sec = read_cb_u32(b.sec_cbuf_index, b.sec_cbuf_offset, nullptr);
                        handle |= (sec << b.sec_shift_left);
                    }
                }
                if (!got_handle) continue;
                const uint32_t tic_idx = handle & 0xFFFFFu;
                if (tic_idx == 0 || tic_idx >= 1048576u) continue;
                if (b.type == 4u || b.type == 5u) {
                    uint32_t tic[8]{};
                    if (!read_tic_w(tic_idx, tic)) continue;
                    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u,
                                                                    b.type == 4u && b.tex_type != 0u);
                    uint32_t hsz = 0;
                    const uint64_t hva = find_ssbo_ro(tb.gva, tb.want_sz, b.type == 5u, &hsz, d.pass_index + 1u);
                    if (hva == 0ull) { need_serial = 4u; break; }
                    const uint32_t eff_sz = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    out_slot = {hva, (static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt)) << 32) |
                                     static_cast<uint64_t>(eff_sz)};
                    continue;
                }
                const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
                if (has_tsc_pool) {
                    const uint32_t ss = tsc_idx & 511u;
                    if (l_tsc[ss].epoch == epoch && l_tsc[ss].pool_va == tsc_pool_key && l_tsc[ss].tsc_idx == tsc_idx) {
                        out_slot.b = l_tsc[ss].sampler;
                    } else {
                        uint32_t tsc[8]{};
                        if (read_tsc_w(tsc_idx, tsc)) {
                            if (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u) {
                                const VkSampler s = tex_cache_.FindSampler(tsc);
                                if (s == VK_NULL_HANDLE) { need_serial = 3u; break; }
                                const uint64_t sh = reinterpret_cast<uint64_t>(s);
                                out_slot.b = sh;
                                l_tsc[ss] = {tsc_pool_key, tsc_idx, epoch, sh};
                            } else {
                                l_tsc[ss] = {tsc_pool_key, tsc_idx, epoch, 0ull};
                            }
                        }
                    }
                }
                if (l_tic_pool_va == 0ull) l_tic_pool_va = tic_pool_key;
                const bool use_l_tic = (tic_pool_key == l_tic_pool_va);
                const uint32_t tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                                         (dr.is_maxwell_sass ? (1u << 21) : 0u);
                const uint32_t ts = (tic_idx ^ ((b.tex_type == 3u) ? (kWorkerTicSlots >> 1) : 0u) ^
                                     (dr.is_maxwell_sass ? (kWorkerTicSlots >> 2) : 0u)) & (kWorkerTicSlots - 1u);
                const uint32_t shs = ((tic_key * 0x9e3779b9u) >> 19) & (kSharedTicSlots - 1u);
                auto publish_tic = [&](const CachedTexture* tex_p, uint8_t live_f) {
                    if (use_l_tic) l_tic[ts] = {tic_key, (epoch << 1) | (live_f & 1u), tex_p};
                    if (s_tic != nullptr) {
                        auto& sh = s_tic[shs];
                        uint32_t cur_st = sh.state.load(std::memory_order_relaxed);
                        if ((cur_st >> 2) != epoch &&
                            sh.state.compare_exchange_strong(cur_st, s_tic_claim, std::memory_order_acq_rel,
                                                             std::memory_order_relaxed)) {
                            sh.tic_idx_live = (tic_key << 1) | (live_f & 1u);
                            sh.pool_va = tic_pool_key;
                            sh.tex = tex_p;
                            sh.state.store(s_tic_ready, std::memory_order_release);
                        }
                    }
                };
                const CachedTexture* hit_tex = nullptr;
                uint8_t hit_live = 0u;
                if (use_l_tic && (l_tic[ts].epoch_live >> 1) == epoch && l_tic[ts].tic_idx == tic_key &&
                    l_tic[ts].tex != nullptr) {
                    hit_tex = l_tic[ts].tex;
                    hit_live = static_cast<uint8_t>(l_tic[ts].epoch_live & 1u);
                } else if (s_tic != nullptr) {
                    const auto& sh = s_tic[shs];
                    if (sh.state.load(std::memory_order_acquire) == s_tic_ready &&
                        (sh.tic_idx_live >> 1) == tic_key && sh.pool_va == tic_pool_key &&
                        sh.tex != nullptr) {
                        hit_tex = sh.tex;
                        hit_live = static_cast<uint8_t>(sh.tic_idx_live & 1u);
                        if (use_l_tic) l_tic[ts] = {tic_key, (epoch << 1) | hit_live, hit_tex};
                    }
                }
                if (hit_tex != nullptr) {
                    if (hit_tex == kUnmappedTexSentinel) continue;
                    if (!hit_live ||
                        (!is_cur_pass_rt(hit_tex->gpu_va) &&
                         (cur_pass_zeta == 0ull || hit_tex->gpu_va != cur_pass_zeta))) {
                        if (__builtin_expect(b.tex_type == 3u && hit_tex->view_is_2d &&
                                                 hit_tex->view_2d_array == VK_NULL_HANDLE, 0)) {
                            need_serial = 7u;
                            break;
                        }
                        if (__builtin_expect(hit_tex->min_lod_clamp != 0u, 0)) {
                            VkSampler cs = VK_NULL_HANDLE;
                            if (has_tsc_pool) {
                                uint32_t tsc[8]{};
                                if (read_tsc_w(tsc_idx, tsc) && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                                    cs = tex_cache_.FindSampler(tsc, hit_tex->min_lod_clamp);
                                } else {
                                    cs = tex_cache_.FindClampedDefaultSampler(hit_tex->min_lod_clamp);
                                }
                            } else {
                                cs = tex_cache_.FindClampedDefaultSampler(hit_tex->min_lod_clamp);
                            }
                            if (cs == VK_NULL_HANDLE) { need_serial = 3u; break; }
                            out_slot.b = reinterpret_cast<uint64_t>(cs);
                        }
                        if (capture_reads_) {
                            uint32_t dummy_tic[8]{};
                            (void)read_tic_w(tic_idx, dummy_tic);
                        }
                        if (hit_live) {
                            draw_live_flags |= 1u;
                            record_live_tex(d.pass_index, hit_tex);
                            if (is_depth_pool_tex(hit_tex) || BloomMayContain(depth_va_bloom_, hit_tex->gpu_va)) {
                                draw_live_flags |= 2u;
                            }
                        }
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hit_tex));
                        continue;
                    }
                }
                uint32_t tic[8]{};
                if (!read_tic_w(tic_idx, tic)) continue;
                const uint32_t tic_fmt = tic[0] & 0x7Fu;
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
                const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
                const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
                const bool srgb = ((tic[4] >> 22) & 1u) != 0;
                const uint32_t max_dim = 16384u;
                if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > max_dim || height > max_dim) continue;
                if (tex_type != 2u && tex_type != 3u && tex_type != 8u && is_cur_pass_rt(tex_gva)) {
                    int self_rti = -1;
                    if (d.pass_index < passes.size() && d.pass_index < pass_self_sample_rt_.size()) {
                        const auto& pb_r = passes[d.pass_index];
                        if (tex_gva == cur_pass_rt) {
                            self_rti = 0;
                        } else {
                            const uint32_t rc = (pb_r.rt_count <= 8u) ? pb_r.rt_count : 8u;
                            for (uint32_t ri = 0u; ri < rc; ++ri) {
                                if (pb_r.rt_vas[ri] == tex_gva) { self_rti = static_cast<int>(ri); break; }
                            }
                        }
                        if (self_rti >= 0) {
                            const uint32_t rti = static_cast<uint32_t>(self_rti);
                            uint32_t sw = pb_r.width, sh = pb_r.height;
                            if (sw == 0u || sh == 0u) { sw = kRtWidth; sh = kRtHeight; }
                            if (sw > kMaxRtDimW) sw = kMaxRtDimW;
                            if (sh > kMaxRtDimH) sh = kMaxRtDimH;
                            constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
                            constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
                            const VkFormat rti_fmt = ResolvePassRtFormat(pb_r, rti, false);
                            uint32_t scratch_s = 0u;
                            // Fast exact-identity match: distinct MRTs have distinct tex_gva, so
                            // matching (width, height, exact vk_fmt, tex.gpu_va == tex_gva) is
                            // lock-free, collision-free, and never lets non-self-sampled MRTs steal slots.
                            for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                                const auto& sl = rt_pool_[ss];
                                if (sl.image != VK_NULL_HANDLE && sl.width == sw && sl.height == sh &&
                                    sl.vk_fmt == rti_fmt && sl.tex.gpu_va == tex_gva) {
                                    scratch_s = ss;
                                    break;
                                }
                            }
                            if (scratch_s == 0u) {
                                uint16_t picked[8]{};
                                for (uint32_t k = 0u; k <= rti; ++k) {
                                    if (k < rti) {
                                        const uint64_t kva = (k == 0u && pb_r.rt_vas[0] == 0ull) ? pb_r.rt_va : pb_r.rt_vas[k];
                                        if (kva == 0ull || kva == tex_gva) continue;
                                    }
                                    const VkFormat kfmt = (k == rti) ? rti_fmt : ResolvePassRtFormat(pb_r, k, false);
                                    uint16_t chosen = 0u;
                                    for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                                        bool clash = false;
                                        for (uint32_t p = 0u; p < k; ++p) {
                                            if (picked[p] == ss) { clash = true; break; }
                                        }
                                        if (clash) continue;
                                        const auto& sl = rt_pool_[ss];
                                        if (sl.image != VK_NULL_HANDLE && sl.width == sw && sl.height == sh &&
                                            sl.vk_fmt == kfmt) {
                                            chosen = static_cast<uint16_t>(ss);
                                            break;
                                        }
                                    }
                                    picked[k] = chosen;
                                }
                                scratch_s = picked[rti];
                            }
                            if (scratch_s >= kScratchFirst && scratch_s <= kScratchLast) {
                                auto& sr = rt_pool_[scratch_s];
                                const uint32_t swiz_r = (tic[0] >> 19) & 0xFFFu;
                                const SurfaceViewVariant svar =
                                    (sr.is_srgb && !srgb && sr.view_unorm != VK_NULL_HANDLE)
                                        ? SurfaceViewVariant::Unorm
                                        : SurfaceViewVariant::Default;
                                const CachedTexture* stex = GetRtSwizzledView(
                                    sr, svar, swiz_r, tic_fmt, /*allow_create=*/false, tex_gva, b.tex_type == 3u);
                                if (stex != nullptr) {
                                    __atomic_store_n(&pass_self_scratch_slots_[d.pass_index * 8u + rti],
                                                     static_cast<uint16_t>(scratch_s), __ATOMIC_RELAXED);
                                    __atomic_fetch_or(&pass_self_sample_rt_[d.pass_index],
                                                      static_cast<uint8_t>(1u << rti), __ATOMIC_RELAXED);
                                    if (d.pass_index < pass_first_self_sample_draw_.size()) {
                                        uint32_t* fslot = &pass_first_self_sample_draw_[d.pass_index];
                                        uint32_t cur_f = __atomic_load_n(fslot, __ATOMIC_RELAXED);
                                        while (di < cur_f &&
                                               !__atomic_compare_exchange_n(fslot, &cur_f, di, true,
                                                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
                                    }
                                    draw_live_flags |= 1u;
                                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stex));
                                    continue;
                                }
                            }
                        }
                    }
                    need_serial = 5u;
                    break;
                }
                if (cur_pass_zeta != 0ull && tex_gva == cur_pass_zeta) {
                    const uint32_t comp_type_d = tegra::TicSampledCompType(tic[0]);
                    const uint32_t swiz_d = (tic[0] >> 19) & 0xFFFu;
                    constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
                    if (d.pass_index < passes.size() && d.pass_index < pass_self_sample_depth_.size()) {
                        const auto& pb_d = passes[d.pass_index];
                        const uint32_t dsw = (pb_d.zeta_width >= 16u) ? pb_d.zeta_width
                                           : ((pb_d.width >= 16u) ? pb_d.width : width);
                        const uint32_t dsh = (pb_d.zeta_height >= 16u) ? pb_d.zeta_height
                                           : ((pb_d.height >= 16u) ? pb_d.height : height);
                        auto& sd = depth_pool_[kScratchDepthSlot];
                        if (sd.image != VK_NULL_HANDLE && sd.view != VK_NULL_HANDLE &&
                            sd.width == dsw && sd.height == dsh) {
                            const CachedTexture* dtex = GetDepthSwizzledView(
                                sd, tex_type == 5u, swiz_d, tic_fmt, comp_type_d,
                                /*allow_create=*/false, tex_gva);
                            if (dtex != nullptr) {
                                __atomic_store_n(&pass_self_sample_depth_[d.pass_index], 1u, __ATOMIC_RELAXED);
                                if (d.pass_index < pass_first_self_sample_draw_.size()) {
                                    uint32_t* fslot = &pass_first_self_sample_draw_[d.pass_index];
                                    uint32_t cur_f = __atomic_load_n(fslot, __ATOMIC_RELAXED);
                                    while (di < cur_f &&
                                           !__atomic_compare_exchange_n(fslot, &cur_f, di, true,
                                                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
                                }
                                draw_live_flags |= 3u;
                                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                                continue;
                            }
                        }
                    }
                    need_serial = 8u;
                    break;
                }

                if (tex_type == 3u) {
                    bool cube_need_serial = false;
                    const uint64_t cube_cva = image_registry_.HasAnyCpuVa() ? translate_ro(tex_gva) : 0ull;
                    if (const auto* view = ResolveSingleCubeMip(tic, cur_rt_frame, nullptr,
                                                                /*allow_create=*/false, &cube_need_serial,
                                                                (cube_cva >= 0x100000ull && cube_cva < 0x4000000000ull) ? cube_cva : 0ull)) {
                        draw_live_flags |= 1u;
                        record_live_tex(d.pass_index, view);
                        out_slot.a = reinterpret_cast<uintptr_t>(view);
                        publish_tic(view, 1u);
                        continue;
                    }
                    if (cube_need_serial) {
                        need_serial = 9u;
                        break;
                    }
                }
                const uint32_t comp_type = (tic[0] >> 7) & 7u;
                const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
                sq.srgb = srgb;
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                if ((tex_type == 3u || tex_type == 8u) && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t q_nmip = ((tic[3] >> 28) & 0xFu) + 1u;
                    TegraMipLevelInfo q_tmi[16]{};
                    size_t q_stride = 0u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, SurfaceFormatBpp(sq.want_vk_fmt),
                                          1u << ((tic[3] >> 3) & 7u), 1u, (tic[3] >> 10) & 7u,
                                          q_nmip, false, q_tmi, &q_stride);
                    sq.layer_stride = static_cast<uint64_t>(q_stride);
                    sq.min_mips = q_nmip;
                }
                const bool maybe_live_exact =
                    BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                    BloomMayContain(depth_va_bloom_, tex_gva);
                SurfaceMatch sm{};
                if (maybe_live_exact) {
                    sm = image_registry_.Find(sq);
                }
                if (!sm.matched && image_registry_.HasAnyCpuVa()) {
                    const uint64_t tcva = translate_ro(tex_gva);
                    if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                        sm = image_registry_.FindByCpuVa(tcva, sq);
                    }
                }
                bool skip_sm_to_tex_cache = false;
                if (sm.matched && sm.kind == SurfaceKind::Rt) {
                    const auto& prt = rt_pool_[sm.slot];
                    if ((tex_type == 1u || tex_type == 7u) && sm.slot < kMaxRtSlots &&
                        width >= 16u && height >= 16u &&
                        width <= prt.width && height <= prt.height &&
                        (width < prt.width || height < prt.height)) {
                        need_serial = 6u;
                        break;
                    }
                    const bool cached_no_promo =
                        (prt.promo_no_promote_rev == rt_struct_epoch_ &&
                         prt.promo_no_promote_tex_type == tex_type &&
                         prt.promo_no_promote_depth == depth &&
                         prt.promo_fallback_kind != 0u);
                    const bool elig_2d_arr =
                        (tex_type == 5u) &&
                        ((depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) ||
                         (depth > 24u && depth <= 128u && width <= 512u && height <= 512u));
                    const bool elig_cube =
                        ((tex_type == 3u || tex_type == 8u) && width == height &&
                         width >= 4u && width <= 512u && depth >= 1u && depth <= 4u);
                    if (cached_no_promo) {
                        if (prt.promo_fallback_kind == 2u) {
                            skip_sm_to_tex_cache = true;
                        }
                        // promo_fallback_kind == 1u: serial already verified single-layer 2D-Array RT fallback -> resolve sm in parallel!
                    } else if (tex_type == 5u && depth >= 2u && MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                        need_serial = 10u;
                        break;
                    } else if (elig_2d_arr) {
                        if (Has2DArrayPromoCandidate(tex_gva, width, height, depth, tic,
                                                     sq.want_vk_fmt, tic_fmt, srgb)) {
                            need_serial = 10u;
                            break;
                        }
                    } else if (elig_cube) {
                        if (HasCubePromoCandidate(tex_gva, width, height, depth, tex_type, tic,
                                                  sq.want_vk_fmt, tic_fmt)) {
                            need_serial = 10u;
                            break;
                        }
                        skip_sm_to_tex_cache = true;
                    } else if ((tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                               width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                        const uint32_t bh_2 = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_2 = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_2 = ((tic[3] >> 28) & 0xFu) + 1u;
                        const uint32_t bpp_2 = SurfaceFormatBpp(sq.want_vk_fmt);
                        if (nmip_2 >= 2u && nmip_2 <= 8u && bpp_2 > 0u) {
                            TegraMipLevelInfo tmi_2[16]{};
                            size_t stride_2 = 0u;
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_2, bh_2, 1u, tws_2, nmip_2, false, tmi_2, &stride_2);
                            if (HasMatchingSubMipRt(tex_gva, width, height, nmip_2, bpp_2, tmi_2,
                                                    sq.want_vk_fmt, tic_fmt)) {
                                need_serial = 10u;
                                break;
                            }
                        }
                    }
                }
                if (sm.matched && !skip_sm_to_tex_cache) {
                    const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                ? tegra::TicSampledCompType(tic[0]) : comp_type;
                    uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                    DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                    const CachedTexture* found = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/false,
                        b.tex_type == 3u, d.pass_index, sq.want_vk_fmt, tic_base_mip, tic_mip_count);
                    if (found != nullptr) {
                        draw_live_flags |= (sm.kind == SurfaceKind::Depth || is_depth_pool_tex(found)) ? 3u : 1u;
                        record_sm_slot(d.pass_index, sm);
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(found));
                        publish_tic(found, 1u);
                        continue;
                    }
                    // Every promotion, feedback or self-sampling hazard above
                    // still goes to the full ordered resolver. Do not expose
                    // a pending binding through the worker or shared TIC cache.
                    if (patch_views && pending.Append({sm, ViewOwner(sm), di,
                            static_cast<uint16_t>(&out_slot - db), static_cast<uint16_t>(swizzle_bits),
                            static_cast<uint8_t>(tic_fmt), static_cast<uint8_t>(reg_ct),
                            static_cast<uint8_t>(tic_base_mip), static_cast<uint8_t>(tic_mip_count),
                            b.tex_type == 3u, sq.want_vk_fmt})) {
                        draw_live_flags |= sm.kind == SurfaceKind::Depth ? 3u : 1u;
                        record_sm_slot(d.pass_index, sm);
                        continue;
                    }
                    need_serial = 11u;
                    break;
                } else if (HasGpuBakedBcCandidate(tex_gva, width, height, tic_fmt, tex_type)) {
                    need_serial = 13u;
                    break;
                } else if (image_registry_.MayOverlapAnyRt(tex_gva, 256ull << 20) &&
                           tex_type == 5u && depth >= 2u && depth <= 24u &&
                           width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t bh_a = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_a = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_a = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_a = SurfaceFormatBpp(sq.want_vk_fmt);
                    if (nmip_a <= 8u && bpp_a > 0u) {
                        TegraMipLevelInfo tmi[16]{};
                        size_t lyr_stride = 0u;
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_a, bh_a, 1u, tws_a, nmip_a, false, tmi, &lyr_stride);
                        if (lyr_stride > 0u &&
                            image_registry_.HasOverlappingRt(tex_gva,
                                                             tex_gva + static_cast<uint64_t>(depth) * lyr_stride,
                                                             0u, 0u, sq.want_vk_fmt, tic_fmt)) {
                            need_serial = 12u;
                            break;
                        }
                    }
                } else if (image_registry_.MayOverlapAnyRt(tex_gva, 64ull << 20) &&
                           (tex_type == 1u || tex_type == 7u) && ((tic[3] >> 28) & 0xFu) >= 1u &&
                           width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t bh_2 = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_2 = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_2 = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_2 = SurfaceFormatBpp(sq.want_vk_fmt);
                    if (nmip_2 >= 2u && nmip_2 <= 8u && bpp_2 > 0u) {
                        TegraMipLevelInfo tmi_2[16]{};
                        size_t stride_2 = 0u;
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_2, bh_2, 1u, tws_2, nmip_2, false, tmi_2, &stride_2);
                        if (HasMatchingSubMipRt(tex_gva, width, height, nmip_2, bpp_2, tmi_2,
                                                sq.want_vk_fmt, tic_fmt)) {
                            need_serial = 12u;
                            break;
                        }
                    }
                } else if (image_registry_.MayOverlapAnyRt(tex_gva, 64ull << 20) &&
                           (tex_type == 3u || tex_type == 8u) && width == height &&
                           width >= 4u && width <= 512u && depth >= 1u && depth <= 4u) {
                    const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_g = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_g = SurfaceFormatBpp(sq.want_vk_fmt);
                    TegraMipLevelInfo tmi[16]{};
                    size_t face_stride = 0u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &face_stride);
                    if (face_stride > 0u &&
                        image_registry_.HasOverlappingRt(tex_gva,
                                                         tex_gva + static_cast<uint64_t>(total_faces) * face_stride,
                                                         width, height, sq.want_vk_fmt, tic_fmt)) {
                        need_serial = 12u;
                        break;
                    }
                }
                const uint32_t min_mip = tic[7] & 0xFu;
                const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
                const bool maxwell_gob =
                    (dr.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                      ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                      ((srgb ? 1ull : 0ull) << 10) |
                                      ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                      ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                      ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                      ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                      ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                      ((maxwell_gob ? 1ull : 0ull) << 52);
                const auto* cached = tex_cache_.Find(tex_gva, width, height, vkey);
                if (cached == nullptr) {
                    const uint32_t hdr_ver_w = (tic[2] >> 21) & 7u;
                    const bool bl_w = (hdr_ver_w == 3u || hdr_ver_w == 4u);
                    const uint32_t max_3d_w = (ctx_ && ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
                    const bool is_bl_3d_w = (tex_type == 2u && depth >= 2u &&
                                             width <= max_3d_w && height <= max_3d_w && depth <= max_3d_w &&
                                             bl_w && !TextureCache::IsAstcTicFormat(tic_fmt));
                    if (tex_type == 5u && depth >= 2u) {
                        // Sparse 2D-Array: layer 0 may be unmapped; defer to serial resolver.
                    } else if (is_bl_3d_w) {
                        uint64_t contig = 0;
                        const uint64_t tcpu = tspan(tex_gva, &contig, wid, user);
                        if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull) {
                            const uint32_t bh_w = 1u << ((tic[3] >> 3) & 7u);
                            const uint32_t bd_w = 1u << ((tic[3] >> 6) & 7u);
                            const uint32_t tws_w = (tic[3] >> 10) & 7u;
                            const uint32_t mm_w = (tic[3] >> 28) & 0xFu;
                            uint64_t lin_b = 0ull, src_b = 0ull;
                            bool any_mapped = false;
                            if (TextureCache::EstimateVolumeBytes(width, height, depth, tic_fmt, comp_type, srgb,
                                                                  bh_w, bd_w, tws_w, mm_w, &lin_b, &src_b)) {
                                uint64_t off = 0ull;
                                while (off < src_b) {
                                    uint64_t pc = 0ull;
                                    const uint64_t cur_va = tex_gva + off;
                                    const uint64_t pcpu = tspan(cur_va, &pc, wid, user);
                                    if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull && pc > 0ull) {
                                        any_mapped = true;
                                        break;
                                    }
                                    uint64_t step = (pc > 0ull && pcpu < 0x100000ull)
                                                        ? pc
                                                        : (65536ull - (cur_va & 65535ull));
                                    if (step == 0ull) step = 65536ull;
                                    if (step >= src_b - off) break;
                                    off += step;
                                }
                            }
                            if (!any_mapped) {
                                publish_tic(kUnmappedTexSentinel, 0u);
                                continue;
                            }
                        }
                    } else {
                        uint64_t contig = 0;
                        const uint64_t tcpu = tspan(tex_gva, &contig, wid, user);
                        if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull) {
                            publish_tic(kUnmappedTexSentinel, 0u);
                            continue;
                        }
                        if (warm_sources)
                            sources.Add(tcpu, contig, width, height, tic_fmt, comp_type, srgb);
                    }
                    need_serial = 6u;
                    break;
                }
                const uint32_t cur_tex_f = static_cast<uint32_t>(gpu_submit_seq_);
                bool tex_dirty_check = cached->cpu_dirty_pending != 0u;
                if (!tex_dirty_check && (cached->track_cpu_dirty || cached->has_content_hash) &&
                    cached->created_frame != cur_tex_f &&
                    __atomic_load_n(&cached->last_dirty_check_frame, __ATOMIC_RELAXED) != cur_tex_f) {
                    if (!cached->track_cpu_dirty && cached->has_content_hash &&
                        HasDirtyPageTracking() && use_dirty_ring_ &&
                        cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20)) {
                        const uint32_t ldf = __atomic_load_n(&cached->last_dirty_check_frame, __ATOMIC_RELAXED);
                        const uint32_t since_f = (ldf != UINT32_MAX) ? ldf : cached->created_frame;
                        if (!WasGvaRangeDirtySinceWorker(tex_gva, cached->hash_bytes, since_f, tspan, wid, user)) {
                            __atomic_store_n(&cached->last_dirty_check_frame, cur_tex_f, __ATOMIC_RELAXED);
                        } else {
                            tex_dirty_check = true;
                        }
                    } else {
                        tex_dirty_check = true;
                    }
                }
                if (tex_dirty_check) {
                    need_serial = 7u;
                    break;
                }
                const CachedTexture* eff = (cached->view != VK_NULL_HANDLE)
                                               ? cached
                                               : ((tex_type == 2u && neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_);
                if (__builtin_expect(b.tex_type == 3u && eff->view_is_2d &&
                                         eff->view_2d_array == VK_NULL_HANDLE, 0)) {
                    need_serial = 7u;
                    break;
                }
                if (__builtin_expect(eff->min_lod_clamp != 0u, 0)) {
                    VkSampler cs = VK_NULL_HANDLE;
                    if (tsc_idx > 0 && has_tsc_pool) {
                        uint32_t tsc[8]{};
                        if (read_tsc_w(tsc_idx, tsc)) {
                            cs = tex_cache_.FindSampler(tsc, eff->min_lod_clamp);
                        } else {
                            cs = tex_cache_.FindClampedDefaultSampler(eff->min_lod_clamp);
                        }
                    } else {
                        cs = tex_cache_.FindClampedDefaultSampler(eff->min_lod_clamp);
                    }
                    if (cs == VK_NULL_HANDLE) { need_serial = 3u; break; }
                    out_slot.b = reinterpret_cast<uint64_t>(cs);
                }
                const uint8_t live_flag =
                    (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                     BloomMayContain(depth_va_bloom_, tex_gva))
                        ? 1u
                        : 0u;
                if (live_flag) draw_live_flags |= 1u;
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                publish_tic(eff, live_flag);
                }
                if (need_serial != 0u) break;
            }
            if (prof_w0) job_prof_par_w0_ns_[4] += platform::NowNs() - t_w0_tex0;
            if (need_serial != 0u) {
                pending.CancelDraw(view_begin);
                tex_needs_serial_[di] = need_serial;
            } else {
                if (!draw_writes_depth && (draw_live_flags & 2u) != 0u &&
                    d.pass_index < pass_has_depth_sample_.size()) {
                    __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                }
                if (pending.Size() != view_begin) {
                    tex_needs_serial_[di] = static_cast<uint8_t>(kPendingViewLane + wid);
                } else if (allow_bset_cache) {
                    const uint32_t ef = (epoch << 2) | (draw_live_flags & 3u);
                    l_bset[all_bset_h & (kWorkerBindSetSlots - 1u)] = {all_bset_h, di, ef};
                    if (can_tex_cache && !tex_cached) {
                        l_tbset[tex_bset_h & (kWorkerBindSetSlots - 1u)] = {tex_bset_h, di, ef};
                    }
                    prev_ok_di = di;
                    prev_ok_pid = d.pipeline_id;
                    prev_ok_pass = d.pass_index;
                    prev_ok_wd = draw_writes_depth;
                    prev_ok_live_flags = draw_live_flags;
                    prev_ok_tic_key = tic_pool_key;
                    prev_ok_tsc_key = tsc_pool_key;
                }
            }
        }
        sources.Publish([fastmem](uint64_t cpu, uint32_t size) {
            platform::PrefetchGuestRange(fastmem + cpu, size, /*priority=*/0u);
        });
    }
    worker_needs_bindings_[wid] = needs_bindings;
}

} // namespace mariachii::gpu
