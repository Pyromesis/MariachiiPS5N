// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

// Keep compiled pipelines. A repeat of one frame has no dependency on its own output.
void gpu::ParallelRecorder::ResetReplayState(const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*), void* user) {
    CompleteSlotFence(0);
    CompleteSlotFence(1);
    for (uint32_t s = 1; s + 2 < kMaxRtSlots; ++s) if (rt_pool_[s].image) RetireRtSlot(s, 0);
    for (uint32_t s = kMaxRtSlots; s < kAllocatedRtSlots; ++s) if (rt_pool_[s].image) RetireRtSlot(s, 0);
    for (uint32_t s = 0; s < kMaxDepthSlots; ++s) if (depth_pool_[s].image) DestroyDepthSlot(s);
    for (uint32_t s = 0; s < kMaxVolSlots; ++s) if (vol_pool_[s].image) DestroyVolSlot(s);
    for (uint32_t s = 0; s < kMaxRtCropSlots; ++s) if (rt_crop_pool_[s].image) DestroyRtCropSlot(s);
    pending_rt_crop_copies_.clear();
    PurgeForSceneTransition(fastmem, translate, user);
    ResetSsboPoolSafe(fastmem, translate, user);
    ResetBindlessHeapState();
    wsi_frames_presented_ = 0;
    gpu_submit_seq_ = 0;
    last_scene_transition_frame_ = 0;
}

gpu::ParallelRecorder::AliasingTortureInfo gpu::ParallelRecorder::InjectReplayAliasingTorture(
    const gpu::MframeData& mf, const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*),
    void* user, uint64_t (*translate_span)(uint64_t, uint64_t*, void*)) {
    AliasingTortureInfo info{};
    // 1. Inject an unrendered placeholder Rt (last_render_frame = 0) at a live depth_pool_ VA.
    uint64_t depth_va = 0ull;
    uint32_t depth_w = 1280u, depth_h = 720u;
    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va != 0ull) {
            depth_va = depth_pool_[ds].zeta_va;
            depth_w = depth_pool_[ds].width ? depth_pool_[ds].width : depth_w;
            depth_h = depth_pool_[ds].height ? depth_pool_[ds].height : depth_h;
            break;
        }
    }
    if (depth_va == 0ull) {
        for (const auto& p : mf.passes) {
            if (p.zeta_va != 0ull && p.width > 0u && p.height > 0u) {
                depth_va = p.zeta_va;
                depth_w = p.zeta_width ? p.zeta_width : p.width;
                depth_h = p.zeta_height ? p.zeta_height : p.height;
                break;
            }
        }
    }
    if (depth_va != 0ull) {
        bool already_rt = false;
        for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].image != VK_NULL_HANDLE && rt_pool_[s].rt_va == depth_va) {
                already_rt = true;
                break;
            }
        }
        if (!already_rt) {
            for (uint32_t s = 1u; s + 4u < kMaxRtSlots; ++s) {
                if (rt_pool_[s].image == VK_NULL_HANDLE) {
                    if (EnsureRtSlotSize(s, depth_w, depth_h, VK_FORMAT_R32_SFLOAT, /*allow_pool_evict=*/false)) {
                        rt_pool_[s].rt_va = depth_va;
                        rt_pool_[s].rt_cpu_va = translate ? translate(depth_va, user) : 0ull;
                        rt_pool_[s].ever_rendered = false;
                        rt_pool_[s].used_this_frame = false;
                        rt_pool_[s].last_render_frame = 0ull;
                        rt_pool_[s].last_used_frame = 1ull;
                        if (s + 1u > rt_pool_active_) rt_pool_active_ = s + 1u;
                        BloomInsert(rt_va_bloom_, depth_va);
                        info.rt_alias_va = depth_va;
                        info.injected_rt = true;
                    }
                    break;
                }
            }
        }
    }
    // 2. Inject a stale zeroed dormant gpu_written SSBO over a non-SSBO CPU-uploaded VB VA.
    uint64_t vb_va = 0ull;
    for (size_t di = 0; di < mf.draws.size() && di < mf.draw_res.size() && vb_va == 0ull; ++di) {
        const auto& dr = mf.draw_res[di];
        uint32_t vm = dr.vb_valid_mask & static_cast<uint16_t>(~dr.vb_in_ssbo_mask);
        while (vm != 0u) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
            vm &= vm - 1u;
            const uint64_t cand = dr.vb_gpu_va[s];
            if (cand < 0x100000ull) continue;
            bool overlaps_existing = false;
            for (const auto& e : ssbo_entries_) {
                if (e.size == 0u || !e.gpu_written) continue;
                if (cand < e.guest_va + e.size && cand + 4096ull > e.guest_va) {
                    overlaps_existing = true;
                    break;
                }
            }
            if (overlaps_existing) continue;
            uint64_t sp = 0ull;
            const uint64_t cva = translate_span ? translate_span(cand, &sp, user) : 0ull;
            if (cva < 0x100000ull || sp < 256u) continue;
            bool has_nz = false;
            const size_t chk = std::min<size_t>(static_cast<size_t>(sp), 4096u);
            for (size_t k = 0; k < chk; ++k) {
                if (fastmem[cva + k] != 0u) { has_nz = true; break; }
            }
            if (has_nz) {
                vb_va = cand;
                break;
            }
        }
    }
    if (vb_va != 0ull) {
        if (gpu_submit_seq_ < 200ull) {
            const uint64_t delta = 200ull - gpu_submit_seq_;
            const uint32_t delta32 = static_cast<uint32_t>(delta);
            gpu_submit_seq_ = 200ull;
            for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
                if (rt_pool_[s].image == VK_NULL_HANDLE) continue;
                if (info.injected_rt && rt_pool_[s].rt_va == info.rt_alias_va && !rt_pool_[s].ever_rendered) continue;
                if (rt_pool_[s].last_used_frame > 0ull) rt_pool_[s].last_used_frame += delta;
                if (rt_pool_[s].last_render_frame > 0ull) rt_pool_[s].last_render_frame += delta;
                if (rt_pool_[s].scheduled_render_frame > 0ull) rt_pool_[s].scheduled_render_frame += delta;
            }
            for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].last_used_frame > 0ull) {
                    depth_pool_[ds].last_used_frame += delta;
                }
            }
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                if (vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].last_used_frame > 0ull) {
                    vol_pool_[vs].last_used_frame += delta;
                }
            }
            for (auto& se : ssbo_entries_) {
                if (se.size == 0u || se.guest_va == 0ull) continue;
                if (se.last_used_frame > 0u) se.last_used_frame += delta32;
                if (se.last_gpu_write_frame > 0u) se.last_gpu_write_frame += delta32;
                if (se.last_checked_frame > 0u) se.last_checked_frame += delta32;
                if (se.last_presync_frame > 0u) se.last_presync_frame += delta32;
                if (se.last_upload_frame[0] > 0u) se.last_upload_frame[0] += delta32;
                if (se.last_upload_frame[1] > 0u) se.last_upload_frame[1] += delta32;
            }
        }
        const uint64_t hva = TestEnsureGwSsbo(fastmem, vb_va, 4096u, translate, user, translate_span, true);
        if (hva != 0ull) {
            for (auto& e : ssbo_entries_) {
                if (e.gpu_written && e.guest_va == vb_va && e.size >= 4096u) {
                    std::memset(ssbo_pool_.MappedBase() + e.host_off[e.active_slot], 0, e.size);
                    ssbo_pool_.FlushWritten();
                    std::fill(e.shadow_words.begin(), e.shadow_words.end(), 0u);
                    std::fill(e.gpu_words.begin(), e.gpu_words.end(), 0u);
                    std::fill(e.shadow_flags.begin(), e.shadow_flags.end(), static_cast<uint8_t>(0u));
                    for (auto& bh : e.block_hashes) bh.valid = false;
                    e.last_used_frame = 1u;
                    e.last_gpu_write_frame = 1u;
                    e.last_checked_frame = 1u;
                    e.last_presync_frame = 1u;
                    e.cpu_no_access = false;
                    RefreshGpuWrittenRanges();
                    info.ssbo_alias_va = vb_va;
                    info.injected_ssbo = true;
                    break;
                }
            }
        }
    }
    return info;
}


namespace mariachii::replay_detail {

PixelDiffStats ComputePixelDiffStats(const uint32_t* a, VkFormat afmt, const uint32_t* b, VkFormat bfmt, size_t n) {
    PixelDiffStats st{};
    if (!a || !b || n == 0u) return st;
    const bool a_bgra = (afmt == VK_FORMAT_B8G8R8A8_UNORM || afmt == VK_FORMAT_B8G8R8A8_SRGB);
    const bool b_bgra = (bfmt == VK_FORMAT_B8G8R8A8_UNORM || bfmt == VK_FORMAT_B8G8R8A8_SRGB);
    uint64_t sum_abs = 0ull;
    uint64_t gt20 = 0ull;
    uint64_t w_a = 0ull, w_b = 0ull;
    uint32_t mx = 0u;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t pa = a[i], pb = b[i];
        const int ar = static_cast<int>(a_bgra ? ((pa >> 16) & 0xFFu) : (pa & 0xFFu));
        const int ag = static_cast<int>((pa >> 8) & 0xFFu);
        const int ab = static_cast<int>(a_bgra ? (pa & 0xFFu) : ((pa >> 16) & 0xFFu));
        const int br = static_cast<int>(b_bgra ? ((pb >> 16) & 0xFFu) : (pb & 0xFFu));
        const int bg = static_cast<int>((pb >> 8) & 0xFFu);
        const int bb = static_cast<int>(b_bgra ? (pb & 0xFFu) : ((pb >> 16) & 0xFFu));
        const uint32_t dr = static_cast<uint32_t>(std::abs(ar - br));
        const uint32_t dg = static_cast<uint32_t>(std::abs(ag - bg));
        const uint32_t db = static_cast<uint32_t>(std::abs(ab - bb));
        sum_abs += dr + dg + db;
        const uint32_t pm = std::max(dr, std::max(dg, db));
        if (pm > mx) mx = pm;
        if (pm > 20u) ++gt20;
        if (ar > 245 && ag > 245 && ab > 245) ++w_a;
        if (br > 245 && bg > 245 && bb > 245) ++w_b;
    }
    st.mae = static_cast<double>(sum_abs) / (static_cast<double>(n) * 3.0);
    st.max_ch = mx;
    st.diff_gt20_pct = (static_cast<double>(gt20) * 100.0) / static_cast<double>(n);
    st.white_gt245_pct = (static_cast<double>(w_b) * 100.0) / static_cast<double>(n);
    const double wa_pct = (static_cast<double>(w_a) * 100.0) / static_cast<double>(n);
    st.white_delta_pct = std::fabs(st.white_gt245_pct - wa_pct);
    return st;
}


SeqFlickerStats ComputeSeqFlickerStats(const std::vector<std::vector<uint32_t>>& frames, VkFormat fmt) {
    SeqFlickerStats out{};
    const size_t nf = frames.size();
    if (nf < 2u || frames[0].empty()) return out;
    const size_t np = frames[0].size();
    const bool bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    std::vector<double> mean_luma(nf, 0.0);
    auto unpack_rgb = [&](uint32_t p, int& r, int& g, int& b) {
        r = static_cast<int>(bgra ? ((p >> 16) & 0xFFu) : (p & 0xFFu));
        g = static_cast<int>((p >> 8) & 0xFFu);
        b = static_cast<int>(bgra ? (p & 0xFFu) : ((p >> 16) & 0xFFu));
    };
    double lmin = 1e9, lmax = -1e9;
    double even_sum = 0.0, odd_sum = 0.0;
    size_t even_n = 0u, odd_n = 0u;
    for (size_t f = 0; f < nf; ++f) {
        double lsum = 0.0;
        const auto& px = frames[f];
        for (size_t i = 0; i < np; ++i) {
            int r, g, b;
            unpack_rgb(px[i], r, g, b);
            lsum += 0.299 * r + 0.587 * g + 0.114 * b;
        }
        mean_luma[f] = lsum / static_cast<double>(np);
        if (mean_luma[f] < lmin) lmin = mean_luma[f];
        if (mean_luma[f] > lmax) lmax = mean_luma[f];
        if ((f & 1u) == 0u) { even_sum += mean_luma[f]; ++even_n; }
        else { odd_sum += mean_luma[f]; ++odd_n; }
    }
    out.luma_range = (lmax >= lmin) ? (lmax - lmin) : 0.0;
    if (even_n && odd_n) out.even_odd = std::fabs(even_sum / even_n - odd_sum / odd_n);
    double tmae_sum = 0.0;
    for (size_t f = 1u; f < nf; ++f) {
        const auto s = ComputePixelDiffStats(frames[f - 1u].data(), fmt, frames[f].data(), fmt, np);
        tmae_sum += s.mae;
    }
    out.tmae = tmae_sum / static_cast<double>(nf - 1u);
    if (nf >= 3u) {
        uint32_t alt = 0u;
        for (size_t i = 0; i < np; ++i) {
            bool is_alt = true;
            int prev_dir = 0;
            for (size_t f = 1u; f < nf; ++f) {
                int r0, g0, b0, r1, g1, b1;
                unpack_rgb(frames[f - 1u][i], r0, g0, b0);
                unpack_rgb(frames[f][i], r1, g1, b1);
                const double d = (0.299 * (r1 - r0)) + (0.587 * (g1 - g0)) + (0.114 * (b1 - b0));
                if (std::fabs(d) <= 20.0) { is_alt = false; break; }
                const int dir = (d > 0.0) ? 1 : -1;
                if (prev_dir != 0 && dir == prev_dir) { is_alt = false; break; }
                prev_dir = dir;
            }
            if (is_alt) ++alt;
        }
        out.alt_px = alt;
    }
    return out;
}


bool ReplayFromStage1(const gpu::MframeStage1Data& s1, gpu::GmmuTable& gmmu, uint8_t* fastmem,
                      size_t arena_size, gpu::ParallelRecorder& rec, uint32_t ubo_slot,
                      gpu::MframeData& mf, gpu::Stage1FrontEnd* fe, bool restore_snap,
                      bool profile) {
    if (!fe || s1.Empty()) return false;
    struct MapCtx {
        gpu::GmmuTable* gmmu;
        uint8_t* fm;
        size_t sz;
        std::unordered_set<uint64_t> sem_first_pages;
    } mctx{&gmmu, fastmem, arena_size, {}};
    for (const auto& m : mf.gmmu_maps) {
        if (m.size == 0x2000ull) {
            mctx.sem_first_pages.insert(m.gpu_va & ~0xFFFull);
            if (m.cpu_va >= 0x100000ull) mctx.sem_first_pages.insert(m.cpu_va & ~0xFFFull);
        }
    }
    fe->SetSemFirstPageCallback(
        [](uint64_t gva, void* u) -> bool {
            const auto* c = static_cast<const MapCtx*>(u);
            if (c->sem_first_pages.count(gva & ~0xFFFull) != 0u) return true;
            const uint64_t cva = c->gmmu->TranslateMapped(gva);
            return cva >= 0x100000ull && c->sem_first_pages.count(cva & ~0xFFFull) != 0u;
        },
        &mctx);
    fe->SetGpuVaMapper(
        [](uint64_t gva, void* u) -> uint8_t* {
            auto* c = static_cast<MapCtx*>(u);
            const uint64_t cva = c->gmmu->TranslateMapped(gva);
            return (cva >= 0x100000ull && cva < c->sz) ? (c->fm + cva) : nullptr;
        },
        &mctx);
    fe->SetGpuVaSpanMapper(
        [](uint64_t gva, uint64_t* out_c, void* u) -> uint8_t* {
            auto* c = static_cast<MapCtx*>(u);
            uint64_t sp = 0ull;
            const uint64_t cva = c->gmmu->TranslateSpan(gva, &sp);
            if (cva < 0x100000ull || cva >= c->sz || sp == 0ull) {
                if (out_c) *out_c = 0ull;
                return nullptr;
            }
            if (out_c) *out_c = std::min<uint64_t>(sp, c->sz - cva);
            return c->fm + cva;
        },
        &mctx);
    uint64_t bloom[gpu::ParallelRecorder::kGwBloomWords]{};
    bool bloom_all = false;
    uint64_t lo = 0ull, hi = 0ull;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    rec.CopyGpuWrittenFilter(bloom, &bloom_all, &lo, &hi, ranges, false);
    fe->SetGpuWrittenFilter(bloom, bloom_all, lo, hi, ranges.data(), ranges.size());
    if (restore_snap && !fe->RestoreStateSnapshot(s1.snapshot)) return false;
    if (profile) fe->RequestProfileNextFrame();
    fe->BeginFrame(ubo_slot);
    for (const auto& pb : s1.pushbufs) {
        fe->SelectChannel(pb.channel_id);
        fe->ProcessPushbuffer(pb.words.data(), pb.words.size(), pb.base_gpu_va, pb.next_hdr);
    }
    fe->EndFrame();
    rec.UboRing().FlushWritten();

    const size_t rec_p = mf.passes.size();
    const size_t rec_d = mf.draws.size();
    const size_t rec_c = mf.computes.size();
    const size_t rec_cp = mf.gpu_copies.size();
    gpu::Stage1FrontEnd::FrameArena fa{};
    fe->ExchangeFrame(fa);
    if (!fa.invalidations.empty()) {
        rec.ClearNativeOrderRanges(fa.invalidations.data(), fa.invalidations.size());
    }
    if (!fa.cpu_tex_uploads.empty()) {
        rec.ClearNativeOrderRanges(fa.cpu_tex_uploads.data(), fa.cpu_tex_uploads.size());
    }
    if (!fa.native_order_writes.empty()) {
        rec.MarkNativeOrderRanges(fa.native_order_writes.data(), fa.native_order_writes.size());
    }
    std::printf("replay: from-stage1 parsed passes=%zu(rec=%zu) draws=%zu(rec=%zu) comps=%zu(rec=%zu) copies=%zu(rec=%zu)\n",
                fa.passes.size(), rec_p, fa.draws.size(), rec_d,
                fa.computes.size(), rec_c, fa.copies.size(), rec_cp);
    if (std::getenv("MARIACHII_S1_DIFF")) {
        size_t diff_passes = 0, diff_draws = 0, diff_state = 0, diff_res = 0, diff_cbuf = 0, diff_cbuf_bytes = 0, diff_comp = 0;
        const size_t np = std::min(fa.passes.size(), mf.passes.size());
        for (size_t pi = 0; pi < np; ++pi) {
            if (std::memcmp(&fa.passes[pi], &mf.passes[pi], sizeof(fa.passes[pi])) != 0) {
                if (diff_passes < 10) {
                    const auto& pa = fa.passes[pi];
                    const auto& pb = mf.passes[pi];
                    std::printf("  S1_DIFF pass[%zu] %ux%u/%ux%u rt=%llx/%llx z=%llx/%llx d=%u/%u clr=%u/%u\n",
                                pi, pa.width, pa.height, pb.width, pb.height,
                                (unsigned long long)pa.rt_va, (unsigned long long)pb.rt_va,
                                (unsigned long long)pa.zeta_va, (unsigned long long)pb.zeta_va,
                                pa.draw_count, pb.draw_count, pa.rt_clear_mask, pb.rt_clear_mask);
                }
                ++diff_passes;
            }
        }
        const uint64_t ubo_base_va = rec.UboRing().GpuBase();
        const uint8_t* ubo_base_cpu = rec.UboRing().MappedBase();
        const size_t nd = std::min(fa.draws.size(), mf.draws.size());
        for (size_t di = 0; di < nd; ++di) {
            const auto& a = fa.draws[di];
            const auto& b = mf.draws[di];
            if (a.pass_index != b.pass_index || a.vertex_count != b.vertex_count ||
                a.instance_count != b.instance_count || a.first_vertex != b.first_vertex ||
                a.first_instance != b.first_instance || a.vs_gpu_va != b.vs_gpu_va ||
                a.fs_gpu_va != b.fs_gpu_va || a.topology != b.topology || a.draw_flags != b.draw_flags) {
                if (diff_draws < 10) {
                    std::printf("  S1_DIFF draw[%zu] pass=%u/%u vcnt=%u/%u inst=%u/%u first=%u/%u topo=%u/%u flg=%x/%x vs=%llx/%llx fs=%llx/%llx\n",
                                di, a.pass_index, b.pass_index, a.vertex_count, b.vertex_count,
                                a.instance_count, b.instance_count, a.first_vertex, b.first_vertex,
                                a.topology, b.topology, a.draw_flags, b.draw_flags,
                                (unsigned long long)a.vs_gpu_va, (unsigned long long)b.vs_gpu_va,
                                (unsigned long long)a.fs_gpu_va, (unsigned long long)b.fs_gpu_va);
                }
                ++diff_draws;
            }
            if (di < fa.resources.size() && di < mf.draw_res.size()) {
                const auto& ra = fa.resources[di];
                const auto& rb = mf.draw_res[di];
                if ((ra.state != nullptr) != (rb.state != nullptr) ||
                    (ra.state && rb.state && std::memcmp(ra.state, rb.state, sizeof(*ra.state)) != 0)) {
                    if (diff_state < 10) {
                        std::printf("  S1_DIFF state[%zu] pass=%u\n", di, a.pass_index);
                        if (ra.state && rb.state) {
                            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(ra.state);
                            const uint8_t* p2 = reinterpret_cast<const uint8_t*>(rb.state);
                            for (size_t off = 0; off < sizeof(*ra.state); ++off) {
                                if (p1[off] != p2[off]) {
                                    std::printf("    first byte diff at off=%zu got=0x%02x rec=0x%02x\n", off, p1[off], p2[off]);
                                    break;
                                }
                            }
                        }
                    }
                    ++diff_state;
                }
                bool res_bad = (ra.vb_valid_mask != rb.vb_valid_mask || ra.ib_gpu_va != rb.ib_gpu_va ||
                                ra.indirect_gpu_va != rb.indirect_gpu_va || ra.tic_pool_va != rb.tic_pool_va ||
                                std::memcmp(ra.vb_gpu_va, rb.vb_gpu_va, sizeof(ra.vb_gpu_va)) != 0);
                for (uint32_t st = 0; st < 5u; ++st) {
                    for (uint32_t sl = 0; sl < 18u; ++sl) {
                        const auto ca = ra.GetCbufSlot(st, sl);
                        const auto cb = rb.GetCbufSlot(st, sl);
                        if (ca.guest_va != cb.guest_va || ca.size != cb.size) {
                            res_bad = true;
                            if (diff_res < 10) {
                                std::printf("  S1_DIFF res[%zu] pass=%u cbuf[%u][%u] gva=%llx/%llx sz=%u/%u\n",
                                            di, a.pass_index, st, sl,
                                            (unsigned long long)ca.guest_va, (unsigned long long)cb.guest_va,
                                            ca.size, cb.size);
                            }
                        }
                        if (ca.has_valid && cb.has_valid && ca.guest_va == cb.guest_va &&
                            ca.size == cb.size && ca.size > 0u && ubo_base_cpu != nullptr) {
                            const uint64_t off_a = ca.host_va - ubo_base_va;
                            const uint64_t off_b = cb.host_va - (mf.hdr.orig_ubo_base + mf.hdr.ubo_slot_start);
                            const uint32_t cmp_sz = std::min<uint32_t>(ca.size, 4096u);
                            if (off_a + cmp_sz <= rec.UboRing().Capacity() &&
                                off_b + cmp_sz <= mf.ubo_slice.size() &&
                                std::memcmp(ubo_base_cpu + off_a, mf.ubo_slice.data() + off_b, cmp_sz) != 0) {
                                if (diff_cbuf_bytes < 10) {
                                    uint32_t first_off = 0, va_w = 0, vb_w = 0;
                                    for (uint32_t k = 0; k + 4 <= cmp_sz; k += 4) {
                                        std::memcpy(&va_w, ubo_base_cpu + off_a + k, 4);
                                        std::memcpy(&vb_w, mf.ubo_slice.data() + off_b + k, 4);
                                        if (va_w != vb_w) { first_off = k; break; }
                                    }
                                    std::printf("  S1_DIFF ubo_bytes draw[%zu] pass=%u st=%u sl=%u gva=%llx sz=%u first_off=0x%x got=0x%08x rec=0x%08x\n",
                                                di, a.pass_index, st, sl,
                                                (unsigned long long)ca.guest_va, ca.size,
                                                first_off, va_w, vb_w);
                                }
                                ++diff_cbuf_bytes;
                            }
                        } else if (ca.has_valid != cb.has_valid) {
                            ++diff_cbuf;
                        }
                    }
                }
                if (res_bad) ++diff_res;
            }
        }
        const size_t nc = std::min(fa.computes.size(), mf.computes.size());
        for (size_t ci = 0; ci < nc; ++ci) {
            const auto& ca = fa.computes[ci];
            const auto& cb = mf.computes[ci];
            if (ca.code_va != cb.code_va || ca.grid[0] != cb.grid[0] || ca.grid[1] != cb.grid[1] ||
                ca.grid[2] != cb.grid[2] || std::memcmp(ca.guest_cbuf_va, cb.guest_cbuf_va, sizeof(ca.guest_cbuf_va)) != 0) {
                if (diff_comp < 10) {
                    std::printf("  S1_DIFF comp[%zu] code=%llx/%llx grid=%ux%ux%u/%ux%ux%u\n",
                                ci, (unsigned long long)ca.code_va, (unsigned long long)cb.code_va,
                                ca.grid[0], ca.grid[1], ca.grid[2], cb.grid[0], cb.grid[1], cb.grid[2]);
                }
                ++diff_comp;
            }
        }
        if (std::strcmp(std::getenv("MARIACHII_S1_DIFF"), "2") == 0) {
            for (size_t ci = 0; ci < fa.computes.size(); ++ci) {
                const auto& ca = fa.computes[ci];
                std::printf("  S1_CS[%zu] bp=%u code=0x%llx grid=(%u,%u,%u) blk=(%u,%u,%u) smem=%u ind=0x%llx c0=0x%llx(%u)\n",
                            ci, ca.before_pass_index, (unsigned long long)ca.code_va,
                            ca.grid[0], ca.grid[1], ca.grid[2], ca.block[0], ca.block[1], ca.block[2],
                            ca.shared_mem, (unsigned long long)ca.indirect_gpu_va,
                            (unsigned long long)ca.guest_cbuf_va[0], ca.cbuf_size[0]);
            }
        }
        std::printf("replay: S1_DIFF summary passes=%zu draws=%zu state=%zu res=%zu cbuf_pres=%zu cbuf_bytes=%zu comps=%zu\n",
                    diff_passes, diff_draws, diff_state, diff_res, diff_cbuf, diff_cbuf_bytes, diff_comp);
    }
    if (!mf.vertex_slices.empty()) {
        struct VbMapped { uint64_t off; int32_t bias; };
        struct IbKey {
            uint64_t va; uint32_t first;
            bool operator==(const IbKey& o) const { return va == o.va && first == o.first; }
        };
        struct IbHash {
            size_t operator()(const IbKey& k) const { return k.va ^ (static_cast<uint64_t>(k.first) * 0x9e3779b97f4a7c15ull); }
        };
        struct IbMapped { uint64_t off; uint32_t fmt; };
        std::unordered_map<uint64_t, VbMapped> vb_map;
        std::unordered_map<IbKey, IbMapped, IbHash> ib_map;
        std::unordered_map<uint64_t, uint64_t> ind_map;
        vb_map.reserve(mf.draw_res.size() * 2u);
        ib_map.reserve(mf.draw_res.size());
        for (const auto& odr : mf.draw_res) {
            uint32_t vm = odr.vb_valid_mask & static_cast<uint16_t>(~odr.vb_in_ssbo_mask);
            while (vm) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                if (odr.vb_gpu_va[s] && odr.host_vb_off[s] != UINT64_MAX)
                    vb_map.try_emplace(odr.vb_gpu_va[s], VbMapped{odr.host_vb_off[s], odr.vb_vertex_bias});
            }
            if (odr.indexed && !odr.ib_in_ssbo && odr.ib_gpu_va && odr.host_ib_off != UINT64_MAX)
                ib_map.try_emplace(IbKey{odr.ib_gpu_va, odr.ib_first}, IbMapped{odr.host_ib_off, odr.ib_format});
            if (odr.indirect_gpu_va && !odr.indirect_in_ssbo && odr.host_indirect_off != UINT64_MAX)
                ind_map.try_emplace(odr.indirect_gpu_va, odr.host_indirect_off);
        }
        for (size_t di = 0; di < fa.resources.size(); ++di) {
            auto& ndr = fa.resources[di];
            const auto* odr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
            uint32_t vm = ndr.vb_valid_mask;
            while (vm) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                if (odr && (odr->vb_valid_mask & (1u << s)) && !(odr->vb_in_ssbo_mask & (1u << s)) &&
                    odr->vb_gpu_va[s] == ndr.vb_gpu_va[s] && odr->host_vb_off[s] != UINT64_MAX) {
                    ndr.host_vb_off[s] = odr->host_vb_off[s];
                    ndr.vb_vertex_bias = odr->vb_vertex_bias;
                } else if (auto it = vb_map.find(ndr.vb_gpu_va[s]); it != vb_map.end()) {
                    ndr.host_vb_off[s] = it->second.off;
                    if (ndr.vb_vertex_bias == 0) ndr.vb_vertex_bias = it->second.bias;
                }
            }
            if (ndr.indexed && ndr.ib_gpu_va) {
                if (odr && odr->indexed && !odr->ib_in_ssbo &&
                    odr->ib_gpu_va == ndr.ib_gpu_va && odr->ib_first == ndr.ib_first &&
                    odr->host_ib_off != UINT64_MAX) {
                    ndr.host_ib_off = odr->host_ib_off;
                    ndr.ib_format = odr->ib_format;
                } else if (auto it = ib_map.find(IbKey{ndr.ib_gpu_va, ndr.ib_first}); it != ib_map.end()) {
                    ndr.host_ib_off = it->second.off;
                    ndr.ib_format = it->second.fmt;
                }
            }
            if (ndr.indirect_gpu_va) {
                if (odr && !odr->indirect_in_ssbo && odr->indirect_gpu_va == ndr.indirect_gpu_va &&
                    odr->host_indirect_off != UINT64_MAX) {
                    ndr.host_indirect_off = odr->host_indirect_off;
                } else if (auto it = ind_map.find(ndr.indirect_gpu_va); it != ind_map.end()) {
                    ndr.host_indirect_off = it->second;
                }
            }
        }
    }
    mf.passes = std::move(fa.passes);
    mf.draws = std::move(fa.draws);
    mf.draw_res = std::move(fa.resources);
    mf.arenas.Swap(fa.arenas);
    mf.computes = std::move(fa.computes);
    mf.gpu_copies = std::move(fa.copies);
    mf.inline_data = std::move(fa.inline_data);
    mf.spans = std::move(fa.spans);
    mf.queries = std::move(fa.queries);
    const bool keep_recorded_tic_tsc =
        !mf.tic_tsc_snaps.Empty() &&
        (mf.tic_tsc_snaps.draw_tic_snap.empty() ||
         mf.tic_tsc_snaps.draw_tic_snap.size() == mf.draws.size()) &&
        (mf.tic_tsc_snaps.comp_tic_snap.empty() ||
         mf.tic_tsc_snaps.comp_tic_snap.size() == mf.computes.size());
    if (!keep_recorded_tic_tsc) {
        mf.tic_tsc_snaps = {};
        if (!fa.tic_tsc_snaps.Empty()) {
            mf.tic_tsc_snaps.tic_bytes = std::move(fa.tic_tsc_snaps.tic_bytes);
            mf.tic_tsc_snaps.tic_snaps.reserve(fa.tic_tsc_snaps.tic_snaps.size());
            for (const auto& d : fa.tic_tsc_snaps.tic_snaps)
                mf.tic_tsc_snaps.tic_snaps.push_back({d.pool_va, d.offset, d.entry_count});
            mf.tic_tsc_snaps.draw_tic_snap = std::move(fa.tic_tsc_snaps.draw_tic_snap);
            mf.tic_tsc_snaps.comp_tic_snap = std::move(fa.tic_tsc_snaps.comp_tic_snap);
            mf.tic_tsc_snaps.tsc_bytes = std::move(fa.tic_tsc_snaps.tsc_bytes);
            mf.tic_tsc_snaps.tsc_snaps.reserve(fa.tic_tsc_snaps.tsc_snaps.size());
            for (const auto& d : fa.tic_tsc_snaps.tsc_snaps)
                mf.tic_tsc_snaps.tsc_snaps.push_back({d.pool_va, d.offset, d.entry_count});
            mf.tic_tsc_snaps.draw_tsc_snap = std::move(fa.tic_tsc_snaps.draw_tsc_snap);
            mf.tic_tsc_snaps.comp_tsc_snap = std::move(fa.tic_tsc_snaps.comp_tsc_snap);
        }
    }
    return true;
}


bool WritePng(const char* path, const uint32_t* px, uint32_t w, uint32_t h, VkFormat fmt) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info) {
        if (png) png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    std::vector<uint8_t> row(static_cast<size_t>(w) * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t* s = px + static_cast<size_t>(y) * w;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t v = s[x];
            const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
            const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
            const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
            row[x * 3u + 0u] = is_bgra ? c2 : c0;
            row[x * 3u + 1u] = c1;
            row[x * 3u + 2u] = is_bgra ? c0 : c2;
        }
        png_write_row(png, row.data());
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}


} // namespace mariachii::replay_detail
