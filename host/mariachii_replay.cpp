// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Native Linux Single-Frame Vulkan Replay Tool (`mariachii-replay`)
// Loads a `.mframe` captured live from PS5 Pro and replays the full Stage 2 ParallelRecorder
// pipeline locally on Linux Vulkan. Warm runs reuse the device and caches.

#include "gpu/capture_reads.h"
#include "gpu/gmmu_table.h"
#include "gpu/mframe.h"
#include "replay_diagnostics.h"
#include "cpu_dirty_tex_test.h"
#include "cubemap_copy_test.h"
#include "replay_history_test.h"
#include "replay_targets.h"
#include <sys/wait.h>
#include <unistd.h>
#include "gpu/parallel_recorder.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/test_shaders.h"
#include "gpu/vk_context.h"
#include "platform/ps5/log.h"
#include "shader/compiler_interface.h"
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <png.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mariachii;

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

namespace {

bool WritePng(const char* path, const uint32_t* px, uint32_t w, uint32_t h, VkFormat fmt);

struct PixelDiffStats {
    double mae = 0.0;
    uint32_t max_ch = 0u;
    double diff_gt20_pct = 0.0;
    double white_gt245_pct = 0.0;
    double white_delta_pct = 0.0;
};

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

struct SeqFlickerStats {
    double luma_range = 0.0;
    double even_odd = 0.0;
    double tmae = 0.0;
    uint32_t alt_px = 0u;
};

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

std::string SeqFramePngPath(const char* base_png, size_t frame_idx) {
    std::string s(base_png ? base_png : "/tmp/replay.png");
    const size_t dot = s.rfind('.');
    const size_t slash = s.rfind('/');
    char tag[32];
    std::snprintf(tag, sizeof(tag), "_f%02zu", frame_idx);
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return s.substr(0, dot) + tag + s.substr(dot);
    }
    return s + tag + ".png";
}

bool ReplayFromStage1(const gpu::MframeStage1Data& s1, gpu::GmmuTable& gmmu, uint8_t* fastmem,
                      size_t arena_size, gpu::ParallelRecorder& rec, uint32_t ubo_slot,
                      gpu::MframeData& mf, gpu::Stage1FrontEnd* fe, bool restore_snap,
                      bool profile = false) {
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

// Seed read-only v4 SSBO snapshots into fastmem BEFORE applying mf.pages so
// clean RO SSBOs whose guest pages were skipped by PS5 dirty-page tracking
// remain coherent on Frame 1+ (--repeat-live / .mseq) without ever overwriting
// captured guest mf.pages or GPU-written (kStorageWritten) CPU aliases.
static void SeedReadOnlySsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
                                             const gpu::GmmuTable& gmmu,
                                             const std::vector<gpu::MframeData::SsboPatch>& patches) {
    for (const auto& b : patches) {
        if ((b.flags & (gpu::kStorageWritten | gpu::kStorageCpuPatch)) != 0u) continue;
        for (size_t off = 0u; off < b.data.size();) {
            uint64_t span = 0ull;
            const uint64_t cpu = gmmu.TranslateSpan(b.gpu_va + off, &span);
            size_t n = std::min<size_t>(span, b.data.size() - off);
            if (!n || cpu < 0x100000ull || cpu > arena_size - n) {
                n = std::min<size_t>(4096u - ((b.gpu_va + off) & 4095u), b.data.size() - off);
            } else {
                std::memcpy(fastmem + cpu, b.data.data() + off, n);
            }
            off += n;
        }
    }
}

// Seed captured guest CPU writes targeting GPU-written SSBOs (kStorageCpuPatch) into fastmem
// on .mseq frames > 0 AFTER prev-slot GPU readbacks drain, so PreSyncActiveGpuWrittenSsbos sees
// every per-frame CPU update even when dirty-page deltas omitted clean/untracked subranges.
static void SeedCpuPatchSsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
                                             const gpu::GmmuTable& gmmu,
                                             const std::vector<gpu::MframeData::SsboPatch>& patches) {
    for (const auto& b : patches) {
        if ((b.flags & gpu::kStorageCpuPatch) == 0u) continue;
        for (size_t off = 0u; off < b.data.size();) {
            uint64_t span = 0ull;
            const uint64_t cpu = gmmu.TranslateSpan(b.gpu_va + off, &span);
            size_t n = std::min<size_t>(span, b.data.size() - off);
            if (!n || cpu < 0x100000ull || cpu > arena_size - n) {
                n = std::min<size_t>(4096u - ((b.gpu_va + off) & 4095u), b.data.size() - off);
            } else {
                std::memcpy(fastmem + cpu, b.data.data() + off, n);
            }
            off += n;
        }
    }
}

static bool ApplySequenceInputs(gpu::ParallelRecorder& rec, const gpu::MframeData& frame,
                                 size_t ordinal, const uint8_t* fastmem,
                                 gpu::ParallelRecorder::TranslateSpanWorkerFn translate, void* user) {
    // The ordinary edge between adjacent frames carries GPU writes. At the
    // discontinuity between laps, the recorded initial inputs precede CPU patches.
    if (!ordinal) rec.ApplyReplayStorageInputs(frame, fastmem, translate, user);
    rec.ApplyReplayCpuSsboPatches(frame);
    return ordinal || rec.ApplyReplayImageInputs(frame.history);
}

int RunMseqReplay(const char* mseq_path, const char* out_png, bool pass_dump, bool expect_nonblack,
                  bool expect_reference, bool from_stage1, bool subgroup_hmma,
                  bool profile, const std::vector<uint64_t>& reject_vas, bool verify_resources,
                  size_t live_passes, double live_mae_limit) {
    const uint64_t t0 = platform::NowNs();
    gpu::MseqData seq{};
    if (!gpu::LoadMseqFromFile(mseq_path, &seq) || seq.frames.empty()) {
        std::fprintf(stderr, "replay: failed to load .mseq %s\n", mseq_path);
        return 1;
    }
    std::printf("replay: loaded_seq %s | frames=%zu flags=0x%x decompress=%.2f ms\n",
                mseq_path, seq.frames.size(), seq.hdr.flags, seq.decompress_ms);
    for (const auto& frame : seq.frames) {
        if (frame.hdr.flags & gpu::kMframeSnapshotReadFailed) {
            std::fprintf(stderr, "replay: snapshot read failed on sequence frame %llu\n",
                         static_cast<unsigned long long>(frame.hdr.frame_num));
            return 1;
        }
    }
    if (!seq.frames[0].stage1.Empty()) {
        std::printf("replay: stage1=yes channels=%zu pushbufs=%zu\n",
                    seq.frames[0].stage1.snapshot.channels.size(), seq.frames[0].stage1.pushbufs.size());
    }
    if (from_stage1 && seq.frames[0].stage1.Empty()) {
        std::fprintf(stderr, "replay: --from-stage1 requires Stage1 pushbuffer data in .mseq\n");
        return 1;
    }

    constexpr size_t kArenaSize = 0x4000000000ull;
    void* fm_raw = mmap(nullptr, kArenaSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (fm_raw == MAP_FAILED) {
        std::fprintf(stderr, "replay: mmap sparse fastmem failed\n");
        return 1;
    }
    auto* fastmem = static_cast<uint8_t*>(fm_raw);

    gpu::VkContext vk;
    if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
        std::fprintf(stderr, "replay: VkContext::Init failed\n");
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    const bool is_radv = (std::strstr(vk.props.deviceName, "AMD") != nullptr ||
                          std::strstr(vk.props.deviceName, "Radeon") != nullptr);
    if (subgroup_hmma) {
        vk.has_cooperative_hmma_16x8x16 = false;
        vk.has_cooperative_hmma_16x16x16 = false;
    }
    const uint32_t sg = is_radv ? 64u : (std::strstr(vk.props.deviceName, "llvmpipe") ? 8u : 32u);
    shader::SetHostShaderProfile(sg, is_radv);

    auto rec_owner = std::make_unique<gpu::ParallelRecorder>();
    auto& rec = *rec_owner;
    size_t max_pages = 0u;
    for (const auto& f : seq.frames) max_pages = std::max(max_pages, f.pages.size());
    rec.replay_staging_bytes = std::min<size_t>(768ull << 20, std::max<size_t>(max_pages, 1024u) * 12288ull);
    if (!rec.Init(&vk)) {
        std::fprintf(stderr, "replay: ParallelRecorder::Init failed\n");
        vk.Shutdown();
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    rec.SetOpenSourceDriver(!seq.frames.empty() && seq.frames[0].open_source_driver);
    rec.SetForceReadback(true);
    rec.SetForcePassDump(pass_dump);

    gpu::DebugControlState controls{};
    const bool use_controls = profile || !reject_vas.empty();
    if (!reject_vas.empty()) {
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>(reject_vas.size(), gpu::DebugControlState::kMaxRejectedShaders));
        for (uint32_t r = 0; r < n; ++r) controls.reject_vas[r] = reject_vas[r];
        controls.reject_count.store(n, std::memory_order_release);
    }
    if (use_controls) rec.SetDebugState(&controls);

    std::unique_ptr<gpu::Stage1FrontEnd> fe;
    if (from_stage1) {
        fe = std::make_unique<gpu::Stage1FrontEnd>();
        fe->Init(&rec.UboRing(), rec.DescriptorStride());
    }

    auto translate_va = [](uint64_t gva, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateMapped(gva);
    };
    auto translate_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, out_c);
    };
    auto translate_span_ts = [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateSpanTS(gva, out_c, wid);
    };

    gpu::GmmuTable gmmu;
    bool all_ok = true;
    gpu::FrameTimings last_ft{};
    constexpr size_t kPixCount = gpu::ParallelRecorder::kRtWidth * gpu::ParallelRecorder::kRtHeight;
    std::vector<std::vector<uint32_t>> rendered_frames;
    const size_t count = seq.frames.size();
    const size_t requested = count * live_passes;
    rendered_frames.reserve(count);
    std::vector<VkFormat> formats;
    formats.reserve(count);
    // Resolution patches descriptors, rebases constants and may rebuild
    // the command lists from Stage 1. Keep exactly one working set of
    // mutable commands. The large guest pages, history and textures stay
    // in their original frames and the renderer remains live across laps.
    gpu::MframeData scratch;
    auto swap_commands = [&](gpu::MframeData& frame) {
        scratch.passes.swap(frame.passes);
        scratch.draws.swap(frame.draws);
        scratch.arenas.Swap(frame.arenas);
        scratch.draw_res.swap(frame.draw_res);
        scratch.computes.swap(frame.computes);
        scratch.gpu_copies.swap(frame.gpu_copies);
        if (from_stage1) {
            scratch.inline_data.swap(frame.inline_data);
            scratch.spans.swap(frame.spans);
            scratch.queries.swap(frame.queries);
            std::swap(scratch.tic_tsc_snaps, frame.tic_tsc_snaps);
        }
    };
    size_t completed = 0;
    for (size_t step = 0; step < requested; ++step) {
        const size_t fi = step % count;
        auto& mf = seq.frames[fi];
        if (profile) controls.flag_profile_once.store(2u, std::memory_order_release);
        std::printf("replay: mseq start frame %zu/%zu f%llu passes=%u draws=%u comps=%zu copies=%zu%s\n",
                    fi + 1u, seq.frames.size(), static_cast<unsigned long long>(mf.hdr.frame_num),
                    mf.hdr.pass_count, mf.hdr.draw_count, mf.computes.size(), mf.gpu_copies.size(),
                    mf.had_midframe_flush ? " midframe_split=1" : "");
        std::fflush(stdout);
        const uint32_t slot = static_cast<uint32_t>(step & 1u);
        const uint32_t prev_slot = slot ^ 1u;
        if (step) rec.CompleteSlotFence(prev_slot);
        rec.SetOpenSourceDriver(mf.open_source_driver);
        rec.SetPresentSurface(mf.hdr.present_rt_va, mf.hdr.shown_w, mf.hdr.shown_h, mf.hdr.flip_v != 0);
        rec.BeginFrameSlot(slot);

        gmmu.Reset();
        for (const auto& m : mf.gmmu_maps) gmmu.AddMap(m, false);
        gmmu.BumpTlbEpoch();
        SeedReadOnlySsboPagesIntoFastmem(fastmem, kArenaSize, gmmu, mf.ssbo_patches);
        for (const auto& pg : mf.pages) {
            if (pg.cpu_va >= 0x100000ull && pg.cpu_va <= kArenaSize - sizeof(pg.data)) {
                std::memcpy(fastmem + pg.cpu_va, pg.data, sizeof(pg.data));
            }
        }
        if (step) {
            // Capture SaveCore snapshots mf.pages BEFORE DrainSlotReadbacks(prev_slot) runs on console:
            // drain prev_slot AFTER loading mf.pages so untouched GPU-written words stay synced while
            // genuine CPU modifications in mf.pages and kStorageCpuPatch remain preserved for PreSync.
            rec.DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem, translate_va, &gmmu, translate_span_ts);
            SeedCpuPatchSsboPagesIntoFastmem(fastmem, kArenaSize, gmmu, mf.ssbo_patches);
            if (!ApplySequenceInputs(rec, mf, fi, fastmem, translate_span_ts, &gmmu)) {
                std::fprintf(stderr, "replay: sequence image input transfer failed at step %zu\n", step);
                all_ok = false;
                break;
            }
        }
        if (!step) {
            SeedCpuPatchSsboPagesIntoFastmem(fastmem, kArenaSize, gmmu, mf.ssbo_patches);
            if (!rec.RestoreImageHistory(mf.history) ||
                !rec.RestoreStorage(mf, fastmem, translate_span_ts, &gmmu) ||
                !rec.RestoreTextures(mf)) {
                std::fprintf(stderr, "replay: .mseq frame 0 restore failed\n");
                all_ok = false;
                break;
            }
        } else if (!mf.textures.empty()) {
            if (!rec.RestoreTextures(mf, /*incremental=*/true)) {
                std::fprintf(stderr, "replay: .mseq frame %zu texture restore failed\n", fi);
                all_ok = false;
                break;
            }
        }

        auto& ubo_ring = rec.UboRing();
        const size_t half = rec.UboSliceSize();
        const uint32_t ubo_sl = rec.CurrentUboSlot();
        const bool preserve_inputs = step + count < requested;
        if (preserve_inputs) {
            scratch.passes = mf.passes;
            scratch.draws = mf.draws;
            mf.arenas.CloneCbufsInto(scratch.arenas, mf.draw_res, scratch.draw_res);
            scratch.computes = mf.computes;
            scratch.gpu_copies = mf.gpu_copies;
            if (from_stage1) {
                scratch.inline_data = mf.inline_data;
                scratch.spans = mf.spans;
                scratch.queries = mf.queries;
                scratch.tic_tsc_snaps = mf.tic_tsc_snaps;
            }
            swap_commands(mf);
        }
        const size_t slot_off = static_cast<size_t>(ubo_sl) * half;
        if (from_stage1 && !mf.stage1.Empty()) {
            ubo_ring.ResetSlotRange(ubo_sl, slot_off, slot_off + half);
            if (!ReplayFromStage1(mf.stage1, gmmu, fastmem, kArenaSize, rec, ubo_sl, mf, fe.get(), fi == 0u, profile)) {
                all_ok = false;
                break;
            }
        } else if (!mf.ubo_slice.empty() && mf.ubo_slice.size() <= half) {
            ubo_ring.EnsureRangeCommitted(slot_off, mf.ubo_slice.size());
            std::memcpy(ubo_ring.MappedBase() + slot_off, mf.ubo_slice.data(), mf.ubo_slice.size());
            ubo_ring.ResetSlotRange(ubo_sl, slot_off + mf.ubo_slice.size(), slot_off + half);
            ubo_ring.FlushWritten();
            const uint64_t new_slot_va = ubo_ring.GpuBase() + slot_off;
            const uint64_t old_slot_va = mf.hdr.orig_ubo_base + mf.hdr.ubo_slot_start;
            const size_t old_span = std::max<size_t>(half, 128ull << 20);
            auto rebase = [&](uint64_t& va) {
                if (va >= old_slot_va && va - old_slot_va < old_span) va = new_slot_va + (va - old_slot_va);
            };
            for (auto& d : mf.draws) rebase(d.ubo_gpu_va);
            for (auto* blk : mf.arenas.cbuf_blocks) {
                auto* es = blk->Entries();
                for (uint32_t i = 0; i < blk->count; ++i)
                    if ((blk->valid_mask[es[i].stage] & (1u << es[i].slot)) != 0u) rebase(es[i].host_va);
            }
            for (auto& dr : mf.draw_res) {
                if (dr.tess) {
                    for (uint32_t ts = 0u; ts < 2u; ++ts) {
                        uint32_t vm = dr.tess->cb_valid_mask[ts];
                        while (vm) {
                            const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(vm));
                            vm &= vm - 1u;
                            if (cb < 18u) rebase(dr.tess->cb_host_va[ts][cb]);
                        }
                    }
                }
            }
            for (auto& c : mf.computes)
                for (uint32_t cb = 0; cb < 8u; ++cb) rebase(c.cbuf_gpu_va[cb]);
        }

        auto& vtx_ring = rec.VtxRing();
        vtx_ring.Reset();
        uint8_t zbuf[256]{};
        uint64_t zva = 0;
        vtx_ring.PushCopy(zbuf, sizeof(zbuf), 16, &zva);
        const uint64_t vtx_base = vtx_ring.GpuBase();
        if (!mf.vertex_slices.empty()) {
            size_t high = vtx_ring.UsedBytes();
            for (const auto& sl : mf.vertex_slices) {
                if (sl.gpu_va + sl.data.size() <= vtx_ring.Capacity()) {
                    std::memcpy(vtx_ring.MappedBase() + sl.gpu_va, sl.data.data(), sl.data.size());
                    high = std::max<size_t>(high, sl.gpu_va + sl.data.size());
                }
            }
            vtx_ring.ResetTo(high);
        }
        rec.ClearPendingVtxCopies();

        uint64_t swap_rt_va = mf.hdr.present_rt_va;
        if (swap_rt_va == 0ull) {
            for (size_t pi = mf.passes.size(); pi > 0u; --pi) {
                if (mf.passes[pi - 1].rt_va != 0 && mf.passes[pi - 1].draw_count > 0) {
                    swap_rt_va = mf.passes[pi - 1].rt_va;
                    break;
                }
            }
        }
        auto upload_guest = [&](uint64_t gva, uint64_t bytes) -> uint64_t {
            if (!gva || !bytes) return UINT64_MAX;
            void* dcpu = nullptr;
            uint64_t hva = 0;
            if (!vtx_ring.Allocate(static_cast<size_t>(bytes), 16, &dcpu, &hva)) return UINT64_MAX;
            auto* dst = static_cast<uint8_t*>(dcpu);
            uint64_t done = 0;
            while (done < bytes) {
                uint64_t sp = 0;
                const uint64_t sc = gmmu.TranslateSpan(gva + done, &sp);
                if (sc < 0x100000ull || sc >= kArenaSize || sp == 0) {
                    std::memset(dst + done, 0, static_cast<size_t>(bytes - done));
                    break;
                }
                const uint64_t take = std::min<uint64_t>(bytes - done, sp);
                std::memcpy(dst + done, fastmem + sc, static_cast<size_t>(take));
                done += take;
            }
            return hva - vtx_base;
        };
        for (size_t di = 0; di < mf.draws.size(); ++di) {
            auto& d = mf.draws[di];
            auto* dr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
            const bool have_p = (d.pass_index < mf.passes.size());
            const bool is_depth_only =
                have_p && (!mf.passes[d.pass_index].HasAnyColorRt() && mf.passes[d.pass_index].zeta_va != 0);
            d.pipeline_id = 0;
            if ((d.vs_gpu_va != 0 || (dr && dr->is_mesh_draw && dr->Mesh().mesh_gpu_va)) &&
                (d.fs_gpu_va != 0 || !(dr && dr->is_mesh_draw) || is_depth_only)) {
                VkFormat att[8]{};
                uint32_t rt_cnt = 1u;
                VkFormat dfmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
                bool is_swap = false;
                if (have_p) {
                    const auto& fp = mf.passes[d.pass_index];
                    is_swap = (fp.rt_va == swap_rt_va);
                    rt_cnt = is_depth_only ? 0u : (fp.rt_count >= 1u && fp.rt_count <= 8u ? fp.rt_count : 1u);
                    for (uint32_t r = 0; r < rt_cnt && r < 8u; ++r) {
                        const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                        att[r] = (rva == 0ull) ? VK_FORMAT_UNDEFINED : rec.ResolvePassRtFormat(fp, r, rva == swap_rt_va);
                    }
                    dfmt = rec.ResolvePassDepthFormat(fp);
                }
                const uint8_t msaa_n = have_p ? mf.passes[d.pass_index].msaa_samples : 1u;
                const bool zeta_has_stencil = have_p
                    ? ((mf.passes[d.pass_index].zeta_va != 0ull) &&
                       gpu::tegra::ZetaFormatHasStencil(mf.passes[d.pass_index].zeta_fmt))
                    : true;
                d.pipeline_id = rec.ResolveSwitch2Pipeline(
                    fastmem, d.vs_gpu_va, d.fs_gpu_va, translate_va, &gmmu,
                    dr ? dr->State().vtx_attrib_regs : nullptr, dr ? dr->State().vb_stride : nullptr,
                    d.topology, d.draw_flags, is_swap, dr, rt_cnt,
                    rt_cnt > 0 ? att[0] : VK_FORMAT_UNDEFINED, rt_cnt > 0 ? att : nullptr, dfmt,
                    false, nullptr, msaa_n, zeta_has_stencil);
            }
            if (dr) {
                const bool upload_all = (from_stage1 && mf.vertex_slices.empty()) || mf.vertex_slices.empty();
                uint32_t vm = dr->vb_valid_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    if (!upload_all && dr->host_vb_off[s] != UINT64_MAX) continue;
                    uint64_t vb = dr->has_vb_limits ? dr->vb_limit_bytes[s] : 0ull;
                    if (vb == 0ull) vb = 65536ull;
                    if (vb > 262144ull) vb = 262144ull;
                    dr->host_vb_off[s] = upload_guest(dr->vb_gpu_va[s], vb);
                }
                if (dr->indexed && dr->ib_gpu_va != 0 && (dr->indirect_gpu_va == 0 || d.vertex_count > 0u) &&
                    (upload_all || dr->host_ib_off == UINT64_MAX)) {
                    const uint32_t isz = (dr->ib_format == 2u) ? 4u : 2u;
                    uint64_t ib = std::min<uint64_t>(static_cast<uint64_t>(d.vertex_count) * isz, 262144ull);
                    dr->host_ib_off = upload_guest(dr->ib_gpu_va + static_cast<uint64_t>(dr->ib_first) * isz, ib);
                }
                if (dr->indirect_gpu_va != 0 && (upload_all || dr->host_indirect_off == UINT64_MAX)) {
                    dr->host_indirect_off = upload_guest(dr->indirect_gpu_va, 20ull);
                }
            }
        }
        vtx_ring.FlushWritten();

        gpu::TicTscSnapView tic_tsc_view{};
        if (!mf.tic_tsc_snaps.Empty()) {
            const auto& sn = mf.tic_tsc_snaps;
            tic_tsc_view.tic_bytes = sn.tic_bytes.data();
            tic_tsc_view.tic_bytes_size = sn.tic_bytes.size();
            tic_tsc_view.tic_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tic_snaps.data());
            tic_tsc_view.tic_snaps_count = sn.tic_snaps.size();
            tic_tsc_view.draw_tic_snap = sn.draw_tic_snap.data();
            tic_tsc_view.draw_tic_snap_count = sn.draw_tic_snap.size();
            tic_tsc_view.comp_tic_snap = sn.comp_tic_snap.data();
            tic_tsc_view.comp_tic_snap_count = sn.comp_tic_snap.size();
            tic_tsc_view.tsc_bytes = sn.tsc_bytes.data();
            tic_tsc_view.tsc_bytes_size = sn.tsc_bytes.size();
            tic_tsc_view.tsc_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tsc_snaps.data());
            tic_tsc_view.tsc_snaps_count = sn.tsc_snaps.size();
            tic_tsc_view.draw_tsc_snap = sn.draw_tsc_snap.data();
            tic_tsc_view.draw_tsc_snap_count = sn.draw_tsc_snap.size();
            tic_tsc_view.comp_tsc_snap = sn.comp_tsc_snap.data();
            tic_tsc_view.comp_tsc_snap_count = sn.comp_tsc_snap.size();
        }
        auto commit_deferred_inline = [&]() {
            if (mf.gpu_copies.empty()) return;
            for (const auto& gp : mf.gpu_copies) {
                if (gp.skip_cpu_copy == 0u || gp.copy_bytes == 0u || gp.dst_va < 0x100000ull) continue;
                const bool is_inl = (gp.kind == gpu::GpuCopyKind::InlineBufferWrite &&
                                     gp.src_va + gp.copy_bytes <= mf.inline_data.size());
                const bool is_clr = (gp.kind == gpu::GpuCopyKind::DmaBufferClear);
                if (!is_inl && !is_clr) continue;
                size_t done = 0;
                while (done < gp.copy_bytes) {
                    uint64_t contig = 0;
                    const uint64_t c = translate_span(gp.dst_va + done, &contig, &gmmu);
                    const size_t rem = gp.copy_bytes - done;
                    const size_t chunk = (contig > 0ull && contig < rem) ? static_cast<size_t>(contig) : rem;
                    if (c >= 0x100000ull && c + chunk <= kArenaSize) {
                        if (is_inl) {
                            std::memcpy(fastmem + c, mf.inline_data.data() + gp.src_va + done, chunk);
                        } else {
                            for (size_t off = 0; off + 4u <= chunk; off += 4u) {
                                std::memcpy(fastmem + c + off, &gp.clear_value, 4u);
                            }
                        }
                    }
                    done += (chunk > 0u) ? chunk : rem;
                }
            }
        };
        gpu::ScopedTicTscSnapView tic_tsc_guard(!mf.tic_tsc_snaps.Empty() ? &tic_tsc_view : nullptr);
        rec.ResolveDrawTextures(fastmem, mf.passes, mf.draws, mf.draw_res, translate_va, &gmmu,
                                &mf.computes, translate_span, translate_span_ts, nullptr, &mf.gpu_copies);
        commit_deferred_inline();
        const gpu::OccQueryFrame occ{&mf.spans, &mf.queries};
        last_ft = rec.RenderFrameParallel(mf.passes, mf.draws, 4u, nullptr, false,
                                          &mf.draw_res, &mf.computes, &mf.gpu_copies, &mf.inline_data, &occ);
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!last_ft.ok || !px) {
            std::fprintf(stderr, "replay: .mseq frame %zu render failed\n", fi);
            all_ok = false;
            break;
        }
        if (expect_nonblack && std::none_of(px, px + kPixCount, [](uint32_t p) { return (p & 0xFFFFFFu) != 0u; })) {
            std::fprintf(stderr, "replay: .mseq frame %zu black RGB output\n", fi);
            all_ok = false;
        }
        if (expect_reference && !mf.reference.empty()) {
            all_ok &= replay::ComparePixels(mf.reference, mf.reference_format, px, rec.ReadbackFormat(),
                                            "mseq_live", nullptr);
        }
        if (preserve_inputs) swap_commands(mf);
        std::string fpath = SeqFramePngPath(out_png, fi);
        if (step < count) {
            if (!WritePng(fpath.c_str(), px, gpu::ParallelRecorder::kRtWidth, gpu::ParallelRecorder::kRtHeight,
                          rec.ReadbackFormat())) all_ok = false;
            rendered_frames.emplace_back(px, px + kPixCount);
            formats.push_back(rec.ReadbackFormat());
        } else {
            // Compare the same source ordinal, never consecutive animation frames.
            const auto ds = ComputePixelDiffStats(rendered_frames[fi].data(), formats[fi],
                                                  px, rec.ReadbackFormat(), kPixCount);
            std::printf("replay: repeat_live frame=%zu mae=%.4f max_ch=%u diff_gt20_pct=%.4f white_gt245_pct=%.4f\n",
                        step, ds.mae, ds.max_ch, ds.diff_gt20_pct, ds.white_gt245_pct);
            if (live_mae_limit >= 0 &&
                (ds.mae > live_mae_limit || ds.diff_gt20_pct > 2.0 || ds.white_delta_pct > 5.0)) {
                std::fprintf(stderr, "replay: sequence divergence on pass %zu frame %zu (mae=%.4f)\n",
                             1 + step / count, fi + 1, ds.mae);
                all_ok = false;
            }
            // The bank checks every changed repeat against that ordinal's
            // approved image. Equal RGB requires no second PNG or disk I/O.
            if (live_mae_limit >= 0 && ds.max_ch) {
                fpath = SeqFramePngPath(out_png, step);
                if (!WritePng(fpath.c_str(), px, gpu::ParallelRecorder::kRtWidth,
                              gpu::ParallelRecorder::kRtHeight, rec.ReadbackFormat())) all_ok = false;
            } else {
                fpath = "compared with " + fpath;
            }
        }
        ++completed;
        std::printf("replay: mseq frame %zu/%zu f%llu passes=%u draws=%u gpu=%.2f ms -> %s\n",
                    fi + 1u, seq.frames.size(), static_cast<unsigned long long>(mf.hdr.frame_num),
                    last_ft.passes_recorded, last_ft.draws_recorded, last_ft.gpu_busy_ms, fpath.c_str());
    }

    if (completed != requested) all_ok = false;
    if (!rendered_frames.empty()) {
        const auto flk = ComputeSeqFlickerStats(rendered_frames, formats.back());
        std::printf("replay: mseq_flicker frames=%zu luma_range=%.4f even_odd=%.4f tMAE=%.4f alt_px=%u\n",
                    rendered_frames.size(), flk.luma_range, flk.even_odd, flk.tmae, flk.alt_px);
        if (!WritePng(out_png, rendered_frames.back().data(), gpu::ParallelRecorder::kRtWidth,
                      gpu::ParallelRecorder::kRtHeight, formats.back())) {
            all_ok = false;
        }
        const double total_ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
        std::printf("replay: rendered -> %s (%ux%u) | total=%.1f ms (runs=%zu, gpu=%.2f ms, passes=%u, draws=%u)\n",
                    out_png, gpu::ParallelRecorder::kRtWidth, gpu::ParallelRecorder::kRtHeight,
                    total_ms, completed, last_ft.gpu_busy_ms,
                    last_ft.passes_recorded, last_ft.draws_recorded);
    }

    if (!replay::FinishReplay(rec, vk, all_ok && verify_resources, fastmem, translate_span_ts, &gmmu)) all_ok = false;
    vk.Shutdown();
    munmap(fm_raw, kArenaSize);
    return all_ok ? 0 : 1;
}

int TestFenceResults() {
    static unsigned attempts = 0;
    const auto retry = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return ++attempts < 3 ? VK_TIMEOUT : VK_SUCCESS;
    };
    gpu::VkContext::WaitSubmitted(retry, VK_NULL_HANDLE, VK_NULL_HANDLE);
    if (attempts != 3) return 1;

    // The PS5 and Linux backends must never recycle a slot after device loss.
    const pid_t child = fork();
    if (child < 0) return 1;
    if (child == 0) {
        const auto lost = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
            return VK_ERROR_DEVICE_LOST;
        };
        gpu::VkContext::WaitSubmitted(lost, VK_NULL_HANDLE, VK_NULL_HANDLE);
        std::_Exit(0);
    }
    int status = 0;
    if (!(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1)) {
        return 1;
    }

    // Persistent GPU hang (3 consecutive 5 s VK_TIMEOUTs = 15 s) must also stop cleanly
    // instead of looping forever until the OS kills the process without a .mcrash bundle.
    const pid_t hang_child = fork();
    if (hang_child < 0) return 1;
    if (hang_child == 0) {
        const auto hung = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
            return VK_TIMEOUT;
        };
        gpu::VkContext::WaitSubmitted(hung, VK_NULL_HANDLE, VK_NULL_HANDLE, "test_hang");
        std::_Exit(0);
    }
    int hang_status = 0;
    return !(waitpid(hang_child, &hang_status, 0) == hang_child && WIFEXITED(hang_status) &&
             WEXITSTATUS(hang_status) == 1);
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

static bool TestSourceHints() {
    constexpr uint64_t m = 1ull << 20;
    gpu::TextureCache::SourceHints hints;
    std::vector<std::pair<uint64_t, uint32_t>> seen;
    auto collect = [&](uint64_t cpu, uint32_t bytes) { seen.emplace_back(cpu, bytes); };
    hints.Add(1, m, 512, 512, 0x40, 2, false);
    hints.Add((1ull << 38) - 64, m, 512, 512, 0x40, 2, false);
    hints.Add(m, 64, 512, 512, 0x40, 2, false);
    hints.Add(m, m, 512, 512, 0xff, 2, false);
    hints.Publish(collect);
    if (!seen.empty()) return false;
    hints.Add(m, m, 512, 512, 0x40, 2, false);
    hints.Add(m, m, 512, 512, 0x40, 2, true);
    hints.Publish(collect);
    // Duplicates across batches, clipped mappings and a bounded per-lane budget.
    hints.Add(m, m, 512, 512, 0x40, 2, false);
    hints.Add(2*m, m/4, 2048, 2048, 0x01, 2, false);
    hints.Add(3*m, 3*m, 2048, 2048, 0x01, 2, false);
    hints.Add(4*m, m, 2048, 2048, 0x01, 2, false);
    hints.Add(5*m, m, 2048, 2048, 0x01, 2, false);
    hints.Publish(collect);
    return seen == decltype(seen){{m, m/4}, {2*m, m/4}, {3*m, m}, {4*m, m/2}};
}

int RunStage1SelfTest() {
    if (!TestSourceHints()) {
        std::fprintf(stderr, "self-test: texture source hints failed\n");
        return 1;
    }
    auto header = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto fe_box = std::make_unique<gpu::Stage1FrontEnd>();
    auto& fe = *fe_box;
    fe.Init(nullptr, 256u);
    fe.BeginFrame(0);

    // Initialize semaphore at 0x10000 to 0 on channel 0.
    const uint32_t init_pb[] = {
        header(0x0004u, 4u, 0u), 0x00000000u, 0x00010000u, 0x00000000u, 0x00000002u,
    };
    fe.SelectChannel(0);
    fe.ProcessPushbuffer(init_pb, sizeof(init_pb) / sizeof(init_pb[0]), 0x18000ull);

    // Channel 1 acquires semaphore at 0x10000 == 1 before it is released -> must park.
    const uint32_t ch1_pb[] = {
        header(0x0004u, 4u, 0u), // GPFIFO semaphore A/B/C/D
        0x00000000u,
        0x00010000u,
        0x00000001u,
        0x00000001u, // ACQUIRE_EQUAL
        header(0x0004u, 4u, 0u), // Subsequent release to 0x10010 = 7 (must wait until resumed)
        0x00000000u,
        0x00010010u,
        0x00000007u,
        0x00000002u, // RELEASE
    };
    fe.SelectChannel(1);
    fe.ProcessPushbuffer(ch1_pb, sizeof(ch1_pb) / sizeof(ch1_pb[0]), 0x20000ull);
    if (!fe.HasParkedChannels()) {
        std::fprintf(stderr, "self-test FAIL: channel 1 did not park on unmet semaphore acquire\n");
        return 1;
    }

    // Channel 2 releases semaphore at 0x10000 = 1 -> must wake channel 1.
    const uint32_t ch2_pb[] = {
        header(0x0004u, 4u, 0u),
        0x00000000u,
        0x00010000u,
        0x00000001u,
        0x00000002u, // RELEASE
    };
    fe.SelectChannel(2);
    fe.ProcessPushbuffer(ch2_pb, sizeof(ch2_pb) / sizeof(ch2_pb[0]), 0x30000ull);
    fe.ResumeParkedChannels();
    if (fe.HasParkedChannels()) {
        std::fprintf(stderr, "self-test FAIL: channel 1 remained parked after channel 2 release\n");
        return 1;
    }
    fe.EndFrame();

    // Test NVC797_SET_MME_SHADOW_RAM_CONTROL (0x049) PASSTHROUGH/REPLAY + NVC797_MME_DMA_READ_FIFOED (0x158).
    {
        static uint8_t mem_page[4096]{};
        std::memset(mem_page, 0, sizeof(mem_page));
        const uint32_t init_w[2] = {1u, 0u};
        std::memcpy(mem_page, init_w, sizeof(init_w));
        auto fe2_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe2 = *fe2_box;
        fe2.Init(nullptr, 256u);
        fe2.SetGpuVaMapper(
            [](uint64_t gva, void*) -> uint8_t* {
                if (gva >= 0x200000ull && gva < 0x201000ull) return mem_page + (gva - 0x200000ull);
                return nullptr;
            },
            nullptr);
        fe2.BeginFrame(0);
        // Set RT0 = 0x300000 (128x128, RGBA8=0xD5), render_enable = FALSE (0x556=0), override = USE_RENDER_ENABLE (0x651=0).
        // Switch 0x049=2 (PASSTHROUGH), set 0x651=1 (ALWAYS_RENDER), emit ClearSurface + draw (must execute).
        // Switch 0x049=3 (REPLAY), write 0x651=1 (must restore 0 from shadow RAM), switch 0x049=1 (TRACK).
        // Switch RT0 = 0x310000 and emit ClearSurface (must be skipped because 0x651==0 && 0x556==0!).
        const uint32_t shadow_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00300000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0556u, 1u), 0x00000000u,
            header(0x0651u, 1u), 0x00000000u,
            header(0x0049u, 1u), 0x00000002u, // PASSTHROUGH
            header(0x0651u, 1u), 0x00000001u, // ALWAYS_RENDER (not tracked in shadow RAM)
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface RT0 RGBA -> executes!
            header(0x035Eu, 1u), 0x00000003u, // VertexCount = 3
            header(0x0586u, 1u), 0x00000004u, // DrawBegin (triangles)
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> executes!
            header(0x0049u, 1u), 0x00000003u, // REPLAY
            header(0x0651u, 1u), 0x00000001u, // replays saved 0 from shadow RAM!
            header(0x0049u, 1u), 0x00000001u, // TRACK_WITH_FILTER
            header(0x0200u, 2u), 0x00000000u, 0x00310000u,
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface RT0 RGBA -> must be SKIPPED!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> must also be SKIPPED!
        };
        fe2.ProcessPushbuffer(shadow_pb, sizeof(shadow_pb) / sizeof(shadow_pb[0]), 0x40000ull);
        fe2.EndFrame();
        const bool p1_cleared = (fe2.Passes().size() > 1u && fe2.Passes()[1].clear_on_load);
        if (fe2.Passes().empty() || !fe2.Passes()[0].clear_on_load || fe2.Passes()[0].rt_va != 0x300000ull ||
            p1_cleared || fe2.Draws().size() != 1u) {
            std::fprintf(stderr, "self-test FAIL: shadow RAM PASSTHROUGH/REPLAY failed (passes=%zu draws=%zu p1_clr=%d)\n",
                         fe2.Passes().size(), fe2.Draws().size(), p1_cleared ? 1 : 0);
            return 1;
        }
        // Test MME_DMA_READ_FIFOED (0x158) + op=7 inside an MME64 macro: reads 2 words from 0x200000,
        // emits 0x556 = (w0 ^ w1) != 0 ? 1 : 0 via XOR.
        uint32_t code[12]{};
        // i0: alu0 = ADD(LOAD0=param0, 0), out0_m = IMM0(5)=0x0158, out0_e = ALU0(1)
        gpu::Mme64Interpreter::EncodeInsn(code + 0, false, 0, 1, 28, 24, 0x0158u, 5, 1);
        // i1: alu0 = op 7 (EXTENDED)
        gpu::Mme64Interpreter::EncodeInsn(code + 3, false, 7, 24, 24, 24, 0, 0, 0);
        // i2 (end=true): alu0 = XOR(LOAD0=28, LOAD1=29) -> r2; out0_m = IMM0(5)=0x0556, out0_e = ALU0(1)
        gpu::Mme64Interpreter::EncodeInsn(code + 6, true, 15, 2, 28, 29, 0x0556u, 5, 1);
        // i3 (delay slot): NOP
        gpu::Mme64Interpreter::EncodeInsn(code + 9, false, 0, 24, 24, 24, 0, 0, 0);
        const uint32_t pos[1] = {0u};
        uint32_t be_code[12]{};
        for (uint32_t k = 0; k < 4u; ++k) {
            be_code[k * 3 + 0] = code[k * 3 + 2];
            be_code[k * 3 + 1] = code[k * 3 + 1];
            be_code[k * 3 + 2] = code[k * 3 + 0];
        }
        fe2.RestoreGraphicsMacros(be_code, 12u, pos, 1u);
        fe2.BeginFrame(1);
        const uint32_t dma_pb1[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00320000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0651u, 1u), 0x00000000u,
            header(0x0154u, 2u), 0x00000000u, 0x00200000u,
            header(0x0E00u, 1u), 0x00000002u, // macro 0: reads [1, 0] -> 1^0=1 -> 0x556=1!
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface -> executes!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> executes!
            // Release semaphore at 0x200000 = 0 so [0, 0] -> 0^0=0 -> 0x556=0!
            header(0x0004u, 4u), 0x00000000u, 0x00200000u, 0x00000000u, 0x00000002u,
            header(0x0E00u, 1u), 0x00000002u, // macro 0: reads [0, 0] -> 0^0=0 -> 0x556=0!
            header(0x0200u, 2u), 0x00000000u, 0x00330000u,
            header(0x0674u, 1u), 0x0000003Cu, // ClearSurface -> must be SKIPPED!
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // DrawEnd -> must also be SKIPPED!
        };
        fe2.ProcessPushbuffer(dma_pb1, sizeof(dma_pb1) / sizeof(dma_pb1[0]), 0x50000ull);
        fe2.EndFrame();
        const bool dma_p1_cleared = (fe2.Passes().size() > 1u && fe2.Passes()[1].clear_on_load);
        if (fe2.Passes().empty() || !fe2.Passes()[0].clear_on_load || fe2.Passes()[0].rt_va != 0x320000ull ||
            dma_p1_cleared || fe2.Draws().size() != 1u) {
            std::fprintf(stderr, "self-test FAIL: MME_DMA_READ_FIFOED conditional clear failed (passes=%zu draws=%zu p1_clr=%d)\n",
                         fe2.Passes().size(), fe2.Draws().size(), dma_p1_cleared ? 1 : 0);
            return 1;
        }
    }

    // Repeated probes may cache a miss in the report table, but the CPU
    // mapping and mirrored region classification can change independently.
    {
        struct Memory {
            uint32_t words[2][4]{};
            unsigned bank = 0;
            bool mirror = false;
        } mem;
        auto parser = std::make_unique<gpu::Stage1FrontEnd>();
        parser->Init(nullptr, 256);
        parser->SetGpuVaMapper([](uint64_t addr, void* p) -> uint8_t* {
            auto& m = *static_cast<Memory*>(p);
            if (addr < 0x400000u || addr >= 0x400010u) return nullptr;
            return reinterpret_cast<uint8_t*>(m.words[m.bank]) + (addr - 0x400000u);
        }, &mem);
        parser->SetSemFirstPageCallback([](uint64_t addr, void* p) {
            return addr == 0x400008u && static_cast<Memory*>(p)->mirror;
        }, &mem);
        parser->BeginFrame(1);
        for (uint32_t ch = 0; ch < 3; ++ch) {
            parser->SelectChannel(1 + ch);
            const uint32_t wait[] = {header(4u, 4u), 0u, 0x400000u + 4 * ch, 7u, 0x1001u,
                                     header(4u, 4u), 0u, 0x420000u + 4 * ch, 13u, 2u};
            parser->ProcessPushbuffer(wait, std::size(wait), 0x800000u);
        }
        auto check = [&](unsigned pending) {
            for (int i = 0; i < 256; ++i) parser->ResumeParkedChannels();
            for (unsigned i = 0; i < 3; ++i) {
                parser->SelectChannel(1 + i);
                if (parser->CurrentChannelParked() != ((pending & (1u << i)) != 0u)) return false;
            }
            return parser->HasParkedChannels() == (pending != 0u);
        };
        if (!check(7u)) return 1;
        mem.words[0][1] = 7;
        if (!check(5u)) return 1;
        mem.words[1][0] = 7;
        mem.bank = 1;
        if (!check(4u)) return 1;
        parser->SelectChannel(4);
        const uint32_t report[] = {header(4u, 4u), 0u, 0x401008u, 7u, 2u};
        parser->ProcessPushbuffer(report, std::size(report), 0x800040u);
        if (!check(4u)) return 1;
        mem.mirror = true;
        if (!check(0u)) return 1;
        parser->EndFrame();
    }
    // 3. Cross-channel ACQUIRE_EQUAL must park even when the semaphore has never been GPU-released yet
    //    (guest RAM != want) AND must survive 1500+ unique query releases without sem_table_ eviction.
    {
        static uint8_t s_sync_mem[65536]{};
        std::memset(s_sync_mem, 0, sizeof(s_sync_mem));
        auto fe3_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe3 = *fe3_box;
        fe3.Init(nullptr, 256);
        fe3.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x400000ull && gva < 0x410000ull) return s_sync_mem + (gva - 0x400000ull);
            return nullptr;
        }, nullptr);
        fe3.BeginFrame(1);
        // Channel 2 arrives first and waits on 0x400000 == 0x42 (guest RAM is 0 -> must park!)
        fe3.SelectChannel(2);
        const uint32_t ch2_pb[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00400000u, 0x00000042u, 0x00001001u, // ACQUIRE_EQ
            header(0x0200u, 5u), 0x00000000u, 0x00520000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // Draw on 0x520000 (must run AFTER ch1's draw on 0x510000!)
        };
        fe3.ProcessPushbuffer(ch2_pb, sizeof(ch2_pb) / sizeof(ch2_pb[0]), 0x60000ull);
        if (!fe3.HasParkedChannels() || !fe3.Draws().empty()) {
            std::fprintf(stderr, "self-test FAIL: ch2 did not park on initial ACQUIRE_EQ (parked=%d draws=%zu)\n",
                         fe3.HasParkedChannels() ? 1 : 0, fe3.Draws().size());
            return 1;
        }
        // Channel 1 runs 1500 unique query releases (exceeding old kSemSlots/2=512), draws 0x510000, then releases 0x400000=0x42.
        fe3.SelectChannel(1);
        std::vector<uint32_t> ch1_pb;
        ch1_pb.reserve(1500 * 5 + 32);
        for (uint32_t q = 0; q < 1500u; ++q) {
            ch1_pb.push_back(header(0x06C0u, 4u));
            ch1_pb.push_back(0u);
            ch1_pb.push_back(0x00401000u + q * 16u);
            ch1_pb.push_back(0u);
            ch1_pb.push_back((21u << 23) | 2u); // op=2 rpt=21 (ZPASS_PIXEL_CNT64)
        }
        const uint32_t ch1_tail[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00510000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u, // Draw 0 on 0x510000
            header(0x06C0u, 4u), 0x00000000u, 0x00400000u, 0x00000042u, 0x1000F010u, // Release 0x400000 = 0x42
        };
        ch1_pb.insert(ch1_pb.end(), ch1_tail, ch1_tail + sizeof(ch1_tail) / sizeof(ch1_tail[0]));
        fe3.ProcessPushbuffer(ch1_pb.data(), ch1_pb.size(), 0x70000ull);
        fe3.EndFrame();
        if (fe3.Passes().size() != 2u || fe3.Passes()[0].rt_va != 0x510000ull ||
            fe3.Passes()[1].rt_va != 0x520000ull || fe3.Draws().size() != 2u) {
            std::fprintf(stderr, "self-test FAIL: ch1/ch2 ordering failed after 1500 queries (passes=%zu rt0=0x%llx rt1=0x%llx)\n",
                         fe3.Passes().size(),
                         fe3.Passes().empty() ? 0ull : static_cast<unsigned long long>(fe3.Passes()[0].rt_va),
                         fe3.Passes().size() < 2u ? 0ull : static_cast<unsigned long long>(fe3.Passes()[1].rt_va));
            return 1;
        }
    }

    // 4. A GPU copy emitted while passes_.back() is an empty un-cleared placeholder must run BEFORE
    //    subsequent draws that reuse that placeholder pass in place (no off-by-one into the next pass).
    {
        auto fe4_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe4 = *fe4_box;
        fe4.Init(nullptr, 256);
        fe4.BeginFrame(1);
        const uint32_t bp_pb[] = {
            // Pass 0: clear-only pass on 0x600000
            header(0x0200u, 5u), 0x00000000u, 0x00600000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0674u, 1u), 0x0000003Cu,
            // Change RT0 to 0x610000 -> opens empty un-cleared placeholder Pass 1
            header(0x0200u, 5u), 0x00000000u, 0x00610000u, 64u, 64u, 0x000000D5u,
            // Emit 1D DMA buffer copy (subch 4) BEFORE Pass 1's draws
            header(0x0100u, 4u, 4u), 0x00000000u, 0x00620000u, 0x00000000u, 0x00620100u,
            header(0x0106u, 1u, 4u), 64u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 7) | (1u << 8) | 2u, // LaunchDMA 1D non-pipelined pitch-to-pitch
            // Now draw into Pass 1 (0x610000)
            header(0x035Eu, 1u), 0x00000003u,
            header(0x0586u, 1u), 0x00000004u,
            header(0x0585u, 1u), 0x00000000u,
        };
        static uint8_t s_bp_mem[4096]{};
        fe4.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x620000ull && gva < 0x621000ull) return s_bp_mem + (gva - 0x620000ull);
            return nullptr;
        }, nullptr);
        fe4.ProcessPushbuffer(bp_pb, sizeof(bp_pb) / sizeof(bp_pb[0]), 0x80000ull);
        fe4.EndFrame();
        if (fe4.Passes().size() != 2u || fe4.GpuCopies().empty() ||
            fe4.GpuCopies()[0].before_pass_index != 1u) {
            std::fprintf(stderr, "self-test FAIL: empty-placeholder before_pass_index wrong (passes=%zu copies=%zu bp=%u)\n",
                         fe4.Passes().size(), fe4.GpuCopies().size(),
                         fe4.GpuCopies().empty() ? 999u : fe4.GpuCopies()[0].before_pass_index);
            return 1;
        }
    }

    // 5. External CPU/display acquire (never GPU-released) on lower channel id (ch=8) must wake BEFORE
    //    higher channel id (ch=30) waiting on a GPU-released cross-channel semaphore, and must not stall
    //    ch=8 on subsequent frames once learned as external_unmet.
    {
        static uint8_t s_ext_mem[4096]{};
        std::memset(s_ext_mem, 0, sizeof(s_ext_mem));
        auto fe5_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe5 = *fe5_box;
        fe5.Init(nullptr, 256);
        fe5.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x700000ull && gva < 0x701000ull) return s_ext_mem + (gva - 0x700000ull);
            return nullptr;
        }, nullptr);
        // Frame 1: ch=30 arrives first waiting on GPU sem 0x700010 == 1; ch=8 arrives second waiting on external 0x700000 == 1.
        fe5.BeginFrame(1);
        fe5.SelectChannel(30);
        const uint32_t ch30_f1[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700010u, 0x00000001u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00720000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
        };
        fe5.ProcessPushbuffer(ch30_f1, sizeof(ch30_f1) / sizeof(ch30_f1[0]), 0x90000ull);
        fe5.SelectChannel(8);
        const uint32_t ch8_f1[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700000u, 0x00000001u, 0x00001001u, // external fence (RAM=0)
            header(0x0200u, 5u), 0x00000000u, 0x00710000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            header(0x06C0u, 4u), 0x00000000u, 0x00700010u, 0x00000001u, 0x1000F010u, // release ch=30
        };
        fe5.ProcessPushbuffer(ch8_f1, sizeof(ch8_f1) / sizeof(ch8_f1[0]), 0x91000ull);
        using Mode = gpu::Stage1FrontEnd::ResumeMode;
        fe5.ResumeParkedChannels(Mode::External);
        if (fe5.HasParkedChannels() || fe5.Stats().external_resumes != 1) {
            std::fprintf(stderr, "self-test FAIL: external release did not wake its dependent\n");
            return 1;
        }
        fe5.EndFrame();
        if (fe5.Passes().size() != 2u || fe5.Passes()[0].rt_va != 0x710000ull ||
            fe5.Passes()[1].rt_va != 0x720000ull) {
            std::fprintf(stderr, "self-test FAIL: external fence ch8/ch30 F1 ordering failed (passes=%zu rt0=0x%llx)\n",
                         fe5.Passes().size(),
                         fe5.Passes().empty() ? 0ull : static_cast<unsigned long long>(fe5.Passes()[0].rt_va));
            return 1;
        }
        // Frame 2: ch=8 must not park on learned external fence 0x700000, while ch=30 still waits for 0x700010 == 2.
        fe5.BeginFrame(2);
        fe5.SelectChannel(30);
        const uint32_t ch30_f2[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700010u, 0x00000002u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00720000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
        };
        fe5.ProcessPushbuffer(ch30_f2, sizeof(ch30_f2) / sizeof(ch30_f2[0]), 0x92000ull);
        fe5.ResumeParkedChannels(Mode::External);
        if (!fe5.HasParkedChannels() || !fe5.Passes().empty()) {
            std::fprintf(stderr, "self-test FAIL: idle interval bypassed a pending GPU release\n");
            return 1;
        }
        fe5.SelectChannel(8);
        const uint32_t ch8_f2[] = {
            header(0x0004u, 4u), 0x00000000u, 0x00700000u, 0x00000001u, 0x00001001u,
            header(0x0200u, 5u), 0x00000000u, 0x00710000u, 64u, 64u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            header(0x06C0u, 4u), 0x00000000u, 0x00700010u, 0x00000002u, 0x1000F010u,
        };
        fe5.ProcessPushbuffer(ch8_f2, sizeof(ch8_f2) / sizeof(ch8_f2[0]), 0x93000ull);
        if (fe5.HasParkedChannels() || fe5.Passes().size() != 2u ||
            fe5.Passes()[0].rt_va != 0x710000ull || fe5.Passes()[1].rt_va != 0x720000ull) {
            std::fprintf(stderr, "self-test FAIL: external fence ch8/ch30 F2 failed (parked=%d passes=%zu)\n",
                         fe5.HasParkedChannels() ? 1 : 0, fe5.Passes().size());
            return 1;
        }
        fe5.EndFrame();
        if (fe5.Stats().external_resumes || fe5.Stats().watchdog_resumes || fe5.Stats().seal_resumes) {
            std::fprintf(stderr, "self-test FAIL: matched release counted as forced\n");
            return 1;
        }
        for (uint32_t op : {4u, 8u}) {
            fe5.BeginFrame(op);
            fe5.SelectChannel(30);
            const uint32_t wait[] = {header(4u, 4u), 0u, 0x700010u, 4u, 0x1000u | op};
            const uint32_t tail[] = {header(6u, 1u), 0u};
            fe5.ProcessPushbuffer(wait, 5, 0x94000ull);
            fe5.ProcessPushbuffer(tail, 2, 0x95000ull);
            fe5.ResumeParkedChannels(Mode::External);
            if (!fe5.HasParkedChannels()) {
                std::fprintf(stderr, "self-test FAIL: split acquire bypassed op=%u\n", op);
                return 1;
            }
            if (op == 4u) fe5.ResumeParkedChannels(Mode::Watchdog);
            fe5.EndFrame();
            if (fe5.HasParkedChannels() || fe5.Stats().watchdog_resumes != (op == 4u) ||
                fe5.Stats().seal_resumes != (op == 8u) || fe5.Stats().external_resumes) {
                std::fprintf(stderr, "self-test FAIL: bounded drain accounting op=%u\n", op);
                return 1;
            }
        }
    }

    // 6. ClearSurface merging into an empty pass must pick up ZetaWidth/ZetaHeight written after RT0 Lo.
    {
        auto fe6_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe6 = *fe6_box;
        fe6.Init(nullptr, 256);
        fe6.BeginFrame(1);
        const uint32_t zdim_pb[] = {
            // Prior small depth pass: 256x144 at zeta 0x800000
            header(0x03F8u, 2u), 0x00000000u, 0x00800000u,
            header(0x048Au, 3u), 256u, 144u, 1u,
            header(0x0200u, 5u), 0x00000000u, 0x00810000u, 256u, 144u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u,
            // Switch RT0 to 1920x1080 (opens empty placeholder with stale 256x144 zeta), then update ZetaWidth/Height, then ClearSurface(RGBA|Z).
            header(0x0200u, 5u), 0x00000000u, 0x00820000u, 1920u, 1080u, 0x000000E0u,
            header(0x03F8u, 2u), 0x00000000u, 0x00800000u,
            header(0x048Au, 3u), 1920u, 1080u, 1u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0674u, 1u), 0x0000003Du, // Clear RGBA + Z
        };
        fe6.ProcessPushbuffer(zdim_pb, sizeof(zdim_pb) / sizeof(zdim_pb[0]), 0x94000ull);
        fe6.EndFrame();
        if (fe6.Passes().size() < 2u || fe6.Passes()[1].zeta_width != 1920u ||
            fe6.Passes()[1].zeta_height != 1080u || !fe6.Passes()[1].clear_on_load ||
            !fe6.Passes()[1].clear_depth_on_load) {
            std::fprintf(stderr, "self-test FAIL: ClearSurface stale zeta dims (passes=%zu zw=%u zh=%u)\n",
                         fe6.Passes().size(),
                         fe6.Passes().size() < 2u ? 0u : fe6.Passes()[1].zeta_width,
                         fe6.Passes().size() < 2u ? 0u : fe6.Passes()[1].zeta_height);
            return 1;
        }
    }

    // 7. Stage 1 occlusion span partitioning (0x545/0x54C/0x6C3), shadow-RAM exclusion,
    //    and intra-frame MME_DMA_READ_FIFOED (0x158) occ_frame_table_ readback.
    {
        static uint8_t s_occ_mem[4096]{};
        std::memset(s_occ_mem, 0, sizeof(s_occ_mem));
        auto fe7_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe7 = *fe7_box;
        fe7.Init(nullptr, 256);
        fe7.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x900000ull && gva < 0x901000ull) return s_occ_mem + (gva - 0x900000ull);
            return nullptr;
        }, nullptr);
        // Macro 0: read 2 words from 0x154:0x155 via 0x158, write w0 to 0x556 (render_enable).
        uint32_t code[12]{};
        gpu::Mme64Interpreter::EncodeInsn(code + 0, false, 0, 1, 28, 24, 0x0158u, 5, 1);
        gpu::Mme64Interpreter::EncodeInsn(code + 3, false, 7, 24, 24, 24, 0, 0, 0);
        gpu::Mme64Interpreter::EncodeInsn(code + 6, true, 0, 2, 28, 24, 0x0556u, 5, 1); // ADD(LOAD0, 0) -> 0x556
        gpu::Mme64Interpreter::EncodeInsn(code + 9, false, 0, 24, 24, 24, 0, 0, 0);
        uint32_t be_code[12]{};
        for (uint32_t k = 0; k < 4u; ++k) {
            be_code[k * 3 + 0] = code[k * 3 + 2];
            be_code[k * 3 + 1] = code[k * 3 + 1];
            be_code[k * 3 + 2] = code[k * 3 + 0];
        }
        const uint32_t pos[1] = {0u};
        fe7.RestoreGraphicsMacros(be_code, 12u, pos, 1u);
        fe7.BeginFrame(1);
        const uint32_t occ_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00910000u, 128u, 128u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            header(0x0049u, 1u), 0x00000001u, // TRACK_WITH_FILTER (0x545/0x54C/0x6C3 excluded from shadow RAM)
            header(0x054Cu, 1u), 0x00000001u, // CLEAR_REPORT_VALUE (ZPASS)
            header(0x0545u, 1u), 0x00000001u, // SET_ZPASS_PIXEL_COUNT = 1
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 0
            header(0x0545u, 1u), 0x00000000u, // SET_ZPASS_PIXEL_COUNT = 0 -> closes span 0 [0,1)
            header(0x06C0u, 4u), 0x00000000u, 0x00900000u, 0x00000000u, (21u << 23) | 2u, // ZPASS_PIXEL_CNT64 -> 0x900000
            // Set report address 0x900010 while TRACKing, then switch to REPLAY (0x049=3):
            // 0x545/0x54C/0x6C3 are shadow-excluded so they must still execute cleanly under REPLAY!
            header(0x06C0u, 3u), 0x00000000u, 0x00900010u, 0x00000000u,
            header(0x0049u, 1u), 0x00000003u,
            header(0x054Cu, 1u), 0x00000001u,
            header(0x0545u, 1u), 0x00000001u,
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 1
            header(0x0545u, 1u), 0x00000000u, // closes span 1 [1,2)
            header(0x06C3u, 1u), (21u << 23) | 2u, // ZPASS_PIXEL_CNT64 -> 0x900010
            header(0x0049u, 1u), 0x00000001u,
            // Intra-frame MME_DMA_READ_FIFOED (0x158) from 0x900000 (RAM is still 0, occ_frame_table_ must yield 1!)
            header(0x0651u, 1u), 0x00000000u, // USE_RENDER_ENABLE
            header(0x0154u, 2u), 0x00000000u, 0x00900000u,
            header(0x0E00u, 1u), 0x00000001u, // macro 0 reads 0x900000 -> gets 1 from occ_frame_table_ -> 0x556=1!
            header(0x035Eu, 1u), 0x00000003u, header(0x0586u, 1u), 0x00000004u, header(0x0585u, 1u), 0x00000000u, // Draw 2 executes!
        };
        fe7.ProcessPushbuffer(occ_pb, sizeof(occ_pb) / sizeof(occ_pb[0]), 0x95000ull);
        fe7.EndFrame();
        if (fe7.OccSpans().size() != 2u || fe7.OccQueries().size() != 2u ||
            fe7.OccSpans()[0].first_draw != 0u || fe7.OccSpans()[0].draw_count != 1u ||
            fe7.OccSpans()[1].first_draw != 1u || fe7.OccSpans()[1].draw_count != 1u ||
            fe7.OccQueries()[0].guest_va != 0x900000ull || fe7.OccQueries()[1].guest_va != 0x900010ull ||
            fe7.Draws().size() != 3u) {
            std::fprintf(stderr, "self-test FAIL: Stage1 occ spans/queries/intra-frame failed (spans=%zu qs=%zu draws=%zu)\n",
                         fe7.OccSpans().size(), fe7.OccQueries().size(), fe7.Draws().size());
            return 1;
        }
    }

    // 8. Partial-scissor ClearRectOp + GPU-timeline DmaBufferClear / DmaBufferCopy recording.
    {
        static uint8_t s_dma_mem[4096]{};
        std::memset(s_dma_mem, 0, sizeof(s_dma_mem));
        auto fe8_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe8 = *fe8_box;
        fe8.Init(nullptr, 256);
        fe8.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x950000ull && gva < 0x951000ull) return s_dma_mem + (gva - 0x950000ull);
            return nullptr;
        }, nullptr);
        fe8.BeginFrame(1);
        const uint32_t f_half = 0x3F000000u; // 0.5f
        const uint32_t f_one = 0x3F800000u;  // 1.0f
        const uint32_t clr_dma_pb[] = {
            header(0x0200u, 5u), 0x00000000u, 0x00960000u, 256u, 256u, 0x000000D5u,
            header(0x0487u, 1u), 0x00000001u,
            // Full clear to (0, 0, 0.5, 1)
            header(0x0360u, 4u), 0u, 0u, f_half, f_one,
            header(0x043Eu, 1u), 0u, // ClearControl: scissor off
            header(0x0674u, 1u), 0x0000003Cu,
            // Partial scissor [32..96, 48..112] clear to (0, 1, 0, 1) -> must append ClearRectOp!
            header(0x0380u, 3u), 1u, (96u << 16) | 32u, (112u << 16) | 48u,
            header(0x0360u, 4u), 0u, f_one, 0u, f_one,
            header(0x043Eu, 1u), 0x100u, // ClearControl: bit 8 = use_scissor
            header(0x0674u, 1u), 0x0000003Cu,
            // Subch 4 DmaBufferClear: fill 256 bytes at 0x950000 with 0xDEADBEEF
            header(0x01C0u, 3u, 4u), 0xDEADBEEFu, 0u, (3u << 16) | 4u, // remap CONST_A, comp_sz=4B, dst_x=CONST_A(4)
            header(0x0102u, 2u, 4u), 0x00000000u, 0x00950000u,
            header(0x0106u, 1u, 4u), 64u, // 64 * 4B = 256B
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 8) | 2u, // LaunchDMA remap + dst_pitch + non-pipelined
            // Subch 4 DmaBufferCopy: copy 256 bytes 0x950000 -> 0x950200
            header(0x0100u, 4u, 4u), 0x00000000u, 0x00950000u, 0x00000000u, 0x00950200u,
            header(0x0106u, 1u, 4u), 256u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 7) | (1u << 8) | 2u,
        };
        fe8.ProcessPushbuffer(clr_dma_pb, sizeof(clr_dma_pb) / sizeof(clr_dma_pb[0]), 0x96000ull);
        fe8.EndFrame();
        if (fe8.Passes().empty() || !fe8.Passes()[0].clear_on_load ||
            fe8.Passes()[0].clear_rect_count != 1u ||
            fe8.Passes()[0].clear_rects[0].x0 != 32u || fe8.Passes()[0].clear_rects[0].x1 != 96u ||
            fe8.Passes()[0].clear_rects[0].y0 != 48u || fe8.Passes()[0].clear_rects[0].y1 != 112u ||
            fe8.GpuCopies().size() != 2u ||
            fe8.GpuCopies()[0].kind != gpu::GpuCopyKind::DmaBufferClear ||
            fe8.GpuCopies()[0].clear_value != 0xDEADBEEFu ||
            fe8.GpuCopies()[0].copy_bytes != 256u ||
            fe8.GpuCopies()[1].kind != gpu::GpuCopyKind::DmaBufferCopy ||
            fe8.GpuCopies()[1].dst_va != 0x950200ull) {
            std::fprintf(stderr, "self-test FAIL: partial-scissor ClearRectOp / DmaBufferClear+Copy failed (cr=%u copies=%zu)\n",
                         fe8.Passes().empty() ? 0u : fe8.Passes()[0].clear_rect_count,
                         fe8.GpuCopies().size());
            return 1;
        }
    }

    // 9. Partial-scissor clear ordering: partial -> full clear must split into 2 passes so
    //    LOAD_OP_CLEAR runs AFTER vkCmdClearAttachments, and RT / Zeta / DMA transitions after
    //    an empty partial-clear pass must preserve its clear_rects on the original pass.
    {
        static uint8_t s_dma_mem9[4096]{};
        std::memset(s_dma_mem9, 0, sizeof(s_dma_mem9));
        auto fe9_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe9 = *fe9_box;
        fe9.Init(nullptr, 256);
        fe9.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= 0x950000ull && gva < 0x951000ull) return s_dma_mem9 + (gva - 0x950000ull);
            return nullptr;
        }, nullptr);
        fe9.BeginFrame(1);
        const uint32_t f_one = 0x3F800000u;
        const uint32_t pb9[] = {
            // Bind 1280x720 RT_A = 0x970000
            header(0x0200u, 5u), 0x00000000u, 0x00970000u, 1280u, 720u, 0x000000CAu,
            header(0x0487u, 1u), 0x00000001u,
            // Partial scissor (0,0)-(640,360) clear to (0,0,0,0) -> Pass 0 (clear_rect_count=1, clear_on_load=false)
            header(0x0380u, 3u), 1u, (640u << 16) | 0u, (360u << 16) | 0u,
            header(0x0360u, 4u), 0u, 0u, 0u, 0u,
            header(0x043Eu, 1u), 0x101u, // ClearControl: respect_stencil_mask | use_scissor
            header(0x0674u, 1u), 0x0000003Cu,
            // Full scissor (0,0)-(1280,720) clear to (0,0,0,1) -> MUST start Pass 1 (not merge onto Pass 0!)
            header(0x0380u, 3u), 1u, (1280u << 16) | 0u, (720u << 16) | 0u,
            header(0x0360u, 4u), 0u, 0u, 0u, f_one,
            header(0x0674u, 1u), 0x0000003Cu,
            // Follow with another partial scissor on Pass 1, then switch RT to RT_B = 0x980000 -> MUST start Pass 2!
            header(0x0380u, 3u), 1u, (320u << 16) | 0u, (180u << 16) | 0u,
            header(0x0360u, 4u), f_one, 0u, 0u, f_one,
            header(0x0674u, 1u), 0x0000003Cu,
            header(0x0200u, 5u), 0x00000000u, 0x00980000u, 1280u, 720u, 0x000000CAu,
            // Partial scissor on RT_B (Pass 2, draw_count==0), then DMA clear -> before_pass_index MUST be 3 (after Pass 2)!
            header(0x0674u, 1u), 0x0000003Cu,
            header(0x01C0u, 3u, 4u), 0x12345678u, 0u, (3u << 16) | 4u,
            header(0x0102u, 2u, 4u), 0x00000000u, 0x00950000u,
            header(0x0106u, 1u, 4u), 16u,
            header(0x0107u, 1u, 4u), 1u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 8) | 2u,
            // Zeta switch after empty partial-clear pass -> MUST start Pass 3!
            header(0x03F8u, 2u), 0x00000000u, 0x00990000u,
        };
        fe9.ProcessPushbuffer(pb9, sizeof(pb9) / sizeof(pb9[0]), 0x97000ull);
        fe9.EndFrame();
        const auto& ps9 = fe9.Passes();
        if (ps9.size() < 4u ||
            ps9[0].rt_va != 0x970000ull || ps9[0].clear_on_load || ps9[0].clear_rect_count != 1u ||
            ps9[0].clear_rects[0].x1 != 640u || ps9[0].clear_rects[0].y1 != 360u ||
            ps9[1].rt_va != 0x970000ull || !ps9[1].clear_on_load || ps9[1].clear_color[3] != 1.0f ||
            ps9[1].clear_rect_count != 1u || ps9[1].clear_rects[0].x1 != 320u ||
            ps9[2].rt_va != 0x980000ull || ps9[2].clear_on_load || ps9[2].clear_rect_count != 1u ||
            ps9[3].clear_rect_count != 0u || ps9[3].zeta_va != 0x990000ull ||
            fe9.GpuCopies().size() != 1u || fe9.GpuCopies()[0].before_pass_index != 3u) {
            std::fprintf(stderr,
                         "self-test FAIL: partial-clear pass boundary ordering failed (passes=%zu copies=%zu bp=%u)\n",
                         ps9.size(), fe9.GpuCopies().size(),
                         fe9.GpuCopies().empty() ? 999u : fe9.GpuCopies()[0].before_pass_index);
            return 1;
        }
    }

    // Sub-test: Dual-mapped GMMU CPU-VA alias detection in IsRecentOrPassRt + rt_tile_info +
    // CopyBlockLinearToPitch remap src_bpp vs dst_bpp.
    {
        static uint8_t s_alias_mem[0x20000]{};
        std::memset(s_alias_mem, 0x11, 0x10000);         // stale RT RAM at cpu offset 0x0000..0xFFFF
        std::memset(s_alias_mem + 0x10000, 0x77, 0x10000); // sentinel staging RAM at cpu offset 0x10000..0x1FFFF
        constexpr uint64_t kCpuBase = 0x2000000ull;
        constexpr uint64_t kGpuAlias = 0x8120000000ull;
        constexpr uint64_t kStgVa = kCpuBase + 0x10000ull;
        auto fe10_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe10 = *fe10_box;
        fe10.Init(nullptr, 256u);
        fe10.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            if (gva >= kGpuAlias && gva < kGpuAlias + 0x10000ull) return s_alias_mem + (gva - kGpuAlias);
            if (gva >= kCpuBase && gva < kCpuBase + 0x20000ull) return s_alias_mem + (gva - kCpuBase);
            return nullptr;
        }, nullptr);
        fe10.BeginFrame(0);
        const uint32_t pb10[] = {
            header(0x0000u, 1u, 0u), 0xC797u, // Ampere3D (Switch 2 native GOB)
            header(0x0000u, 1u, 4u), 0xC7B5u, // CopyEngine
            // Render a 256x3 RGBA32F (0xC0) block-linear RT (tile_mode=0 -> bh=1) at kGpuAlias
            header(0x0200u, 9u, 0u), static_cast<uint32_t>(kGpuAlias >> 32), static_cast<uint32_t>(kGpuAlias),
            256u, 3u, 0xC0u, 0x00u, 1u, 0u, 0u,
            header(0x0487u, 1u, 0u), 1u,
            header(0x035Eu, 1u, 0u), 3u,
            header(0x0586u, 1u, 0u), 4u,
            header(0x0585u, 1u, 0u), 0u,
            // 1D !multi_line !remap DmaBufferCopy reading from 1:1 CPU alias kCpuBase -> kStgVa (4096 B).
            // Must recognize kCpuBase aliases RT kGpuAlias and skip CPU memcpy (preserving 0x77 sentinel).
            header(0x0100u, 7u, 4u), 0u, static_cast<uint32_t>(kCpuBase), 0u, static_cast<uint32_t>(kStgVa),
            0u, 0u, 4096u,
            header(0x00C0u, 1u, 4u), 0x182u, // src_pitch | dst_pitch | !multi_line | !remap
            // CopyBlockLinearToPitch with remap=1: src_num=1 (4B), dst_num=4 (16B), comp_sz=4 (bits 20..21=3).
            // gp.bpp MUST reflect src_bpp (4), not dst_bpp (16).
            header(0x01C2u, 1u, 4u), (0u << 0) | (0u << 4) | (0u << 8) | (0u << 12) | (3u << 16) | (0u << 20) | (3u << 24),
            header(0x0100u, 8u, 4u), static_cast<uint32_t>(kGpuAlias >> 32), static_cast<uint32_t>(kGpuAlias),
            0u, static_cast<uint32_t>(kStgVa), 0u, 256u * 16u, 256u, 3u,
            header(0x01CAu, 6u, 4u), 0u, 256u, 3u, 1u, 0u, 0u,
            header(0x00C0u, 1u, 4u), (1u << 10) | (1u << 9) | (1u << 8) | 2u, // remap | multi_line | dst_pitch
        };
        fe10.ProcessPushbuffer(pb10, sizeof(pb10) / sizeof(pb10[0]), 0x98000ull);
        fe10.EndFrame();
        const bool tile_ok = !fe10.Passes().empty() &&
                             ((fe10.Passes()[0].rt_tile_info & 0x1Fu) == 0x08u); // bh_log2=0, valid=1, maxwell=0
        const bool alias_skip_ok = (fe10.GpuCopies().size() >= 2u &&
                                    fe10.GpuCopies()[0].kind == gpu::GpuCopyKind::DmaBufferCopy &&
                                    fe10.GpuCopies()[0].skip_cpu_copy == 1u &&
                                    s_alias_mem[0x10000] == 0x77u);
        const bool remap_bpp_ok = (fe10.GpuCopies().size() >= 2u &&
                                   fe10.GpuCopies()[1].kind == gpu::GpuCopyKind::DmaImageToBuffer &&
                                   fe10.GpuCopies()[1].bpp == 4u);
        if (!tile_ok || !alias_skip_ok || !remap_bpp_ok) {
            std::fprintf(stderr,
                         "self-test FAIL: dual-mapped alias/tile_info/remap_bpp failed (tile=0x%x skip=%d stg=0x%02x bpp=%u)\n",
                         fe10.Passes().empty() ? 0u : fe10.Passes()[0].rt_tile_info,
                         alias_skip_ok ? 1 : 0, s_alias_mem[0x10000],
                         fe10.GpuCopies().size() >= 2u ? fe10.GpuCopies()[1].bpp : 99u);
            return 1;
        }
    }

    // Test 11: Stage1FrontEnd::ParkWords partial-resume compaction & shrink regression test.
    {
        static std::vector<uint8_t> s_park_mem(0x40000u, 0u);
        std::memset(s_park_mem.data(), 0, s_park_mem.size());
        auto fe11_box = std::make_unique<gpu::Stage1FrontEnd>();
        auto& fe11 = *fe11_box;
        fe11.Init(nullptr, 256u);
        fe11.SetGpuVaMapper([](uint64_t gva, void*) -> uint8_t* {
            return (gva < s_park_mem.size()) ? (s_park_mem.data() + gva) : nullptr;
        }, nullptr);
        fe11.BeginFrame(0);
        constexpr uint32_t kSemOff = 0x1000u;
        constexpr uint32_t kBatches = 40u;
        std::vector<uint32_t> pb;
        pb.reserve(410u);
        for (uint32_t b = 1u; b <= kBatches; ++b) {
            pb.clear();
            pb.push_back(header(0x0010u, 4u, 0u));
            pb.push_back(0u);
            pb.push_back(kSemOff);
            pb.push_back(b);
            pb.push_back(3u);
            for (uint32_t n = 0; n < 200u; ++n) pb.push_back(header(0x0040u, 1u, 0u)), pb.push_back(n);
            fe11.ProcessPushbuffer(pb.data(), pb.size(), 0x20000ull + b * 0x1000ull);
            if (b >= 2u) {
                const uint32_t rel = b - 1u;
                std::memcpy(s_park_mem.data() + kSemOff, &rel, sizeof(rel));
                fe11.ResumeParkedChannels();
            }
        }
        const uint32_t rel_all = kBatches;
        std::memcpy(s_park_mem.data() + kSemOff, &rel_all, sizeof(rel_all));
        fe11.ResumeParkedChannels();
        fe11.EndFrame();
        if (fe11.HasParkedChannels()) {
            std::fprintf(stderr, "self-test FAIL: ParkWords partial-resume left channel parked\n");
            return 1;
        }
    }

    std::printf("self-test PASS: Stage1 semaphore parking, compaction, shadow RAM 0x049, DMA-FIFO 0x158, occ spans, partial clears & GPU DMA OK\n");
    return 0;
}

static bool TestEarlyPipelineBuilds(gpu::ParallelRecorder& rec) {
    // Regression guard: concurrent RunParallelExact vs TryRunParallelForExact never hijacks workers.
    {
        struct StressCtx {
            std::atomic<uint64_t> sum{0};
            uint32_t magic = 0x5A5A1234u;
        };
        std::atomic<bool> stop_bg{false};
        std::atomic<uint32_t> bg_ok{1u};
        struct ThreadArg {
            gpu::ParallelRecorder* rec;
            std::atomic<bool>* stop;
            std::atomic<uint32_t>* ok;
        } targ{&rec, &stop_bg, &bg_ok};
        pthread_t th{};
        if (pthread_create(&th, nullptr, [](void* p) -> void* {
                auto* a = static_cast<ThreadArg*>(p);
                for (uint32_t iter = 0; iter < 300u && !a->stop->load(std::memory_order_relaxed); ++iter) {
                    StressCtx local{};
                    const uint32_t cnt = 64u + (iter & 31u);
                    const bool ran = a->rec->TryRunParallelForExact(
                        cnt, 4u,
                        [](uint32_t b, uint32_t e, uint32_t, void* u) {
                            auto* c = static_cast<StressCtx*>(u);
                            if (c->magic != 0x5A5A1234u) return;
                            c->sum.fetch_add(static_cast<uint64_t>(e - b), std::memory_order_relaxed);
                        },
                        &local);
                    if (ran && local.sum.load(std::memory_order_relaxed) != cnt) {
                        a->ok->store(0u, std::memory_order_relaxed);
                        break;
                    }
                    local.magic = 0u;
                }
                return nullptr;
            }, &targ) != 0) {
            return false;
        }
        for (uint32_t iter = 0; iter < 300u; ++iter) {
            StressCtx main_ctx{};
            const uint32_t cnt = 128u + (iter & 63u);
            rec.RunParallelExact(
                cnt, 4u,
                [](uint32_t b, uint32_t e, uint32_t, void* u) {
                    auto* c = static_cast<StressCtx*>(u);
                    if (c->magic != 0x5A5A1234u) return;
                    c->sum.fetch_add(static_cast<uint64_t>(e - b), std::memory_order_relaxed);
                },
                &main_ctx);
            if (main_ctx.sum.load(std::memory_order_relaxed) != cnt) {
                stop_bg.store(true, std::memory_order_relaxed);
                pthread_join(th, nullptr);
                return false;
            }
            main_ctx.magic = 0u;
        }
        stop_bg.store(true, std::memory_order_relaxed);
        pthread_join(th, nullptr);
        if (bg_ok.load(std::memory_order_relaxed) == 0u) return false;
    }

    auto& cache = rec.TestPipelineCache();
    rec.SetBgAsyncAcoEnabled(true);
    // Explicitly enable pso_tier0_fast for this unit test and restore previous value on exit.
    const uint32_t prev_tier0 = HOT_PARAM(pso_tier0_fast);
    {
        std::string err;
        (void)hot::GlobalHotConfig().StageTransaction({{"pso_tier0_fast", "1"}}, &err);
        (void)hot::GlobalHotConfig().CommitAtFrameBoundary(0ull);
    }
    struct RestoreTier0Guard {
        uint32_t prev;
        ~RestoreTier0Guard() {
            std::string err;
            (void)hot::GlobalHotConfig().StageTransaction({{"pso_tier0_fast", prev ? "1" : "0"}}, &err);
            (void)hot::GlobalHotConfig().CommitAtFrameBoundary(0ull);
        }
    } restore_tier0_guard{prev_tier0};
    const uint64_t t0_before = shader::GlobalPsoTelemetry().tier0_aco_n.load(std::memory_order_relaxed);
    const uint64_t t1_before = shader::GlobalPsoTelemetry().tier1_upgrade_n.load(std::memory_order_relaxed);
    // Salt the float constant mantissa per run so driver disk caches (e.g. NVIDIA GLCache) cannot
    // turn this cold Tier-0 -> Tier-1 test into a warm hit on repeat runs.
    const uint32_t cold_salt = static_cast<uint32_t>((platform::NowNs() ^ (static_cast<uint64_t>(getpid()) << 16)) & 0x003FFFFFull);
    // Drive both a single worker and a batch larger than the early queue (kMaxBgAcoThreads * 4).
    // Also exercises Strategy 3 Tier-0 fast ACO -> Tier-1 background upgrade + safe epoch retirement.
    constexpr uint32_t kEarlyLimit = 16u; // kMaxBgAcoThreads (4) * 4
    for (uint32_t n : {1u, kEarlyLimit + 4u}) {
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < n; ++i) {
            shader::Switch2GraphicsSpirvPair pair{};
            pair.ok = true;
            pair.frag_color_mask = 0xFu;
            pair.vs_spirv.assign(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
            pair.fs_spirv.assign(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
            for (auto& w : pair.vs_spirv) {
                if (w == 0xbf000000u) { w = 0xbf000000u | ((cold_salt + n * 32u + i) & 0x007FFFFFu); break; }
            }
            shader::DescriptorBindingSpec ubo{};
            ubo.count = 1u;
            ubo.stage_mask = 1u;
            pair.bindings.push_back(ubo);
            shader::PipelineCache::PendingAcoJob job{};
            shader::CompiledPipeline meta{};
            const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
            const uint64_t vs = 0x30000ull + n * 0x1000u + i * 0x100u;
            if (!cache.ReflectSwitch2Pipeline(vs, 0x20000ull, std::move(pair), nullptr, nullptr,
                    4u, 0u, fmt, 1u, 0u, 0xffffffffu, &fmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, true, &meta, &job)) return false;
            bool fresh = false;
            auto* cp = cache.PublishCompiledPipeline(std::move(meta), vs, 0u, 0x20000ull, true, &fresh);
            if (!cp || !fresh) return false;
            job.pipeline_id = cp->pipeline_id;
            ids.push_back(job.pipeline_id);
            cache.EnqueuePendingAco(std::move(job));
        }
        rec.BeginPendingPipelineBuilds();
        if (rec.BgAcoPendingCount() != std::min(n, kEarlyLimit)) return false;
        for (uint32_t id : ids) if (rec.FindPipelineById(id)->pipeline) return false;
        rec.FinalizePendingPipelines();
        if (rec.BgAcoPendingCount() || cache.HasPendingAco()) return false;
        for (uint32_t id : ids) if (!rec.FindPipelineById(id)->pipeline) return false;
        // Give background Tier-1 upgrade workers a short window to promote Tier-0 -> Tier-1 and reap safely.
        for (int w = 0; w < 200; ++w) {
            rec.DrainCompletedBgAco();
            bool any_t0 = false;
            for (uint32_t id : ids) {
                if (rec.FindPipelineById(id)->is_tier0) { any_t0 = true; break; }
            }
            if (!any_t0) break;
            usleep(5000);
        }
        cache.AdvanceRetireEpoch(1000ull + n);
        for (uint32_t id : ids) {
            const auto* fp = rec.FindPipelineById(id);
            if (!fp || !fp->pipeline || fp->is_tier0) return false;
        }
    }
    const uint64_t t0_after = shader::GlobalPsoTelemetry().tier0_aco_n.load(std::memory_order_relaxed);
    const uint64_t t1_after = shader::GlobalPsoTelemetry().tier1_upgrade_n.load(std::memory_order_relaxed);
    if (t0_after <= t0_before || t1_after <= t1_before) {
        std::fprintf(stderr, "vk-self-test FAIL: expected Tier-0 -> Tier-1 upgrades (t0=%llu t1=%llu)\n",
                     static_cast<unsigned long long>(t0_after - t0_before),
                     static_cast<unsigned long long>(t1_after - t1_before));
        return false;
    }
    return true;
}

int RunVkMultiFrameSelfTest(bool force_sw, uint32_t serial_ns_limit) {
    const uint64_t t0 = platform::NowNs();
    if (force_sw) {
        setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    }

    gpu::VkContext vk;
    if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
        if (!force_sw) {
            setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
            if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
                std::fprintf(stderr, "vk-self-test FAIL: VkContext::Init failed on both HW and llvmpipe\n");
                return 1;
            }
        } else {
            std::fprintf(stderr, "vk-self-test FAIL: VkContext::Init failed\n");
            return 1;
        }
    }
    std::printf("vk-self-test: Vulkan device = %s (occ_precise=%d)\n",
                vk.props.deviceName, vk.has_occlusion_query_precise ? 1 : 0);

    // Sparse guest fastmem backing (map 64 MiB at guest VA 0x1000000..0x5000000)
    constexpr uint64_t kGuestLo = 0x1000000ull;
    constexpr size_t kGuestSize = 64u << 20;
    void* raw_mem = mmap(nullptr, kGuestSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_mem == MAP_FAILED) {
        std::fprintf(stderr, "vk-self-test FAIL: mmap failed\n");
        vk.Shutdown();
        return 1;
    }
    auto* fastmem = static_cast<uint8_t*>(raw_mem) - kGuestLo;
    auto translate_va = [](uint64_t gva, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return gva;
        return 0ull;
    };
    auto translate_span = [](uint64_t gva, uint64_t* out_c, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    };
    auto translate_span_ts = [](uint64_t gva, uint64_t* out_c, uint32_t, void*) -> uint64_t {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
            if (out_c) *out_c = (kGuestLo + kGuestSize) - gva;
            return gva;
        }
        if (out_c) *out_c = 0ull;
        return 0ull;
    };

    auto rec_owner = std::make_unique<gpu::ParallelRecorder>();
    auto& rec = *rec_owner;
    if (!rec.Init(&vk)) {
        std::fprintf(stderr, "vk-self-test FAIL: ParallelRecorder::Init failed\n");
        munmap(raw_mem, kGuestSize);
        vk.Shutdown();
        return 1;
    }
    constexpr uint32_t W = gpu::ParallelRecorder::kRtWidth;
    constexpr uint32_t H = gpu::ParallelRecorder::kRtHeight;
    constexpr uint64_t kRtVa = 0x2000000ull;
    constexpr uint64_t kOccVisVa = 0x2800000ull;
    constexpr uint64_t kOccCulledVa = 0x2800010ull;

    rec.SetPresentSurface(kRtVa, W, H, false);
    rec.SetForceReadback(true);

    auto fe_owner = std::make_unique<gpu::Stage1FrontEnd>();
    auto& fe = *fe_owner;
    fe.Init(&rec.UboRing(), rec.DescriptorStride());
    fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
        if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
        return nullptr;
    }, fastmem);

    auto hdr = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (1u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto hdr_ni = [](uint32_t method, uint32_t count, uint32_t subch = 0u) -> uint32_t {
        return (3u << 29) | ((count & 0x1FFFu) << 16) | ((subch & 7u) << 13) | (method & 0x1FFFu);
    };
    auto f32u = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
    auto unpack_rgb = [&](uint32_t px, uint8_t& r, uint8_t& g, uint8_t& b) {
        const bool bgra = (rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_UNORM ||
                           rec.ReadbackFormat() == VK_FORMAT_B8G8R8A8_SRGB);
        const uint8_t c0 = static_cast<uint8_t>(px & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((px >> 8) & 0xFFu);
        const uint8_t c2 = static_cast<uint8_t>((px >> 16) & 0xFFu);
        r = bgra ? c2 : c0;
        g = c1;
        b = bgra ? c0 : c2;
    };

    int errs = 0;
    // Exercise the transition high-water mark plus deferred 64 KiB worker requests
    // in each frame slot. The following BeginFrame resets the bump pointer.
    for (uint32_t slot = 0; slot < gpu::ParallelRecorder::kUboSlots; ++slot) {
        fe.BeginFrame(slot);
        auto& ring = rec.UboRing();
        const size_t half = rec.UboSliceSize();
        const size_t prefix = slot * half + 50310144u;
        if (ring.UsedBytesSlot(slot) > prefix ||
            !ring.AllocateSlot(slot, prefix - ring.UsedBytesSlot(slot), 1, nullptr, nullptr)) {
            ++errs;
            continue;
        }
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t offset = 0;
            if (!ring.AllocateAtomicSlot(slot, 65536, 256, nullptr, nullptr, &offset) ||
                offset != prefix + i * 65536u || ring.UsedBytesSlot(slot) > (slot + 1) * half) {
                std::fprintf(stderr, "vk-self-test FAIL: deferred UBO capacity in slot %u\n", slot);
                ++errs;
                break;
            }
        }
    }
    // ---- Frame 0 (Slot 0): Full blue clear + partial-scissor green ClearRectOp ----
    {
        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const uint32_t pb0[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(0.0f), f32u(0.25f), f32u(0.75f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu, // full RT clear to blue
            hdr(0x0380u, 3u), 1u, (1280u << 16) | 640u, (720u << 16) | 360u,
            hdr(0x0360u, 4u), f32u(0.0f), f32u(1.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0x100u,
            hdr(0x0674u, 1u), 0x3Cu, // partial-scissor green box
        };
        fe.ProcessPushbuffer(pb0, sizeof(pb0) / sizeof(pb0[0]), 0x1010000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 0 render/readback failed\n");
            ++errs;
        } else {
            uint8_t r0, g0, b0, rc, gc, bc;
            unpack_rgb(px[64u * W + 64u], r0, g0, b0);
            unpack_rgb(px[540u * W + 960u], rc, gc, bc);
            if (r0 > 4u || g0 < 56u || g0 > 72u || b0 < 184u || b0 > 200u ||
                rc > 4u || gc < 248u || bc > 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 0 pixel mismatch outer=(%u,%u,%u) center=(%u,%u,%u)\n",
                             r0, g0, b0, rc, gc, bc);
                ++errs;
            }
        }
    }

    // ---- Frame 1 (Slot 1): Real VK_QUERY_TYPE_OCCLUSION visible (>1000 px) vs culled (0 px) -> fastmem ----
    {
        rec.BeginFrameSlot(1u);
        fe.BeginFrame(1u);
        std::memset(fastmem + kOccVisVa, 0xAA, 32);
        const uint32_t pb1[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(0.1f), f32u(0.1f), f32u(0.1f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu,
            // Query 0: large centered red triangle (visible >> 1000 px)
            hdr(0x054Cu, 1u), 1u,
            hdr(0x0545u, 1u), 1u,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(0.0f), f32u(0.8f), f32u(0.8f),
                                 f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x035Eu, 1u), 3u, hdr(0x0586u, 1u), 4u, hdr(0x0585u, 1u), 0u,
            hdr(0x0545u, 1u), 0u,
            hdr(0x06C0u, 4u), 0u, static_cast<uint32_t>(kOccVisVa), 0u, (21u << 23) | 2u,
            // Query 1: offscreen triangle (0 visible px)
            hdr(0x054Cu, 1u), 1u,
            hdr(0x0545u, 1u), 1u,
            hdr_ni(0x08E4u, 8u), f32u(5.0f), f32u(5.0f), f32u(0.05f), f32u(0.05f),
                                 f32u(0.0f), f32u(0.0f), f32u(1.0f), f32u(1.0f),
            hdr(0x035Eu, 1u), 3u, hdr(0x0586u, 1u), 4u, hdr(0x0585u, 1u), 0u,
            hdr(0x0545u, 1u), 0u,
            hdr(0x06C0u, 4u), 0u, static_cast<uint32_t>(kOccCulledVa), 0u, (21u << 23) | 2u,
        };
        fe.ProcessPushbuffer(pb1, sizeof(pb1) / sizeof(pb1[0]), 0x1020000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const gpu::OccQueryFrame occ_frame{&fe.OccSpans(), &fe.OccQueries()};
        // Exercise the real worker-to-primary retry on visible and occluded draws.
        static PFN_vkBeginCommandBuffer original_begin;
        static PFN_vkEndCommandBuffer original_end;
        static std::atomic<VkCommandBuffer> selected{};
        const char* fault = std::getenv("MARIACHII_TEST_SECONDARY_OOM");
        if (fault) {
            original_begin = vk.BeginCommandBuffer;
            original_end = vk.EndCommandBuffer;
            vk.BeginCommandBuffer = [](VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) -> VkResult {
                VkCommandBuffer empty = VK_NULL_HANDLE;
                if ((bi->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) &&
                    selected.compare_exchange_strong(empty, cb) &&
                    std::strcmp(std::getenv("MARIACHII_TEST_SECONDARY_OOM"), "begin") == 0)
                    return VK_ERROR_OUT_OF_HOST_MEMORY;
                return original_begin(cb, bi);
            };
            vk.EndCommandBuffer = [](VkCommandBuffer cb) -> VkResult {
                const auto result = original_end(cb);
                return cb == selected.load() && result == VK_SUCCESS ? VK_ERROR_OUT_OF_DEVICE_MEMORY : result;
            };
        }
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies(),
                                                &fe.InlineCopyData(), &occ_frame);
        if (fault) {
            vk.BeginCommandBuffer = original_begin;
            vk.EndCommandBuffer = original_end;
            if (!selected.load()) ++errs;
        }
        rec.CompleteSlotFence(1u);
        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                               false, 0.0, 123456789ull, true);
        uint64_t q_vis[2]{}, q_cul[2]{};
        std::memcpy(q_vis, fastmem + kOccVisVa, sizeof(q_vis));
        std::memcpy(q_cul, fastmem + kOccCulledVa, sizeof(q_cul));
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px || q_vis[0] <= 1000ull || q_vis[1] != 123456789ull ||
            q_cul[0] != 0ull || q_cul[1] != 123456789ull) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 1 occ readback wrong vis=(%llu,ts=%llu) cul=(%llu,ts=%llu)\n",
                         static_cast<unsigned long long>(q_vis[0]), static_cast<unsigned long long>(q_vis[1]),
                         static_cast<unsigned long long>(q_cul[0]), static_cast<unsigned long long>(q_cul[1]));
            ++errs;
        } else {
            uint8_t rc, gc, bc;
            unpack_rgb(px[540u * W + 960u], rc, gc, bc);
            if (rc < 240u || gc > 10u || bc > 10u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 1 red triangle center=(%u,%u,%u)\n", rc, gc, bc);
                ++errs;
            }
            std::printf("vk-self-test: Frame 1 ParallelRecorder occ vis=%llu px, culled=%llu px\n",
                        static_cast<unsigned long long>(q_vis[0]), static_cast<unsigned long long>(q_cul[0]));
        }
    }

    // ---- Frame 2 (Slot 0 reuse): Multi-frame slot cycling + clean orange clear ----
    {
        rec.BeginFrameSlot(0u, 2u);
        fe.BeginFrame(2u);
        const uint32_t pb2[] = {
            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
            hdr(0x0487u, 1u), 1u,
            hdr(0x0360u, 4u), f32u(1.0f), f32u(0.5f), f32u(0.0f), f32u(1.0f),
            hdr(0x043Eu, 1u), 0u,
            hdr(0x0674u, 1u), 0x3Cu,
        };
        fe.ProcessPushbuffer(pb2, sizeof(pb2) / sizeof(pb2[0]), 0x1030000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        const uint32_t* px = rec.ReadbackRgbaPtr();
        if (!ft.ok || !px) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame 2 render/readback failed\n");
            ++errs;
        } else {
            uint8_t r, g, b;
            unpack_rgb(px[200u * W + 300u], r, g, b);
            if (r < 248u || g < 120u || g > 136u || b > 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame 2 orange pixel=(%u,%u,%u)\n", r, g, b);
                ++errs;
            }
        }
    }

    // ---- Hardware Depth-Test Occlusion Check (z=0.8 occluded by depth=0.5 -> 0 px; z=0.2 passes -> >1000 px) ----
    if (vk.CmdBeginQuery != nullptr && vk.CmdEndQuery != nullptr && vk.CreateQueryPool != nullptr) {
        constexpr uint32_t DW = 256u, DH = 256u;
        VkImage d_img = VK_NULL_HANDLE;
        VkDeviceMemory d_mem = VK_NULL_HANDLE;
        VkImageView d_view = VK_NULL_HANDLE;
        VkQueryPool d_qp = VK_NULL_HANDLE;
        VkDescriptorSetLayout d_dsl = VK_NULL_HANDLE;
        VkPipelineLayout d_pl = VK_NULL_HANDLE;
        VkPipeline d_pipe = VK_NULL_HANDLE;
        VkCommandPool d_cp = VK_NULL_HANDLE;
        VkCommandBuffer d_cb = VK_NULL_HANDLE;
        VkBuffer ubo_buf = VK_NULL_HANDLE;
        VkDeviceMemory ubo_mem = VK_NULL_HANDLE;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_D32_SFLOAT;
        ici.extent = {DW, DH, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        bool ok_d = (vk.CreateImage(vk.device, &ici, nullptr, &d_img) == VK_SUCCESS);
        VkMemoryRequirements mr{};
        if (ok_d) {
            vk.GetImageMemoryRequirements(vk.device, d_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                     vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            ok_d = (vk.AllocateMemory(vk.device, &mai, nullptr, &d_mem) == VK_SUCCESS &&
                    vk.BindImageMemory(vk.device, d_img, d_mem, 0) == VK_SUCCESS);
        }
        if (ok_d) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = d_img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_D32_SFLOAT;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
            ok_d = (vk.CreateImageView(vk.device, &ivci, nullptr, &d_view) == VK_SUCCESS);
        }
        if (ok_d) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0u, VK_QUERY_TYPE_OCCLUSION, 2u, 0u};
            ok_d = (vk.CreateQueryPool(vk.device, &qpci, nullptr, &d_qp) == VK_SUCCESS);
        }
        if (ok_d) {
            VkDescriptorSetLayoutBinding b0{0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 1u, &b0};
            ok_d = (vk.CreateDescriptorSetLayout(vk.device, &dci, nullptr, &d_dsl) == VK_SUCCESS);
        }
        if (ok_d) {
            VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0u, 1u, &d_dsl, 0u, nullptr};
            ok_d = (vk.CreatePipelineLayout(vk.device, &plci, nullptr, &d_pl) == VK_SUCCESS);
        }
        if (ok_d) {
            VkShaderModuleCreateInfo vsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0u, sizeof(gpu::kTestVertSpv), gpu::kTestVertSpv};
            VkShaderModule vsm = VK_NULL_HANDLE;
            ok_d = vk.CreateShaderModule(vk.device, &vsci, nullptr, &vsm) == VK_SUCCESS;
            if (ok_d) {
                // This query pass has only a depth attachment.
                VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                      nullptr, 0u, VK_SHADER_STAGE_VERTEX_BIT, vsm, "main", nullptr};
                VkPipelineVertexInputStateCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
                VkPipelineInputAssemblyStateCreateInfo ia{};
                ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
                ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkPipelineViewportStateCreateInfo vp{};
                vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
                vp.viewportCount = 1u; vp.scissorCount = 1u;
                VkPipelineRasterizationStateCreateInfo rs{};
                rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
                rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{};
                ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
                ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                VkPipelineDepthStencilStateCreateInfo ds{};
                ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
                ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_FALSE; ds.depthCompareOp = VK_COMPARE_OP_LESS;
                VkPipelineColorBlendStateCreateInfo cb{};
                cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                VkDynamicState dyns[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                VkPipelineDynamicStateCreateInfo dyn{};
                dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
                dyn.dynamicStateCount = 2u; dyn.pDynamicStates = dyns;
                VkPipelineRenderingCreateInfo rci{};
                rci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
                rci.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rci,
                                                  VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 1u, &stage,
                                                  &vi, &ia, nullptr, &vp, &rs, &ms, &ds, &cb, &dyn, d_pl, VK_NULL_HANDLE, 0u, VK_NULL_HANDLE, -1};
                ok_d = (vk.CreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1u, &gpci, nullptr, &d_pipe) == VK_SUCCESS);
            }
            if (vsm) vk.DestroyShaderModule(vk.device, vsm, nullptr);
        }
        if (ok_d) {
            VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0u, vk.graphics_queue_family};
            ok_d = (vk.CreateCommandPool(vk.device, &cpci, nullptr, &d_cp) == VK_SUCCESS);
            if (ok_d) {
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, d_cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                ok_d = (vk.AllocateCommandBuffers(vk.device, &cbai, &d_cb) == VK_SUCCESS);
            }
        }
        if (ok_d) {
            // Seed UBO in rec.UboRing() and bind descriptor buffer via rec's descriptor layout stride
            float ubo_data[32]{0.0f, 0.0f, 0.8f, 0.8f, 1.0f, 1.0f, 1.0f, 1.0f};
            uint64_t ubo_va = 0ull;
            rec.UboRing().PushCopy(ubo_data, sizeof(ubo_data), 256u, &ubo_va);
            rec.UboRing().FlushWritten();
            size_t dsz = 0u, b0_off = 0u;
            vk.GetDescriptorSetLayoutSizeEXT(vk.device, d_dsl, &dsz);
            vk.GetDescriptorSetLayoutBindingOffsetEXT(vk.device, d_dsl, 0u, &b0_off);
            const size_t dbuf_sz = (dsz > 256u ? dsz : 256u);
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0u, dbuf_sz,
                                   VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                   VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr};
            ok_d = (vk.CreateBuffer(vk.device, &bci, nullptr, &ubo_buf) == VK_SUCCESS);
            if (ok_d) {
                VkMemoryRequirements bmr{};
                vk.GetBufferMemoryRequirements(vk.device, ubo_buf, &bmr);
                VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0u};
                VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, bmr.size,
                                          vk.FindMemoryType(bmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
                void* mapped = nullptr;
                ok_d = (vk.AllocateMemory(vk.device, &bmai, nullptr, &ubo_mem) == VK_SUCCESS &&
                        vk.BindBufferMemory(vk.device, ubo_buf, ubo_mem, 0) == VK_SUCCESS &&
                        vk.MapMemory(vk.device, ubo_mem, 0, dbuf_sz, 0, &mapped) == VK_SUCCESS);
                if (ok_d) {
                    VkDescriptorAddressInfoEXT dai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, ubo_va, sizeof(ubo_data), VK_FORMAT_UNDEFINED};
                    VkDescriptorGetInfoEXT dgi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, nullptr, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, {}};
                    dgi.data.pUniformBuffer = &dai;
                    vk.GetDescriptorEXT(vk.device, &dgi, vk.desc_buf_props.uniformBufferDescriptorSize,
                                        static_cast<uint8_t*>(mapped) + b0_off);
                    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, ubo_buf};
                    const VkDeviceAddress db_va = vk.GetBufferDeviceAddress(vk.device, &bdai);

                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    vk.BeginCommandBuffer(d_cb, &bi);
                    vk.CmdResetQueryPool(d_cb, d_qp, 0u, 2u);
                    VkImageMemoryBarrier to_da{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, d_img,
                                               {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u}};
                    vk.CmdPipelineBarrier(d_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                                          0u, 0u, nullptr, 0u, nullptr, 1u, &to_da);
                    VkRenderingAttachmentInfo datt{};
                    datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                    datt.imageView = d_view;
                    datt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                    datt.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    datt.clearValue.depthStencil = {0.5f, 0u};
                    VkRenderingInfo ri{};
                    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                    ri.renderArea = {{0, 0}, {DW, DH}};
                    ri.layerCount = 1u;
                    ri.pDepthAttachment = &datt;
                    vk.CmdBeginRendering(d_cb, &ri);
                    vk.CmdBindPipeline(d_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pipe);
                    VkDescriptorBufferBindingInfoEXT dbbi{VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT, nullptr, db_va,
                                                          VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
                    vk.CmdBindDescriptorBuffersEXT(d_cb, 1u, &dbbi);
                    const uint32_t bidx = 0u;
                    const VkDeviceSize boff = 0u;
                    vk.CmdSetDescriptorBufferOffsetsEXT(d_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, d_pl, 0u, 1u, &bidx, &boff);
                    VkRect2D sc{{0, 0}, {DW, DH}};
                    vk.CmdSetScissor(d_cb, 0u, 1u, &sc);
                    const VkQueryControlFlags qf = vk.has_occlusion_query_precise
                                                       ? static_cast<VkQueryControlFlags>(VK_QUERY_CONTROL_PRECISE_BIT) : 0u;
                    // Query 0: depth=0.8 >= 0.5 -> depth-occluded (0 px!)
                    VkViewport vp_occ{0.0f, 0.0f, static_cast<float>(DW), static_cast<float>(DH), 0.8f, 0.8f};
                    vk.CmdSetViewport(d_cb, 0u, 1u, &vp_occ);
                    vk.CmdBeginQuery(d_cb, d_qp, 0u, qf);
                    vk.CmdDraw(d_cb, 3u, 1u, 0u, 0u);
                    vk.CmdEndQuery(d_cb, d_qp, 0u);
                    // Query 1: depth=0.2 < 0.5 -> visible (>1000 px!)
                    VkViewport vp_vis{0.0f, 0.0f, static_cast<float>(DW), static_cast<float>(DH), 0.2f, 0.2f};
                    vk.CmdSetViewport(d_cb, 0u, 1u, &vp_vis);
                    vk.CmdBeginQuery(d_cb, d_qp, 1u, qf);
                    vk.CmdDraw(d_cb, 3u, 1u, 0u, 0u);
                    vk.CmdEndQuery(d_cb, d_qp, 1u);
                    vk.CmdEndRendering(d_cb);
                    vk.EndCommandBuffer(d_cb);

                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &d_cb, 0u, nullptr};
                    vk.QueueSubmit(vk.graphics_queue, 1u, &si, VK_NULL_HANDLE);
                    vk.DeviceWaitIdle(vk.device);
                    uint64_t dres[2]{999ull, 0ull};
                    vk.GetQueryPoolResults(vk.device, d_qp, 0u, 2u, sizeof(dres), dres, sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                    std::printf("vk-self-test: Depth-test occ occluded=%llu px, visible=%llu px\n",
                                static_cast<unsigned long long>(dres[0]), static_cast<unsigned long long>(dres[1]));
                    if (dres[0] != 0ull || dres[1] <= 1000ull) {
                        std::fprintf(stderr, "vk-self-test FAIL: depth-test occ unexpected occluded=%llu visible=%llu\n",
                                     static_cast<unsigned long long>(dres[0]), static_cast<unsigned long long>(dres[1]));
                        ++errs;
                    }
                    vk.UnmapMemory(vk.device, ubo_mem);
                }
            }
        }
        if (!ok_d) {
            std::fprintf(stderr, "vk-self-test FAIL: depth-test occlusion setup failed\n");
            ++errs;
        }
        vk.DeviceWaitIdle(vk.device);
        if (ubo_buf) vk.DestroyBuffer(vk.device, ubo_buf, nullptr);
        if (ubo_mem) vk.FreeMemory(vk.device, ubo_mem, nullptr);
        if (d_cp) vk.DestroyCommandPool(vk.device, d_cp, nullptr);
        if (d_pipe) vk.DestroyPipeline(vk.device, d_pipe, nullptr);
        if (d_pl) vk.DestroyPipelineLayout(vk.device, d_pl, nullptr);
        if (d_dsl) vk.DestroyDescriptorSetLayout(vk.device, d_dsl, nullptr);
        if (d_qp) vk.DestroyQueryPool(vk.device, d_qp, nullptr);
        if (d_view) vk.DestroyImageView(vk.device, d_view, nullptr);
        if (d_img) vk.DestroyImage(vk.device, d_img, nullptr);
        if (d_mem) vk.FreeMemory(vk.device, d_mem, nullptr);
    }

    // ---- GPU 128-bit Block-Hash SSBO Readback Self-Test (multi-block skip + 1-bit flip + CPU patch invalidation) ----
    {
        constexpr uint64_t kSrcVa = 0x3000000ull;
        constexpr uint64_t kDstVa = 0x3010000ull;
        constexpr uint32_t kBufBytes = 16384u; // 4 blocks of 4 KiB (1024 words each)
        constexpr uint32_t kBufWords = kBufBytes / 4u;
        for (uint32_t w = 0u; w < kBufWords; ++w) {
            const uint32_t val = 0x10000000u ^ (w * 0x01010101u);
            std::memcpy(fastmem + kSrcVa + w * 4u, &val, 4u);
            std::memcpy(fastmem + kDstVa + w * 4u, &val, 4u);
        }
        rec.SetForceSsboBlockHash(true);
        const uint64_t src_hva = rec.TestEnsureGwSsbo(fastmem, kSrcVa, kBufBytes,
                                                      translate_va, nullptr, translate_span);
        const uint64_t dst_hva = rec.TestEnsureGwSsbo(fastmem, kDstVa, kBufBytes,
                                                      translate_va, nullptr, translate_span);
        if (src_hva == 0ull || dst_hva == 0ull) {
            std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash ResolvePersistentSsbo failed\n");
            ++errs;
        } else {
            auto run_ssbo_frame = [&](uint32_t slot, const std::vector<gpu::GpuCopyPacket>& copies,
                                      const std::vector<uint8_t>* inline_data) {
                rec.BeginFrameSlot(slot);
                fe.BeginFrame(slot);
                const uint32_t pb[] = {
                    hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                    hdr(0x0487u, 1u), 1u,
                    hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                    hdr(0x043Eu, 1u), 0u,
                    hdr(0x0674u, 1u), 0x3Cu,
                };
                fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                fe.EndFrame();
                rec.UboRing().FlushWritten();
                rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                        translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                        nullptr, &copies);
                rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                        &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                        inline_data, nullptr);
                rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, true);
            };
            gpu::GpuCopyPacket cp_full{};
            cp_full.kind = gpu::GpuCopyKind::DmaBufferCopy;
            cp_full.before_pass_index = 0u;
            cp_full.src_va = kSrcVa;
            cp_full.dst_va = kDstVa;
            cp_full.copy_bytes = kBufBytes;

            // Frame A: cold prime (hashes both newly-created 4-block SSBOs: kSrcVa + kDstVa = 8 blocks, skips 0/8)
            run_ssbo_frame(0u, {cp_full}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 8u || rec.LastRbHashSkippedBlocks() != 0u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame A checked=%llu skipped=%llu (want 8/0)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame B: unchanged content -> must skip 4/4 blocks
            run_ssbo_frame(1u, {cp_full}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame B checked=%llu skipped=%llu (want 4/4)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame C: 1-bit flip in block 2 (word 2048+77) via GPU InlineBufferWrite into kSrcVa -> DmaBufferCopy kDstVa
            // Both kSrcVa (InlineBufferWrite) and kDstVa (DmaBufferCopy) are scheduled -> 8 blocks checked, 6/8 skipped (3/4 each).
            constexpr uint32_t kFlipWord = 2048u + 77u;
            uint32_t flipped_val = 0u;
            std::memcpy(&flipped_val, fastmem + kDstVa + kFlipWord * 4u, 4u);
            flipped_val ^= (1u << 19);
            std::vector<uint8_t> flip_bytes(4u);
            std::memcpy(flip_bytes.data(), &flipped_val, 4u);
            gpu::GpuCopyPacket cp_flip{};
            cp_flip.kind = gpu::GpuCopyKind::InlineBufferWrite;
            cp_flip.before_pass_index = 0u;
            cp_flip.src_va = 0u;
            cp_flip.dst_va = kSrcVa + kFlipWord * 4u;
            cp_flip.copy_bytes = 4u;
            run_ssbo_frame(0u, {cp_flip, cp_full}, &flip_bytes);
            uint32_t got_word = 0u;
            std::memcpy(&got_word, fastmem + kDstVa + kFlipWord * 4u, 4u);
            if (rec.LastRbHashCheckedBlocks() != 8u || rec.LastRbHashSkippedBlocks() != 6u || got_word != flipped_val) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame C checked=%llu skipped=%llu word=0x%08x (want 8/6/0x%08x)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()),
                             got_word, flipped_val);
                ++errs;
            }

            // Frame D: guest CPU modifies block 0 (word 10) -> PreSync CmdUpdateBuffer invalidates block 0 hash,
            // while a 4-byte tail DmaBufferCopy schedules kDstVa for readback -> must check block 0 and skip 3/4.
            const uint32_t cpu_val = 0x55AA1234u;
            std::memcpy(fastmem + kDstVa + 10u * 4u, &cpu_val, 4u);
            gpu::GpuCopyPacket cp_tail{};
            cp_tail.kind = gpu::GpuCopyKind::DmaBufferCopy;
            cp_tail.before_pass_index = 0u;
            cp_tail.src_va = kSrcVa + (kBufWords - 1u) * 4u;
            cp_tail.dst_va = kDstVa + (kBufWords - 1u) * 4u;
            cp_tail.copy_bytes = 4u;
            run_ssbo_frame(1u, {cp_tail}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 3u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame D checked=%llu skipped=%llu (want 4/3)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            }

            // Frame E: steady again after CPU patch -> must skip 4/4 blocks
            run_ssbo_frame(0u, {cp_tail}, nullptr);
            if (rec.LastRbHashCheckedBlocks() != 4u || rec.LastRbHashSkippedBlocks() != 4u) {
                std::fprintf(stderr, "vk-self-test FAIL: SsboBlockHash Frame E checked=%llu skipped=%llu (want 4/4)\n",
                             static_cast<unsigned long long>(rec.LastRbHashCheckedBlocks()),
                             static_cast<unsigned long long>(rec.LastRbHashSkippedBlocks()));
                ++errs;
            } else {
                std::printf("vk-self-test: SsboBlockHash 4-block skip/1-bit-flip/CPU-patch-invalidation PASS\n");
            }

            // Frame F: 256 KiB DmaBufferCopy from GPU-zeroed UAV into a brand-new staging dst
            // pre-populated with stale non-zero floats (e.g. 0x3ebacd58 / 0x80000000) must read
            // back all 256 KiB of zeros into guest RAM (regression for >128 KiB GPU->CPU readback).
            constexpr uint64_t kZeroSrcVa = 0x3200000ull;
            constexpr uint64_t kStaleDstVa = 0x3280000ull;
            constexpr uint32_t kRb256Bytes = 256u * 1024u;
            std::memset(fastmem + kZeroSrcVa, 0, kRb256Bytes);
            for (uint32_t off = 0u; off < kRb256Bytes; off += 16u) {
                const uint32_t stale[4] = {0x3ebacd58u, 0xbe602c9eu, 0x80000000u, 0x42b99a42u};
                std::memcpy(fastmem + kStaleDstVa + off, stale, sizeof(stale));
            }
            if (rec.TestEnsureGwSsbo(fastmem, kZeroSrcVa, kRb256Bytes, translate_va, nullptr, translate_span) == 0ull) {
                std::fprintf(stderr, "vk-self-test FAIL: TestEnsureGwSsbo(256 KiB zero src) failed\n");
                ++errs;
            } else {
                gpu::GpuCopyPacket cp_256{};
                cp_256.kind = gpu::GpuCopyKind::DmaBufferCopy;
                cp_256.before_pass_index = 0u;
                cp_256.src_va = kZeroSrcVa;
                cp_256.dst_va = kStaleDstVa;
                cp_256.copy_bytes = kRb256Bytes;
                run_ssbo_frame(1u, {cp_256}, nullptr);
                uint32_t nonzero_cnt = 0u;
                uint32_t first_bad = 0u;
                for (uint32_t off = 0u; off < kRb256Bytes; off += 4u) {
                    uint32_t w = 0u;
                    std::memcpy(&w, fastmem + kStaleDstVa + off, 4u);
                    if (w != 0u) {
                        if (nonzero_cnt == 0u) first_bad = w;
                        ++nonzero_cnt;
                    }
                }
                if (nonzero_cnt != 0u) {
                    std::fprintf(stderr, "vk-self-test FAIL: 256 KiB zero DmaBufferCopy readback left %u nonzero words (first=0x%08x)\n",
                                 nonzero_cnt, first_bad);
                    ++errs;
                } else {
                    std::printf("vk-self-test: 256 KiB DmaBufferCopy zero-over-stale GPU->CPU readback PASS\n");
                }
            }

            // Frame F2: UE5 FRHIGPUBufferReadback 4-slot ring regression under passive_overlap=true +
            // priority_only=true drain (sync_mode=1 live PS5 path). Verifies DmaBufferCopy staging
            // destinations are never demoted to GpuOnly by nocs_passive_skip or skipped by
            // priority_only=true drain before NVN fence signaling.
            {
                constexpr uint64_t kRingSrcVa = 0x3300000ull;
                constexpr uint64_t kRingDstBase = 0x3320000ull;
                constexpr uint32_t kRingSlotStride = 0x40000ull; // 256 KiB apart
                constexpr uint32_t kRingSizes[4] = {16384u, 16384u, 16384u, 131072u}; // <=64 KiB + >64 KiB
                std::memset(fastmem + kRingSrcVa, 0, 131072u);
                if (rec.TestEnsureGwSsbo(fastmem, kRingSrcVa, 131072u, translate_va, nullptr, translate_span) == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: TestEnsureGwSsbo(ring src) failed\n");
                    ++errs;
                } else {
                    rec.TestSetPassiveOverlap(true);
                    bool f2_ok = true;
                    for (uint32_t f = 0u; f < 12u && f2_ok; ++f) {
                        const uint32_t slot = f & 1u;
                        const uint32_t ridx = f & 3u;
                        const uint64_t dst_va = kRingDstBase + static_cast<uint64_t>(ridx) * kRingSlotStride;
                        const uint32_t rsz = kRingSizes[ridx];
                        const uint32_t sentinel = 0xB98E0481u | (ridx << 4u);
                        const uint32_t want_w0 = 0x00000001u + f;
                        const uint32_t want_wlast = 0x00000100u + f;
                        // Fill staging dst in guest RAM with negative garbage before GPU copy.
                        for (uint32_t off = 0u; off < rsz; off += 4u) {
                            std::memcpy(fastmem + dst_va + off, &sentinel, 4u);
                        }
                        std::vector<uint8_t> inl(8u);
                        std::memcpy(inl.data(), &want_w0, 4u);
                        std::memcpy(inl.data() + 4u, &want_wlast, 4u);
                        gpu::GpuCopyPacket cp_w0{};
                        cp_w0.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_w0.before_pass_index = 0u;
                        cp_w0.src_va = 0u;
                        cp_w0.dst_va = kRingSrcVa;
                        cp_w0.copy_bytes = 4u;
                        gpu::GpuCopyPacket cp_wl{};
                        cp_wl.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_wl.before_pass_index = 0u;
                        cp_wl.src_va = 4u;
                        cp_wl.dst_va = kRingSrcVa + rsz - 4u;
                        cp_wl.copy_bytes = 4u;
                        gpu::GpuCopyPacket cp_rb{};
                        cp_rb.kind = gpu::GpuCopyKind::DmaBufferCopy;
                        cp_rb.before_pass_index = 0u;
                        cp_rb.src_va = kRingSrcVa;
                        cp_rb.dst_va = dst_va;
                        cp_rb.copy_bytes = rsz;
                        const std::vector<gpu::GpuCopyPacket> copies = {cp_w0, cp_wl, cp_rb};

                        rec.BeginFrameSlot(slot);
                        fe.BeginFrame(slot);
                        const uint32_t pb[] = {
                            hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                            hdr(0x0487u, 1u), 1u,
                            hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                            hdr(0x043Eu, 1u), 0u,
                            hdr(0x0674u, 1u), 0x3Cu,
                        };
                        fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                        fe.EndFrame();
                        rec.UboRing().FlushWritten();
                        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                                nullptr, &copies);
                        rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                                &inl, nullptr);
                        rec.CompleteSlotFence(slot);
                        if (!rec.HasPendingDmaSsboReadbacks(slot)) {
                            std::fprintf(stderr, "vk-self-test FAIL: Frame F2 f=%u HasPendingDmaSsboReadbacks was false before priority drain\n", f);
                            ++errs;
                            f2_ok = false;
                            break;
                        }
                        // Exact on_guest_snap_done drain: priority_only=true!
                        rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull,
                                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                               /*priority_only=*/true);
                        uint32_t got_w0 = 0u, got_wl = 0u;
                        std::memcpy(&got_w0, fastmem + dst_va, 4u);
                        std::memcpy(&got_wl, fastmem + dst_va + rsz - 4u, 4u);
                        if (rec.HasPendingDmaSsboReadbacks(slot) || got_w0 != want_w0 || got_wl != want_wlast) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame F2 passive_overlap priority_only f=%u ridx=%u sz=%u pending_dma=%d w0=0x%08x(want 0x%08x) wl=0x%08x(want 0x%08x)\n",
                                         f, ridx, rsz, rec.HasPendingDmaSsboReadbacks(slot) ? 1 : 0,
                                         got_w0, want_w0, got_wl, want_wlast);
                            ++errs;
                            f2_ok = false;
                        }
                        // Complete full drain to match on_deferred_drain cleanup before slot reuse.
                        rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull,
                                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                               /*priority_only=*/false);
                    }
                    rec.TestSetPassiveOverlap(false);
                    if (f2_ok) {
                        std::printf("vk-self-test: Frame F2 passive_overlap priority_only 4-slot DmaBufferCopy ring PASS (12 frames)\n");
                    }
                }
            }

            // Frame G/H: >512 KiB (2 MiB) GW SSBO sparse per-4KiB-page sync + readback on a mixed CPU+GPU page.
            // GPU writes 0x11223344 at +0x1408c0; CPU writes 0xAABBCCDD at +0x140a20 (same 4 KiB page 0x140!).
            // Both must stay coherent without either side clobbering the other.
            {
                constexpr uint64_t kLargeGwVa = 0x3400000ull;
                constexpr uint32_t kLargeGwSz = 2u * 1024u * 1024u;
                constexpr uint32_t kGpuOff = 0x1408c0u;
                constexpr uint32_t kCpuOff = 0x140a20u;
                std::memset(fastmem + kLargeGwVa, 0, kLargeGwSz);
                const uint64_t large_hva = rec.TestEnsureGwSsbo(
                    fastmem, kLargeGwVa, kLargeGwSz, translate_va, nullptr, translate_span, true);
                const uint64_t sub_gpu_hva = rec.TestEnsureGwSsbo(
                    fastmem, kLargeGwVa + kGpuOff, 256u, translate_va, nullptr, translate_span, true);
                const uint64_t sub_cpu_hva = rec.TestEnsureRoSsbo(
                    fastmem, kLargeGwVa + kCpuOff, 256u, translate_va, nullptr, translate_span, true);
                if (large_hva == 0ull || sub_gpu_hva != large_hva + kGpuOff || sub_cpu_hva != large_hva + kCpuOff) {
                    std::fprintf(stderr, "vk-self-test FAIL: large GW SSBO sub-alias mismatch\n");
                    ++errs;
                } else {
                    std::vector<uint8_t> gpu_val_bytes(4u);
                    const uint32_t kGpuMagic = 0x11223344u;
                    std::memcpy(gpu_val_bytes.data(), &kGpuMagic, 4u);
                    gpu::GpuCopyPacket cp_gpu{};
                    cp_gpu.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_gpu.before_pass_index = 0u;
                    cp_gpu.src_va = 0u;
                    cp_gpu.dst_va = kLargeGwVa + kGpuOff;
                    cp_gpu.copy_bytes = 4u;
                    run_ssbo_frame(0u, {cp_gpu}, &gpu_val_bytes);
                    // Now CPU writes a sibling word inside the exact same 4 KiB page (0x140a20).
                    const uint32_t kCpuMagic = 0xAABBCCDDu;
                    std::memcpy(fastmem + kLargeGwVa + kCpuOff, &kCpuMagic, 4u);
                    run_ssbo_frame(1u, {}, nullptr);
                    uint32_t ram_gpu = 0u;
                    std::memcpy(&ram_gpu, fastmem + kLargeGwVa + kGpuOff, 4u);
                    const uint32_t pool_gpu = rec.TestReadSsboPoolU32(large_hva + kGpuOff);
                    const uint32_t pool_cpu = rec.TestReadSsboPoolU32(large_hva + kCpuOff);
                    if (ram_gpu != kGpuMagic || pool_gpu != kGpuMagic || pool_cpu != kCpuMagic) {
                        std::fprintf(stderr, "vk-self-test FAIL: large GW SSBO mixed 4KiB page ram_gpu=0x%08x pool_gpu=0x%08x pool_cpu=0x%08x\n",
                                     ram_gpu, pool_gpu, pool_cpu);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: >512 KiB GW SSBO sparse mixed-page CPU/GPU sync+readback PASS\n");
                    }
                }
            }

            // An isolated append crosses a bloom page, then relocates up to a neighbour
            // and finally absorbs it. Both old bytes and newly visible bytes must survive.
            {
                constexpr uint64_t base = 0x3710000ull - 32;
                constexpr uint32_t magic = 0x81c32041u;
                std::memset(fastmem + base, 0, 576);
                for (uint32_t off : {0u, 32u, 508u, 512u})
                    std::memcpy(fastmem + base + off, &magic, 4u);
                auto grow = [&](uint32_t size) {
                    return rec.TestEnsureGwSsbo(fastmem, base, size, translate_va, nullptr, translate_span, true);
                };
                auto alias = [&](uint32_t off) {
                    return rec.TestEnsureRoSsbo(fastmem, base + off, 4, translate_va, nullptr, translate_span, true);
                };
                const uint64_t first = grow(32);
                const uint64_t initial_alias = alias(4);
                const auto before = rec.LastStorageTiming();
                const uint64_t extended = grow(96);
                const uint64_t tail = alias(32);
                const uint64_t neighbour = rec.TestEnsureGwSsbo(
                    fastmem, base + 512, 64, translate_va, nullptr, translate_span, true);
                const uint64_t moved = grow(512);
                const uint64_t last = alias(508);
                const uint64_t beside = alias(516);
                const auto after = rec.LastStorageTiming();
                const uint64_t joined = grow(516);
                if (!first || initial_alias != first + 4 || extended != first || tail != extended + 32 ||
                    !neighbour || !moved || moved == extended || last != moved + 508 || beside != neighbour + 4 ||
                    after.rebuilds != before.rebuilds || !joined || alias(572) != joined + 572 ||
                    rec.TestCountGwSsbosCovering(base + 512) != 1 ||
                    rec.TestReadSsboPoolU32(joined) != magic || rec.TestReadSsboPoolU32(joined + 32) != magic ||
                    rec.TestReadSsboPoolU32(joined + 508) != magic || rec.TestReadSsboPoolU32(joined + 512) != magic) {
                    std::fprintf(stderr, "vk-self-test FAIL: incremental GW growth and aliasing\n");
                    ++errs;
                } else {
                    std::printf("vk-self-test: incremental GW growth and aliasing PASS\n");
                }
            }

            // Frame I: RO -> GW promotion must absorb overlapping GW sub-entries (no split-brain duplicates)
            // while preserving live GPU data and sparse CPU/GPU shadow tracking.
            {
                constexpr uint64_t kSplitBase = 0x3800000ull;
                constexpr uint32_t kSplitBigSz = 2u * 1024u * 1024u;
                constexpr uint32_t kSubOff = 0x80000u;
                std::memset(fastmem + kSplitBase, 0, kSplitBigSz);
                const uint64_t sub_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSplitBase + kSubOff, 4096u, translate_va, nullptr, translate_span, true);
                const uint64_t ro_hva = rec.TestEnsureRoSsbo(
                    fastmem, kSplitBase, kSplitBigSz, translate_va, nullptr, translate_span, true);
                std::vector<uint8_t> sub_bytes(4u);
                const uint32_t kSubMagic = 0xDEADBEEFu;
                std::memcpy(sub_bytes.data(), &kSubMagic, 4u);
                gpu::GpuCopyPacket cp_sub{};
                cp_sub.kind = gpu::GpuCopyKind::InlineBufferWrite;
                cp_sub.before_pass_index = 0u;
                cp_sub.src_va = 0u;
                cp_sub.dst_va = kSplitBase + kSubOff;
                cp_sub.copy_bytes = 4u;
                run_ssbo_frame(0u, {cp_sub}, &sub_bytes);
                // CPU writes next word (+4) BEFORE promotion -> promotion's SyncGpuWrittenEntry must sync +4
                // into the absorbed page without clobbering +0 (0xDEADBEEF).
                const uint32_t kCpuNext = 0x55667788u;
                std::memcpy(fastmem + kSplitBase + kSubOff + 4u, &kCpuNext, 4u);
                // Promote the covering 2 MiB RO entry to GW: must absorb kSplitBase + kSubOff cleanly.
                const uint64_t promo_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSplitBase, kSplitBigSz, translate_va, nullptr, translate_span, true);
                const uint32_t cover_cnt = rec.TestCountGwSsbosCovering(kSplitBase + kSubOff);
                const uint32_t preserved_gpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff);
                run_ssbo_frame(1u, {}, nullptr);
                // Next frame: CPU writes +8 -> PreSyncActiveGpuWrittenSsbos must sync +8 cleanly too.
                const uint32_t kCpuNext2 = 0x99AABBCCu;
                std::memcpy(fastmem + kSplitBase + kSubOff + 8u, &kCpuNext2, 4u);
                run_ssbo_frame(0u, {}, nullptr);
                const uint32_t after_gpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff);
                const uint32_t after_cpu = rec.TestReadSsboPoolU32(promo_hva + kSubOff + 4u);
                const uint32_t after_cpu2 = rec.TestReadSsboPoolU32(promo_hva + kSubOff + 8u);
                if (sub_hva == 0ull || ro_hva == 0ull || promo_hva == 0ull || cover_cnt != 1u ||
                    preserved_gpu != kSubMagic || after_gpu != kSubMagic || after_cpu != kCpuNext ||
                    after_cpu2 != kCpuNext2) {
                    std::fprintf(stderr, "vk-self-test FAIL: RO->GW split-brain unify cover=%u pres=0x%08x after_gpu=0x%08x after_cpu=0x%08x after_cpu2=0x%08x\n",
                                 cover_cnt, preserved_gpu, after_gpu, after_cpu, after_cpu2);
                    ++errs;
                } else {
                    std::printf("vk-self-test: RO->GW promotion split-brain unification PASS\n");
                }
            }

            // Frame J: >512 KiB (2.75 MiB) GPU-written scene buffer created over non-zero recycled guest RAM
            // while kDirtyPageCpuBit is still set (stale dp_prev_ / frozen offscreen flush):
            // 1. PreSyncActiveGpuWrittenSsbos must NOT clobber GPU-written unshadowed pages with stale RAM.
            // 2. Sub-range RO alias (EnsureLargeShadowRangeSafe + SyncLargeShadowSubRange) must NOT clobber GPU data.
            // 3. Subsequent genuine CPU write on that same 4 KiB page MUST still propagate to GPU cleanly.
            // 4. Dormant >16 frames with an untouched dirty-page bit must NOT evict the live GPU buffer.
            {
                constexpr uint64_t kSceneVa = 0x3C00000ull;
                constexpr uint32_t kSceneSz = 2752512u; // 0x2a0000 (4096 * 672 B)
                constexpr uint32_t kPage100Off = 100u * 4096u;
                std::vector<uint8_t> dp_storage(4u * cpu::kDirtyPageEntries, 0u);
                uint8_t* dp_tables[4]{
                    dp_storage.data() + 0u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 1u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 2u * cpu::kDirtyPageEntries,
                    dp_storage.data() + 3u * cpu::kDirtyPageEntries,
                };
                // Fill guest RAM with non-zero stale recycled pattern (simulating freed buffer before GPUScene alloc).
                for (uint32_t off = 0u; off < kSceneSz; off += 16u) {
                    const uint32_t pat[4]{0x1f151c99u, off >> 4, 0xffffffffu, 0x00011c99u};
                    std::memcpy(fastmem + kSceneVa + off, pat, 16u);
                }
                rec.SetDirtyPageRing(dp_tables);
                rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                // Mark dirty bit across entire buffer (pre-existing CPU writes in table 0).
                cpu::MarkGuestDirtyPages(dp_tables[0], kSceneVa, kSceneSz);

                const uint64_t scene_hva = rec.TestEnsureGwSsbo(
                    fastmem, kSceneVa, kSceneSz, translate_va, nullptr, translate_span, true);
                if (scene_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: LargeShadow scene alloc failed\n");
                    ++errs;
                } else {
                    // Frame J0: GPU writes valid primitive word at unshadowed page 100 (+0x64000).
                    constexpr uint32_t kGpuPrim = 0xCAFE0001u;
                    std::vector<uint8_t> prim_bytes(4u);
                    std::memcpy(prim_bytes.data(), &kGpuPrim, 4u);
                    gpu::GpuCopyPacket cp_prim{};
                    cp_prim.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_prim.before_pass_index = 0u;
                    cp_prim.src_va = 0u;
                    cp_prim.dst_va = kSceneVa + kPage100Off;
                    cp_prim.copy_bytes = 4u;
                    run_ssbo_frame(0u, {cp_prim}, &prim_bytes);

                    // Frame J1: Same frozen dirty table 0 (simulating offscreen flush) + Frame J2 rotated table 1
                    // (dp_prev_ = table 0 still dirty!). PreSync MUST keep kGpuPrim intact!
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    run_ssbo_frame(1u, {}, nullptr);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t after_presync = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);

                    // Bind RO sub-range covering page 100 -> EnsureLargeShadowRangeSafe + SyncLargeShadowSubRange
                    // MUST NOT overwrite kGpuPrim with stale 0x1f151c99 from guest RAM!
                    const uint64_t ro_sub_hva = rec.TestEnsureRoSsbo(
                        fastmem, kSceneVa + kPage100Off, 4096u, translate_va, nullptr, translate_span, true);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t after_ro_sub = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);

                    // Now CPU genuinely modifies +0x64004 on page 100 -> MUST propagate while keeping +0x64000!
                    constexpr uint32_t kNewCpu = 0xBEEF0002u;
                    std::memcpy(fastmem + kSceneVa + kPage100Off + 4u, &kNewCpu, 4u);
                    cpu::MarkGuestDirtyPages(dp_tables[3], kSceneVa + kPage100Off, 16u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t after_cpu_gpu = rec.TestReadSsboPoolU32(scene_hva + kPage100Off);
                    const uint32_t after_cpu_new = rec.TestReadSsboPoolU32(scene_hva + kPage100Off + 4u);

                    if (ro_sub_hva != scene_hva + kPage100Off || after_presync != kGpuPrim ||
                        after_ro_sub != kGpuPrim || after_cpu_gpu != kGpuPrim || after_cpu_new != kNewCpu) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: LargeShadow stale-RAM guard presync=0x%08x ro_sub=0x%08x "
                                     "after_gpu=0x%08x after_cpu=0x%08x (want 0x%08x / 0x%08x)\n",
                                     after_presync, after_ro_sub, after_cpu_gpu, after_cpu_new, kGpuPrim, kNewCpu);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: >512 KiB LargeShadow stale-RAM & sub-range guard PASS\n");
                    }
                }
                uint8_t* null_dp[4]{nullptr, nullptr, nullptr, nullptr};
                rec.SetDirtyPageRing(null_dp);
            }

            // Frame K: Multi-buffered GPU->CPU readback ring & exact-base >512 KiB LargeShadow regressions:
            // K1: Async concurrent_guest drain while cur_dirty_ring_idx_ == slot_didx must NOT mistake
            //     the slot's own pre-dispatch CPU clear in dp_tables[slot_didx] for a post-slot write.
            // K2: A 3-frame ring buffer (period=3) drained during Frame F+1 must NOT lose readbacks
            //     when an unrelated neighbor shares its 16 KiB dirty page in dp_tables[cur_didx].
            // K3: A one-shot transient buffer (prev_rb==0) overwritten by Guest CPU in dp_tables[(cur+1)&3]
            //     with the exact pre-GPU ABA value (1.0f -> GPU 0.0f -> CPU 1.0f) MUST keep CPU's 1.0f.
            // K4: Exact-base (off==0) hit on a >512 KiB UsesLargeShadow() GW entry with want_sz<=512 KiB
            //     must shadow pages beyond Page 0 so GPU writes at +0x1000 drain into guest RAM.
            {
                std::vector<uint8_t> k_dp_storage(4u * cpu::kDirtyPageEntries, 0u);
                uint8_t* k_dp[4]{
                    k_dp_storage.data() + 0u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 1u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 2u * cpu::kDirtyPageEntries,
                    k_dp_storage.data() + 3u * cpu::kDirtyPageEntries,
                };
                rec.SetDirtyPageRing(k_dp);

                // A real split in the middle of a writer, with an unchanged first and last page.
                struct MiddlePage {
                    uint64_t guest, cpu;
                    static uint64_t Translate(uint64_t va, void* user) {
                        const auto& m = *static_cast<const MiddlePage*>(user);
                        if (va - m.guest < 4096u) return m.cpu + (va - m.guest);
                        return va >= kGuestLo && va < kGuestLo + kGuestSize ? va : 0ull;
                    }
                    static uint64_t Span(uint64_t va, uint64_t* n, void* user) {
                        const uint64_t cpu = Translate(va, user);
                        if (n) *n = cpu ? 4096u - (va & 4095u) : 0u;
                        return cpu;
                    }
                    static uint64_t Worker(uint64_t va, uint64_t* n, uint32_t, void* user) {
                        return Span(va, n, user);
                    }
                };
                auto submit_ssbo_only = [&](uint32_t slot, const std::vector<gpu::GpuCopyPacket>& copies,
                                            const std::vector<uint8_t>* inline_data, MiddlePage* map = nullptr) {
                    rec.BeginFrameSlot(slot);
                    fe.BeginFrame(slot);
                    const uint32_t pb[] = {
                        hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), W, H, 0x000000D5u,
                        hdr(0x0487u, 1u), 1u,
                        hdr(0x0360u, 4u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
                        hdr(0x043Eu, 1u), 0u,
                        hdr(0x0674u, 1u), 0x3Cu,
                    };
                    fe.ProcessPushbuffer(pb, sizeof(pb) / sizeof(pb[0]), 0x1040000ull);
                    fe.EndFrame();
                    rec.UboRing().FlushWritten();
                    rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                            map ? MiddlePage::Translate : +translate_va, map, &fe.MutableComputes(),
                                            map ? MiddlePage::Span : +translate_span,
                                            map ? MiddlePage::Worker : +translate_span_ts, nullptr, &copies);
                    rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                            &fe.DrawResourcesList(), &fe.Computes(), &copies,
                                            inline_data, nullptr);
                };

                // K1 + K2: 3-slot ring slot (0x4F000 B at 4 KiB-aligned, non-16 KiB-aligned VA).
                constexpr uint64_t kRingSlotVa = 0x4003000ull; // shares 16 KiB page 0x4000000 with neighbor 0x4002000
                constexpr uint64_t kNeighborVa = 0x4002000ull;
                constexpr uint32_t kRingSlotSz = 0x4F000u;     // 323,584 B (<= 512 KiB)
                std::memset(fastmem + kRingSlotVa, 0xFF, kRingSlotSz);
                std::memset(fastmem + kRingSlotVa, 0x00, 16u); // CPU pre-cleared 16B header
                rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                cpu::MarkGuestDirtyPages(k_dp[0], kRingSlotVa, 8192u);
                const uint64_t ring_hva = rec.TestEnsureGwSsbo(
                    fastmem, kRingSlotVa, kRingSlotSz, translate_va, nullptr, translate_span, true);
                if (ring_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K ring slot alloc failed\n");
                    ++errs;
                } else {
                    // K1: GPU writes header=0x10B at +0x0 and record=0xCAFE0001 at +0x1000.
                    // Drain slot 0 with concurrent_guest=true BEFORE rotating cur_dirty_ring_idx_ (still 0 == slot_didx!).
                    const uint32_t k1_vals[2]{0x0000010Bu, 0xCAFE0001u};
                    std::vector<uint8_t> k1_bytes(8u);
                    std::memcpy(k1_bytes.data(), k1_vals, 8u);
                    gpu::GpuCopyPacket cp_k1a{}, cp_k1b{};
                    cp_k1a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k1a.src_va = 0u;
                    cp_k1a.dst_va = kRingSlotVa;
                    cp_k1a.copy_bytes = 4u;
                    cp_k1b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k1b.src_va = 4u;
                    cp_k1b.dst_va = kRingSlotVa + 0x1000u;
                    cp_k1b.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k1a, cp_k1b}, &k1_bytes);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k1_hdr = 0u, got_k1_rec = 0u;
                    std::memcpy(&got_k1_hdr, fastmem + kRingSlotVa, 4u);
                    std::memcpy(&got_k1_rec, fastmem + kRingSlotVa + 0x1000u, 4u);
                    if (got_k1_hdr != k1_vals[0] || got_k1_rec != k1_vals[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K1 same-slot dirty-ring async drain dropped "
                                     "hdr=0x%08x rec=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_k1_hdr, got_k1_rec, k1_vals[0], k1_vals[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K1 same-slot dirty-ring async drain PASS\n");
                    }

                    // K2: Advance 2 idle frames (period = 3), then CPU clears header back to 0 in table 3,
                    // GPU writes 0x10C on frame +3 (slot 1), then next frame seals table 0 with a neighbor
                    // dirtying the shared 16 KiB page (0x4002000) before slot 1 drains!
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);

                    std::memset(fastmem + kRingSlotVa, 0x00, 16u);
                    cpu::MarkGuestDirtyPages(k_dp[3], kRingSlotVa, 4096u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    const uint32_t k2_val = 0x0000010Cu;
                    std::vector<uint8_t> k2_bytes(4u);
                    std::memcpy(k2_bytes.data(), &k2_val, 4u);
                    gpu::GpuCopyPacket cp_k2{};
                    cp_k2.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k2.src_va = 0u;
                    cp_k2.dst_va = kRingSlotVa;
                    cp_k2.copy_bytes = 4u;
                    submit_ssbo_only(1u, {cp_k2}, &k2_bytes);
                    // Simulate next frame sealing (cur_didx = 0 != slot_didx = 3) with a neighbor in the
                    // same 16 KiB page marking k_dp[0] CPU-dirty before slot 1 drains.
                    const uint32_t neigh = 0x12345678u;
                    std::memcpy(fastmem + kNeighborVa, &neigh, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[0], kNeighborVa, 4u);
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    rec.CompleteSlotFence(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k2_hdr = 0u;
                    std::memcpy(&got_k2_hdr, fastmem + kRingSlotVa, 4u);
                    if (got_k2_hdr != k2_val) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K2 3-slot ring shared-16KiB-page drain dropped "
                                     "hdr=0x%08x (want 0x%08x)\n",
                                     got_k2_hdr, k2_val);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K2 3-slot ring shared-16KiB-page drain PASS\n");
                    }
                }

                // K3: One-shot transient buffer (prev_rb==0) ABA overwrite in post-slot table (cur_didx+1)&3
                // MUST preserve Guest CPU's 1.0f rather than clobbering it with GPU's stale 0.0f.
                constexpr uint64_t kTransVa = 0x4100000ull;
                constexpr uint32_t kTransSz = 4096u;
                const uint32_t kOneF = 0x3F800000u;
                std::memset(fastmem + kTransVa, 0, kTransSz);
                std::memcpy(fastmem + kTransVa, &kOneF, 4u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                const uint64_t trans_hva = rec.TestEnsureGwSsbo(
                    fastmem, kTransVa, kTransSz, translate_va, nullptr, translate_span, true);
                if (trans_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K3 transient alloc failed\n");
                    ++errs;
                } else {
                    const uint32_t kZero = 0u;
                    std::vector<uint8_t> z_bytes(4u);
                    std::memcpy(z_bytes.data(), &kZero, 4u);
                    gpu::GpuCopyPacket cp_k3{};
                    cp_k3.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k3.src_va = 0u;
                    cp_k3.dst_va = kTransVa;
                    cp_k3.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k3}, &z_bytes);
                    // Guest CPU concurrently writes ABA value 1.0f into post-slot live table k_dp[2] before drain.
                    std::memcpy(fastmem + kTransVa, &kOneF, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[2], kTransVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k3 = 0u;
                    std::memcpy(&got_k3, fastmem + kTransVa, 4u);
                    if (got_k3 != kOneF) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K3 transient post-slot ABA overwrite clobbered "
                                     "val=0x%08x (want 0x%08x)\n",
                                     got_k3, kOneF);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K3 post-slot transient ABA guard PASS\n");
                    }
                }

                // K4: Exact-base (off==0) hit on a >512 KiB UsesLargeShadow() GW SSBO with want_sz<=512 KiB
                // must ensure sparse shadow pages beyond Page 0 so writes at +0x1000 drain into guest RAM.
                constexpr uint64_t kMergedVa = 0x4200000ull;
                constexpr uint32_t kMergedSz = 0x9F000u; // 651,264 B (> 512 KiB -> UsesLargeShadow() == true)
                constexpr uint32_t kSubSlotSz = 0x4F000u;
                std::memset(fastmem + kMergedVa, 0xFF, kMergedSz);
                std::memset(fastmem + kMergedVa, 0x00, 16u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/false);
                // First create the merged >512 KiB entry (initially shadows only Page 0), then hit exact base
                // with a <=512 KiB write slice (matching a 3-slot ring's Slot 0 inside a merged 651 KiB entry).
                const uint64_t merged_hva = rec.TestEnsureGwSsbo(
                    fastmem, kMergedVa, kMergedSz, translate_va, nullptr, translate_span, true);
                const uint64_t exact_base_hva = rec.TestEnsureGwSsbo(
                    fastmem, kMergedVa, kSubSlotSz, translate_va, nullptr, translate_span, true);
                if (merged_hva == 0ull || exact_base_hva != merged_hva) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K4 merged exact-base alloc mismatch\n");
                    ++errs;
                } else {
                    const uint32_t k4_vals[2]{0x0000010Bu, 0xBEEF010Bu};
                    std::vector<uint8_t> k4_bytes(8u);
                    std::memcpy(k4_bytes.data(), k4_vals, 8u);
                    gpu::GpuCopyPacket cp_k4a{}, cp_k4b{};
                    cp_k4a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k4a.src_va = 0u;
                    cp_k4a.dst_va = kMergedVa;
                    cp_k4a.copy_bytes = 4u;
                    cp_k4b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k4b.src_va = 4u;
                    cp_k4b.dst_va = kMergedVa + 0x1000u; // Page 1 (beyond 4 KiB Page 0!)
                    cp_k4b.copy_bytes = 4u;
                    submit_ssbo_only(1u, {cp_k4a, cp_k4b}, &k4_bytes);
                    rec.CompleteSlotFence(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k4_p0 = 0u, got_k4_p1 = 0u;
                    std::memcpy(&got_k4_p0, fastmem + kMergedVa, 4u);
                    std::memcpy(&got_k4_p1, fastmem + kMergedVa + 0x1000u, 4u);
                    if (got_k4_p0 != k4_vals[0] || got_k4_p1 != k4_vals[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K4 exact-base LargeShadow beyond-Page-0 drain "
                                     "p0=0x%08x p1=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_k4_p0, got_k4_p1, k4_vals[0], k4_vals[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K4 exact-base LargeShadow beyond-Page-0 drain PASS\n");
                    }
                }

                // K5: One-shot 0->non-zero GPU writeback on a shared 16 KiB page (neighbor dirtied
                // post_dp1 under concurrent_guest=true, same_slot_dp=true) must still land via CAS 0->val
                // without clobbering the neighbor's CPU write.
                constexpr uint64_t kK5Va = 0x4300000ull;
                constexpr uint64_t kK5NeighVa = 0x4302000ull; // same 16 KiB dirty page as kK5Va
                constexpr uint32_t kK5Sz = 4096u;
                const uint32_t kK5GpuVal = 0x00120003u;
                const uint32_t kK5NeighVal = 0xCAFEBABEu;
                std::memset(fastmem + kK5Va, 0, 16384u);
                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                const uint64_t k5_hva = rec.TestEnsureGwSsbo(
                    fastmem, kK5Va, kK5Sz, translate_va, nullptr, translate_span, true);
                if (k5_hva == 0ull) {
                    std::fprintf(stderr, "vk-self-test FAIL: Frame K5 alloc failed\n");
                    ++errs;
                } else {
                    std::vector<uint8_t> k5_bytes(4u);
                    std::memcpy(k5_bytes.data(), &kK5GpuVal, 4u);
                    gpu::GpuCopyPacket cp_k5{};
                    cp_k5.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_k5.src_va = 0u;
                    cp_k5.dst_va = kK5Va;
                    cp_k5.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_k5}, &k5_bytes);
                    // Neighbor on the same 16 KiB dirty page writes into post-slot live table k_dp[2].
                    std::memcpy(fastmem + kK5NeighVa, &kK5NeighVal, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[2], kK5NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_k5 = 0u, got_k5_neigh = 0u;
                    std::memcpy(&got_k5, fastmem + kK5Va, 4u);
                    std::memcpy(&got_k5_neigh, fastmem + kK5NeighVa, 4u);
                    if (got_k5 != kK5GpuVal || got_k5_neigh != kK5NeighVal) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame K5 one-shot 0->nz shared-16KiB-page drain "
                                     "val=0x%08x (want 0x%08x) neigh=0x%08x (want 0x%08x)\n",
                                     got_k5, kK5GpuVal, got_k5_neigh, kK5NeighVal);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame K5 one-shot 0->nz shared-16KiB-page drain PASS\n");
                    }
                }

                // Frame L: UsesLargeShadow() (>512 KiB) PreSync & sub-entry absorption regressions:
                // L1: CPU writes to uninstantiated pages (+0xc000, +0x12000) of a 516 KiB GW SSBO after
                //     stale last_presync_frame (!use_dp, dirty bit aged out past dp_win) MUST propagate
                //     into ssbo_pool_ (even when a sub-range write materializes +0xc000 on the same frame).
                // L2: Creating a >512 KiB GW SSBO that absorbs an un-presynced inner GW entry MUST
                //     preserve CPU writes on the inner slice AND reset gw_drain_count to 0.
                // L3: A stale dp_prev_ 16 KiB neighbor dirty bit (!cpu_touched_cur) MUST NOT overwrite
                //     GPU-written words back to pre-GPU guest RAM via kSsboWordGpuWrote ABA.
                {
                    constexpr uint64_t kL1Va = 0x4900000ull;
                    // > kLargeShadowFullRangeMaxBytes (2 MiB) so pages 12 & 18 start uninstantiated
                    constexpr uint32_t kL1Sz = gpu::ParallelRecorder::kLargeShadowFullRangeMaxBytes + 16384u;
                    constexpr uint32_t kL1Off12 = 0xC000u;
                    constexpr uint32_t kL1Off18 = 0x12000u;
                    const uint32_t kBvhHdr[2]{0x00120003u, 0x00000004u};
                    std::memset(fastmem + kL1Va, 0, kL1Sz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l1_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL1Va, kL1Sz, translate_va, nullptr, translate_span, true);
                    // L1a: Write BVH header to uninstantiated page 12 with no current dirty-page bit while
                    //      entry is still active (use_dp=true): sub-range binding materializes page 12 via
                    //      EnsureLargeShadowPageSafe -> cur_h != init_page_hashes[12] -> needs_init_sync!
                    // L1b: Write BVH header to uninstantiated page 18, let entry go dormant past 16+3 frames
                    //      so last_presync_frame ages past dp_win (!use_dp), then wake at base (without
                    //      materializing page 18): !use_dp init_page_hashes scan must sync page 18!
                    std::memcpy(fastmem + kL1Va + kL1Off12, kBvhHdr, sizeof(kBvhHdr));
                    std::memcpy(fastmem + kL1Va + kL1Off18, kBvhHdr, sizeof(kBvhHdr));
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL1Va + kL1Off12, 4096u, translate_va, nullptr, translate_span, false);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    const uint32_t got_l1_12a = rec.TestReadSsboPoolU32(l1_hva + kL1Off12);
                    const uint32_t got_l1_12b = rec.TestReadSsboPoolU32(l1_hva + kL1Off12 + 4u);
                    // Advance 20 idle frames without touching kL1Va so last_used_frame+16 < cf and
                    // last_presync_frame stops advancing past dp_win (!use_dp on wake).
                    for (uint32_t idle = 0u; idle < 20u; ++idle) {
                        rec.SetCurrentDirtyTableIndex((2u + idle) & 3u, /*scrub_retired=*/true);
                        run_ssbo_frame((1u + idle) & 1u, {}, nullptr);
                    }
                    // Wake at base (page 0 only) — page 18 is still uninstantiated!
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL1Va, 256u, translate_va, nullptr, translate_span, false);
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l1_18a = rec.TestReadSsboPoolU32(l1_hva + kL1Off18);
                    const uint32_t got_l1_18b = rec.TestReadSsboPoolU32(l1_hva + kL1Off18 + 4u);
                    if (got_l1_12a != kBvhHdr[0] || got_l1_12b != kBvhHdr[1] ||
                        got_l1_18a != kBvhHdr[0] || got_l1_18b != kBvhHdr[1]) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L1 LargeShadow !use_dp uninstantiated CPU write "
                                     "p12=[0x%08x,0x%08x] p18=[0x%08x,0x%08x] (want [0x%08x,0x%08x])\n",
                                     got_l1_12a, got_l1_12b, got_l1_18a, got_l1_18b, kBvhHdr[0], kBvhHdr[1]);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L1 LargeShadow !use_dp & init_page_hashes sync PASS\n");
                    }

                    // L2: New >512 KiB GW entry absorbing an inner un-presynced GW entry resets gw_drain_count
                    //     and preserves fresh CPU writes inside the absorbed slice.
                    constexpr uint64_t kL2BaseVa = 0x4500000ull;
                    constexpr uint64_t kL2InnerOff = 0xC000u;
                    constexpr uint32_t kL2InnerSz = 16384u;
                    constexpr uint32_t kL2OuterSz = 528384u;
                    const uint32_t kL2CpuVal = 0x13572468u;
                    std::memset(fastmem + kL2BaseVa, 0, kL2OuterSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    (void)rec.TestEnsureGwSsbo(
                        fastmem, kL2BaseVa + kL2InnerOff, kL2InnerSz, translate_va, nullptr, translate_span, true);
                    rec.TestSetSsboDrainCount(kL2BaseVa + kL2InnerOff, 7u);
                    // Advance one frame so inner entry's last_presync_frame != cur_frame, then CPU writes inner.
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(0u, {}, nullptr);
                    std::memcpy(fastmem + kL2BaseVa + kL2InnerOff, &kL2CpuVal, 4u);
                    cpu::MarkGuestDirtyPages(k_dp[3], kL2BaseVa + kL2InnerOff, 16u);
                    rec.SetCurrentDirtyTableIndex(3u, /*scrub_retired=*/true);
                    const uint64_t l2_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL2BaseVa, kL2OuterSz, translate_va, nullptr, translate_span, true);
                    const uint16_t l2_drain_cnt = rec.TestGetSsboDrainCount(kL2BaseVa);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l2 = rec.TestReadSsboPoolU32(l2_hva + kL2InnerOff);
                    if (got_l2 != kL2CpuVal || l2_drain_cnt != 0u) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L2 absorb LargeShadow val=0x%08x (want 0x%08x) "
                                     "gw_drain_count=%u (want 0)\n",
                                     got_l2, kL2CpuVal, static_cast<unsigned>(l2_drain_cnt));
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L2 LargeShadow absorb sync & gw_drain_count reset PASS\n");
                    }

                    // L2b: Dormant GW SSBO read as DmaBufferCopy source (host coherent after >16 frames):
                    //      PreSync must wake the dormant source GW entry so fresh CPU writes propagate
                    //      into ssbo_pool_ before vkCmdCopyBuffer copies src -> dst!
                    {
                        constexpr uint64_t kDmaSrcVa = 0x4C00000ull;
                        constexpr uint64_t kDmaDstVa = 0x4C01000ull;
                        constexpr uint32_t kDmaSz = 4096u;
                        const uint32_t kStaleVal = 0x00000001u;
                        const uint32_t kFreshVal = 0x000003B3u;
                        std::memset(fastmem + kDmaSrcVa, 0, kDmaSz * 2u);
                        std::memcpy(fastmem + kDmaSrcVa, &kStaleVal, 4u);
                        std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                        rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                        const uint64_t src_hva = rec.TestEnsureGwSsbo(
                            fastmem, kDmaSrcVa, kDmaSz, translate_va, nullptr, translate_span, true);
                        const uint64_t dst_hva = rec.TestEnsureGwSsbo(
                            fastmem, kDmaDstVa, kDmaSz, translate_va, nullptr, translate_span, true);
                        for (uint32_t idle = 0u; idle < 20u; ++idle) {
                            rec.SetCurrentDirtyTableIndex((1u + idle) & 3u, /*scrub_retired=*/true);
                            run_ssbo_frame(idle & 1u, {}, nullptr);
                        }
                        std::memcpy(fastmem + kDmaSrcVa, &kFreshVal, 4u);
                        cpu::MarkGuestDirtyPages(k_dp[2], kDmaSrcVa, 16u);
                        rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                        gpu::GpuCopyPacket cp_dma{};
                        cp_dma.kind = gpu::GpuCopyKind::DmaBufferCopy;
                        cp_dma.src_va = kDmaSrcVa;
                        cp_dma.dst_va = kDmaDstVa;
                        cp_dma.copy_bytes = kDmaSz;
                        cp_dma.before_pass_index = 0u;
                        cp_dma.before_compute_index = 0u;
                        run_ssbo_frame(0u, {cp_dma}, nullptr);
                        const uint32_t got_src = rec.TestReadSsboPoolU32(src_hva);
                        const uint32_t got_dst = rec.TestReadSsboPoolU32(dst_hva);
                        if (got_src != kFreshVal || got_dst != kFreshVal) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame L2b dormant DmaBufferCopy src=0x%08x dst=0x%08x (want 0x%08x)\n",
                                         got_src, got_dst, kFreshVal);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: Frame L2b dormant GW DmaBufferCopy source PreSync PASS\n");
                        }
                    }

                    // L3: Stale dp_prev_ 16 KiB neighbor dirty bit (!cpu_touched_cur) must NOT revert
                    //     GPU-written words back to pre-GPU guest RAM via kSsboWordGpuWrote ABA.
                    constexpr uint64_t kL3Va = 0x4600000ull;
                    constexpr uint64_t kL3NeighVa = 0x4602000ull; // same 16 KiB dirty page
                    constexpr uint32_t kL3Sz = 4096u;
                    const uint32_t kL3PreGpu = 0x7929A298u;
                    const uint32_t kL3GpuBuilt = 0x96000091u;
                    std::memset(fastmem + kL3Va, 0, 16384u);
                    std::memcpy(fastmem + kL3Va, &kL3PreGpu, 4u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l3_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL3Va, kL3Sz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> l3_bytes(4u);
                    std::memcpy(l3_bytes.data(), &kL3GpuBuilt, 4u);
                    gpu::GpuCopyPacket cp_l3{};
                    cp_l3.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l3.src_va = 0u;
                    cp_l3.dst_va = kL3Va;
                    cp_l3.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_l3}, &l3_bytes);
                    // Neighbor dirties table 1 (post-slot live table) so concurrent drain skips writing
                    // fastmem and leaves shad_w=kL3PreGpu, gpu_w=kL3GpuBuilt, kSsboWordGpuWrote=1.
                    cpu::MarkGuestDirtyPages(k_dp[1], kL3NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    // Now advance to table 2 (table 1 is dp_prev_, table 2 is clean -> cpu_touched=1, cpu_touched_cur=0).
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l3 = rec.TestReadSsboPoolU32(l3_hva);
                    if (got_l3 != kL3GpuBuilt) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L3 stale dp_prev neighbor clobbered GPU word "
                                     "got=0x%08x (want 0x%08x)\n",
                                     got_l3, kL3GpuBuilt);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L3 stale dp_prev kSsboWordGpuWrote guard PASS\n");
                    }

                    // L4: Active-frame (cpu_touched_cur=1) neighbor write on a shared 16 KiB dirty page
                    //     must NOT prevent nz->nz GPU drain OR revert nz->nz / nz->0 GPU-written words
                    //     back to pre-GPU non-zero heap bytes via kSsboWordGpuWrote ABA.
                    constexpr uint64_t kL4Va = 0x4700000ull;
                    constexpr uint64_t kL4NeighVa = 0x4702000ull; // same 16 KiB dirty page
                    constexpr uint32_t kL4Sz = 4096u;
                    const uint32_t kL4PreNz0 = 0x7929A298u;
                    const uint32_t kL4PreNz1 = 0xFE46A491u;
                    const uint32_t kL4GpuNz0 = 0x96000091u;
                    const uint32_t kL4GpuZero1 = 0x00000000u;
                    std::memset(fastmem + kL4Va, 0, 16384u);
                    std::memcpy(fastmem + kL4Va, &kL4PreNz0, 4u);
                    std::memcpy(fastmem + kL4Va + 4u, &kL4PreNz1, 4u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l4_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL4Va, kL4Sz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> l4_bytes(8u);
                    std::memcpy(l4_bytes.data(), &kL4GpuNz0, 4u);
                    std::memcpy(l4_bytes.data() + 4u, &kL4GpuZero1, 4u);
                    gpu::GpuCopyPacket cp_l4{};
                    cp_l4.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l4.src_va = 0u;
                    cp_l4.dst_va = kL4Va;
                    cp_l4.copy_bytes = 8u;
                    submit_ssbo_only(0u, {cp_l4}, &l4_bytes);
                    // Neighbor dirties post-slot table 1 during drain.
                    cpu::MarkGuestDirtyPages(k_dp[1], kL4NeighVa, 4u);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t fm_l4_0 = 0u;
                    std::memcpy(&fm_l4_0, fastmem + kL4Va, 4u);
                    // Now advance to table 2 AND neighbor writes AGAIN in table 2 (cpu_touched_cur=1).
                    rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/true);
                    cpu::MarkGuestDirtyPages(k_dp[2], kL4NeighVa, 4u);
                    run_ssbo_frame(1u, {}, nullptr);
                    const uint32_t got_l4_0 = rec.TestReadSsboPoolU32(l4_hva);
                    const uint32_t got_l4_1 = rec.TestReadSsboPoolU32(l4_hva + 4u);
                    if (fm_l4_0 != kL4GpuNz0 || got_l4_0 != kL4GpuNz0 || got_l4_1 != kL4GpuZero1) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L4 active-frame shared-16KiB-page guard "
                                     "fm0=0x%08x pool0=0x%08x pool1=0x%08x (want 0x%08x / 0x%08x / 0x%08x)\n",
                                     fm_l4_0, got_l4_0, got_l4_1, kL4GpuNz0, kL4GpuNz0, kL4GpuZero1);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L4 shared-16KiB-page nz->nz drain & nz->0 PreSync guard PASS\n");
                    }

                    // L5: Creating a unified >512 KiB GW SSBO spanning unmapped GMMU holes must NOT
                    //     stop copy_guest_pages at the first hole; mapped sub-regions past holes
                    //     (+0x7000, +0xc000, +0x12000) must all populate ssbo_pool_ and init_page_hashes.
                    constexpr uint64_t kL5Va = 0x4800000ull;
                    constexpr uint32_t kL5Sz = 528384u; // 0x81000 (> 512 KiB -> UsesLargeShadow)
                    const uint32_t kL5Hdr = 0x00120003u;
                    std::memset(fastmem + kL5Va, 0, kL5Sz);
                    std::memcpy(fastmem + kL5Va + 0x00000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x07000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x0c000u, &kL5Hdr, 4u);
                    std::memcpy(fastmem + kL5Va + 0x12000u, &kL5Hdr, 4u);
                    auto l5_is_hole = [](uint64_t gva) -> bool {
                        if (gva < kL5Va || gva >= kL5Va + kL5Sz) return false;
                        const uint64_t off = gva - kL5Va;
                        return (off >= 0x03000u && off < 0x07000u) ||
                               (off >= 0x0a000u && off < 0x0c000u) ||
                               (off >= 0x0f000u && off < 0x12000u);
                    };
                    auto l5_translate_va = [](uint64_t gva, void*) -> uint64_t {
                        if (gva >= kL5Va && gva < kL5Va + kL5Sz) {
                            const uint64_t off = gva - kL5Va;
                            if ((off >= 0x03000u && off < 0x07000u) ||
                                (off >= 0x0a000u && off < 0x0c000u) ||
                                (off >= 0x0f000u && off < 0x12000u)) {
                                return 0ull;
                            }
                        }
                        return gva;
                    };
                    auto l5_translate_span = [](uint64_t gva, uint64_t* out_c, void*) -> uint64_t {
                        if (gva >= kL5Va && gva < kL5Va + kL5Sz) {
                            const uint64_t off = gva - kL5Va;
                            if ((off >= 0x03000u && off < 0x07000u) ||
                                (off >= 0x0a000u && off < 0x0c000u) ||
                                (off >= 0x0f000u && off < 0x12000u)) {
                                *out_c = 0ull;
                                return 0ull;
                            }
                            uint64_t next_hole = kL5Sz;
                            if (off < 0x03000u) next_hole = 0x03000u;
                            else if (off < 0x0a000u) next_hole = 0x0a000u;
                            else if (off < 0x0f000u) next_hole = 0x0f000u;
                            *out_c = next_hole - off;
                            return gva;
                        }
                        *out_c = 0x1000000ull;
                        return gva;
                    };
                    (void)l5_is_hole;
                    const uint64_t l5_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL5Va, kL5Sz, l5_translate_va, nullptr, l5_translate_span, true);
                    const uint32_t g5_0 = rec.TestReadSsboPoolU32(l5_hva + 0x00000u);
                    const uint32_t g5_h = rec.TestReadSsboPoolU32(l5_hva + 0x04000u);
                    const uint32_t g5_7 = rec.TestReadSsboPoolU32(l5_hva + 0x07000u);
                    const uint32_t g5_c = rec.TestReadSsboPoolU32(l5_hva + 0x0c000u);
                    const uint32_t g5_12 = rec.TestReadSsboPoolU32(l5_hva + 0x12000u);
                    if (l5_hva == 0ull || g5_0 != kL5Hdr || g5_h != 0u ||
                        g5_7 != kL5Hdr || g5_c != kL5Hdr || g5_12 != kL5Hdr) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L5 GMMU-hole copy_guest_pages "
                                     "0=0x%08x hole=0x%08x 7k=0x%08x ck=0x%08x 12k=0x%08x (want 0x%08x / 0)\n",
                                     g5_0, g5_h, g5_7, g5_c, g5_12, kL5Hdr);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L5 GMMU-hole copy_guest_pages PASS\n");
                    }
                }

                // L6: Warm-cache cross-frame one-shot 0->non-zero CPU-visible readback (e.g. BVH
                // compactedSize) sharing a 16 KiB dirty page with a CPU-mutated neighbor MUST still
                // drain via atomic CAS 0->val even after Frame F+1 rotates cur_dirty_ring_idx_
                // (same_slot_dp == false) before prev_slot drains, without clobbering the neighbor.
                {
                    constexpr uint64_t kL6Va = 0x4501000ull;      // shares 16 KiB page 0x4500000
                    constexpr uint64_t kL6NeighVa = 0x4502000ull; // neighbor in same 16 KiB page
                    constexpr uint32_t kL6Sz = 4096u;
                    constexpr uint32_t kL6Compacted = 0x00005C00u;
                    constexpr uint32_t kL6NeighVal = 0xDEADBEEFu;
                    std::memset(fastmem + 0x4500000ull, 0, 16384u);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    const uint64_t l6_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL6Va, kL6Sz, translate_va, nullptr, translate_span, true);
                    if (l6_hva == 0ull) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L6 alloc failed\n");
                        ++errs;
                    } else {
                        std::vector<uint8_t> l6_bytes(4u);
                        std::memcpy(l6_bytes.data(), &kL6Compacted, 4u);
                        gpu::GpuCopyPacket cp_l6{};
                        cp_l6.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        cp_l6.src_va = 0u;
                        cp_l6.dst_va = kL6Va;
                        cp_l6.copy_bytes = 4u;
                        submit_ssbo_only(0u, {cp_l6}, &l6_bytes);
                        // Frame F+1 rotates dirty ring (cur_didx = 2 != slot_didx = 1 -> same_slot_dp == false)
                        // and Guest CPU writes a neighbor on the same 16 KiB page before slot 0 drains!
                        std::memcpy(fastmem + kL6NeighVa, &kL6NeighVal, 4u);
                        cpu::MarkGuestDirtyPages(k_dp[2], kL6NeighVa, 4u);
                        rec.SetCurrentDirtyTableIndex(2u, /*scrub_retired=*/false);
                        rec.CompleteSlotFence(0u);
                        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                               false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                               /*concurrent_guest=*/true);
                        uint32_t got_l6 = 0u, got_l6_neigh = 0u;
                        std::memcpy(&got_l6, fastmem + kL6Va, 4u);
                        std::memcpy(&got_l6_neigh, fastmem + kL6NeighVa, 4u);
                        if (got_l6 != kL6Compacted || got_l6_neigh != kL6NeighVal) {
                            std::fprintf(stderr,
                                         "vk-self-test FAIL: Frame L6 warm-cache cross-frame 0->nz drain "
                                         "got=0x%08x neigh=0x%08x (want 0x%08x / 0x%08x)\n",
                                         got_l6, got_l6_neigh, kL6Compacted, kL6NeighVal);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: Frame L6 warm-cache cross-frame 0->nz drain PASS\n");
                        }
                    }
                }

                // L7a-L7d: Shared-pool suballocation reuse & exact shader-span readback protection:
                // L7a: Deferred GPU-only SSBO written with 0xFFFFFFFF -> CPU reuses suballocation with
                //      shader-like payload (non-zero words + scattered 0x00000000 words + zero padding) ->
                //      PreSync runs within 16 frames -> later dormant/deferred flush MUST preserve all 0 words.
                // L7b: Dormant (>60 frames) deferred GPU-only SSBO -> CPU reuses Page 0 (non-zero + 0 holes)
                //      and memset(0) Page 1 WITHOUT PreSync and after dirty-ring rotation -> dormant flush
                //      MUST NOT clobber any 0 word on Page 0 or Page 1.
                // L7c: Exact shader code span recorded via RecordShaderCodeStamp MUST NOT be overwritten
                //      by overlapping non-DMA GPU SSBO readback, while a live SSBO 4 KiB away still drains.
                // L7d: Live hybrid deferred SSBO (CPU header [0..3], GPU payload [16..1023]) MUST still
                //      drain all GPU payload words cleanly when flushed (zero false positives).
                {
                    // L7a: Path A (Deferred PreSync + Dormant Flush Reuse)
                    constexpr uint64_t kL7aVa = 0x4D00000ull;
                    constexpr uint32_t kL7aSz = 8192u;
                    std::memset(fastmem + kL7aVa, 0, kL7aSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7a_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7aVa, kL7aSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> ff_8k(kL7aSz, 0xFFu);
                    gpu::GpuCopyPacket cp_l7a{};
                    cp_l7a.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7a.src_va = 0u;
                    cp_l7a.dst_va = kL7aVa;
                    cp_l7a.copy_bytes = kL7aSz;
                    submit_ssbo_only(0u, {cp_l7a}, &ff_8k);
                    rec.CompleteSlotFence(0u);
                    rec.TestSetSsboDeferred(kL7aVa, 1u, /*age_frames=*/4u, /*drop_pending_rb=*/true);

                    // CPU frees & suballocates shader-like payload (non-zero words + scattered 0 words + zero pad).
                    std::vector<uint32_t> expected_l7a(kL7aSz / 4u, 0u);
                    for (uint32_t w = 16u; w < 1900u; ++w) {
                        expected_l7a[w] = ((w % 37u) == 0u) ? 0u : (0x0000791Au ^ (w * 0x10001u));
                    }
                    std::memcpy(fastmem + kL7aVa, expected_l7a.data(), kL7aSz);
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7aVa, kL7aSz);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    run_ssbo_frame(1u, {}, nullptr); // PreSync runs while deferred (age=4 <= 16)
                    rec.TestSetSsboDeferred(kL7aVa, 1u, /*age_frames=*/65u, /*drop_pending_rb=*/true);
                    rec.TestEnqueueDeferredReadbacks(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7a_bad = 0u;
                    for (uint32_t w = 0u; w < kL7aSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7aVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7a[w]) ++l7a_bad;
                    }
                    if (l7a_hva == 0ull || l7a_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7a deferred PreSync reuse bad_words=%u\n", l7a_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7a deferred PreSync suballocation reuse guard PASS\n");
                    }

                    // L7b: Path B (Dormant >60f Flush Reuse Without PreSync, Page 0 shader + Page 1 memset(0))
                    constexpr uint64_t kL7bVa = 0x4D10000ull;
                    constexpr uint32_t kL7bSz = 8192u;
                    std::memset(fastmem + kL7bVa, 0, kL7bSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7b_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7bVa, kL7bSz, translate_va, nullptr, translate_span, true);
                    gpu::GpuCopyPacket cp_l7b{};
                    cp_l7b.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7b.src_va = 0u;
                    cp_l7b.dst_va = kL7bVa;
                    cp_l7b.copy_bytes = kL7bSz;
                    submit_ssbo_only(1u, {cp_l7b}, &ff_8k);
                    rec.CompleteSlotFence(1u);
                    rec.TestSetSsboDeferred(kL7bVa, 1u, /*age_frames=*/65u, /*drop_pending_rb=*/true);

                    std::vector<uint32_t> expected_l7b(kL7bSz / 4u, 0u);
                    for (uint32_t w = 32u; w < 1000u; ++w) {
                        expected_l7b[w] = ((w % 29u) == 0u) ? 0u : (0x000FC800u ^ (w * 0x9E37u));
                    }
                    std::memcpy(fastmem + kL7bVa, expected_l7b.data(), kL7bSz);
                    // Dirty ring stays clean (simulating >4 frames elapsed since CPU reuse before dormant flush).
                    rec.TestEnqueueDeferredReadbacks(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7b_bad = 0u;
                    for (uint32_t w = 0u; w < kL7bSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7bVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7b[w]) ++l7b_bad;
                    }
                    if (l7b_hva == 0ull || l7b_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7b dormant flush reuse bad_words=%u\n", l7b_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7b dormant flush suballocation reuse guard PASS\n");
                    }

                    // L7c: Exact Shader Span Protection (live shader untouched, 4 KiB neighbor still drains)
                    constexpr uint64_t kL7cShaderVa = 0x4D20000ull;
                    constexpr uint64_t kL7cNeighVa = 0x4D21000ull; // 4 KiB away (inside 64 KiB coarse span)
                    constexpr uint32_t kL7cSz = 4096u;
                    std::memset(fastmem + kL7cShaderVa, 0, 8192u);
                    // Minimal SM86-like compute body with zero words + NVN2 footer sentinel at +0x100.
                    uint32_t sh_words[64]{};
                    for (uint32_t i = 0u; i < 60u; ++i) {
                        sh_words[i] = ((i & 3u) == 2u) ? 0u : (0x00007918u + i * 0x100u);
                    }
                    sh_words[60] = 0x12345678u;
                    sh_words[61] = 0x00000100u;
                    std::memcpy(fastmem + kL7cShaderVa, sh_words, sizeof(sh_words));
                    rec.RecordShaderCodeStamp(kL7cShaderVa, kL7cShaderVa, fastmem, translate_va, nullptr, true, false);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7c_sh_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7cShaderVa, kL7cSz, translate_va, nullptr, translate_span, true);
                    const uint64_t l7c_nb_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7cNeighVa, kL7cSz, translate_va, nullptr, translate_span, true);
                    const uint32_t kL7cNeighVal = 0x12345678u;
                    std::vector<uint8_t> l7c_bytes(260u, 0xFFu);
                    std::memcpy(l7c_bytes.data() + 256u, &kL7cNeighVal, 4u);
                    gpu::GpuCopyPacket cp_l7c_sh{}, cp_l7c_nb{};
                    cp_l7c_sh.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7c_sh.src_va = 0u;
                    cp_l7c_sh.dst_va = kL7cShaderVa;
                    cp_l7c_sh.copy_bytes = 256u;
                    cp_l7c_nb.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7c_nb.src_va = 256u;
                    cp_l7c_nb.dst_va = kL7cNeighVa;
                    cp_l7c_nb.copy_bytes = 4u;
                    submit_ssbo_only(0u, {cp_l7c_sh, cp_l7c_nb}, &l7c_bytes);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7c_sh_bad = 0u;
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7cShaderVa + static_cast<size_t>(i) * 4u, 4u);
                        if (got != sh_words[i]) ++l7c_sh_bad;
                    }
                    uint32_t got_l7c_nb = 0u;
                    std::memcpy(&got_l7c_nb, fastmem + kL7cNeighVa, 4u);
                    if (l7c_sh_hva == 0ull || l7c_nb_hva == 0ull || l7c_sh_bad != 0u || got_l7c_nb != kL7cNeighVal) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L7c exact shader span guard sh_bad=%u nb=0x%08x (want 0x%08x)\n",
                                     l7c_sh_bad, got_l7c_nb, kL7cNeighVal);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7c exact shader span & 4KiB neighbor drain PASS\n");
                    }

                    // L7d: Negative test — Live hybrid deferred buffer (CPU header [0..3], GPU payload [16..1023])
                    constexpr uint64_t kL7dVa = 0x4D30000ull;
                    constexpr uint32_t kL7dSz = 4096u;
                    constexpr uint32_t kL7dCpuHdr = 0x11223344u;
                    constexpr uint32_t kL7dGpuPay = 0xAABBCCDDu;
                    std::memset(fastmem + kL7dVa, 0, kL7dSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7d_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7dVa, kL7dSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> pay_bytes((1024u - 16u) * 4u);
                    for (uint32_t w = 0u; w < 1024u - 16u; ++w) {
                        std::memcpy(pay_bytes.data() + static_cast<size_t>(w) * 4u, &kL7dGpuPay, 4u);
                    }
                    gpu::GpuCopyPacket cp_l7d{};
                    cp_l7d.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7d.src_va = 0u;
                    cp_l7d.dst_va = kL7dVa + 64u; // words [16..1023]
                    cp_l7d.copy_bytes = static_cast<uint32_t>(pay_bytes.size());
                    submit_ssbo_only(1u, {cp_l7d}, &pay_bytes);
                    rec.CompleteSlotFence(1u);
                    rec.TestSetSsboDeferred(kL7dVa, 1u, /*age_frames=*/4u, /*drop_pending_rb=*/true);
                    // CPU updates header words [0..3] while deferred -> PreSync -> deferred flush.
                    uint32_t hdr4[4]{kL7dCpuHdr, kL7dCpuHdr, kL7dCpuHdr, kL7dCpuHdr};
                    std::memcpy(fastmem + kL7dVa, hdr4, sizeof(hdr4));
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7dVa, 16u);
                    rec.SetCurrentDirtyTableIndex(1u, /*scrub_retired=*/false);
                    run_ssbo_frame(0u, {}, nullptr);
                    rec.TestEnqueueDeferredReadbacks(1u);
                    rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t got_l7d_hdr = 0u, got_l7d_p0 = 0u, got_l7d_p1 = 0u;
                    std::memcpy(&got_l7d_hdr, fastmem + kL7dVa, 4u);
                    std::memcpy(&got_l7d_p0, fastmem + kL7dVa + 64u, 4u);
                    std::memcpy(&got_l7d_p1, fastmem + kL7dVa + 4092u, 4u);
                    if (l7d_hva == 0ull || got_l7d_hdr != kL7dCpuHdr ||
                        got_l7d_p0 != kL7dGpuPay || got_l7d_p1 != kL7dGpuPay) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame L7d live hybrid deferred buffer "
                                     "hdr=0x%08x p0=0x%08x p1=0x%08x (want 0x%08x / 0x%08x)\n",
                                     got_l7d_hdr, got_l7d_p0, got_l7d_p1, kL7dCpuHdr, kL7dGpuPay);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7d live hybrid deferred buffer preservation PASS\n");
                    }

                    // L7e: Concurrent-guest immediate suballocation reuse on a freshly GPU-written SSBO
                    //      (non-deferred, gw_drain_count==0): CPU overwrites the 4 KiB page with a shader-like
                    //      payload (non-zero words + scattered 0x00000000 holes) in post-slot dirty table
                    //      BEFORE slot drains -> per-4KiB-page collision guard MUST preserve all 0 holes.
                    constexpr uint64_t kL7eVa = 0x4D40000ull;
                    constexpr uint32_t kL7eSz = 4096u;
                    std::memset(fastmem + kL7eVa, 0, kL7eSz);
                    std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                    rec.SetCurrentDirtyTableIndex(0u, /*scrub_retired=*/false);
                    const uint64_t l7e_hva = rec.TestEnsureGwSsbo(
                        fastmem, kL7eVa, kL7eSz, translate_va, nullptr, translate_span, true);
                    std::vector<uint8_t> ff_4k(kL7eSz, 0xFFu);
                    gpu::GpuCopyPacket cp_l7e{};
                    cp_l7e.kind = gpu::GpuCopyKind::InlineBufferWrite;
                    cp_l7e.src_va = 0u;
                    cp_l7e.dst_va = kL7eVa;
                    cp_l7e.copy_bytes = kL7eSz;
                    submit_ssbo_only(0u, {cp_l7e}, &ff_4k);
                    std::vector<uint32_t> expected_l7e(kL7eSz / 4u, 0u);
                    for (uint32_t w = 8u; w < 900u; ++w) {
                        expected_l7e[w] = ((w % 23u) == 0u) ? 0u : (0x0000791Au ^ (w * 0x1337u));
                    }
                    std::memcpy(fastmem + kL7eVa, expected_l7e.data(), kL7eSz);
                    cpu::MarkGuestDirtyPages(k_dp[1], kL7eVa, kL7eSz);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr, translate_span_ts,
                                                           false, 0.0, 0ull, /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true);
                    uint32_t l7e_bad = 0u;
                    for (uint32_t w = 0u; w < kL7eSz / 4u; ++w) {
                        uint32_t got = 0u;
                        std::memcpy(&got, fastmem + kL7eVa + static_cast<size_t>(w) * 4u, 4u);
                        if (got != expected_l7e[w]) ++l7e_bad;
                    }
                    if (l7e_hva == 0ull || l7e_bad != 0u) {
                        std::fprintf(stderr, "vk-self-test FAIL: Frame L7e concurrent-guest reuse bad_words=%u\n", l7e_bad);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame L7e concurrent-guest suballocation reuse guard PASS\n");
                    }

                    // Same count of changed CPU words, three different owners.
                    // Prefix and bookends leave the GPU range intact. Replacement
                    // writes into that range and zeroes all the unused space.
                    uint32_t ownership_runs = 0, ownership_errors = 0;
                    enum class Layout { Prefix, Bookends, Replacement, Remapped };
                    constexpr uint64_t moved_va = 0x4DF0000ull;
                    auto moved = [](uint64_t gva, void* arg) -> uint64_t {
                        const uint64_t old = *static_cast<const uint64_t*>(arg);
                        return gva - old < 4096u ? moved_va + (gva - old) : gva;
                    };
                    for (const uint32_t count : {63u, 64u, 96u}) {
                        for (const bool dormant : {false, true}) {
                            for (const auto layout : {Layout::Prefix, Layout::Bookends, Layout::Replacement, Layout::Remapped}) {
                                rec.SetGpuTlbEpoch(7u + ownership_runs * 2u);
                                uint64_t va = 0x4D50000ull + ownership_runs++ * 0x4000ull;
                                const bool remap = layout == Layout::Remapped;
                                if (remap) std::memset(fastmem + moved_va, 0, 4096u);
                                const bool replace = layout == Layout::Replacement;
                                const bool split = layout == Layout::Bookends;
                                const uint32_t first = replace ? 0u : 128u, end = split ? 896u : 1024u;
                                std::memset(fastmem + va, 0, 4096u);
                                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                                rec.SetCurrentDirtyTableIndex(0u, false);
                                const auto addr = rec.TestEnsureGwSsbo(
                                    fastmem, va, 4096u, translate_va, nullptr, translate_span, true);
                                std::vector<uint8_t> data((end - first) * 4u, 0x5Au);
                                gpu::GpuCopyPacket copy{};
                                copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                                copy.dst_va = va + first * 4u;
                                copy.copy_bytes = static_cast<uint32_t>(data.size());
                                submit_ssbo_only(1u, {copy}, &data);
                                rec.CompleteSlotFence(1u);
                                rec.TestSetSsboDeferred(va, 1u, 4u, true);

                                const uint32_t tail = split ? count / 2u : 0u;
                                std::memset(fastmem + va, 0xB6, (count - tail) * 4u);
                                if (tail) std::memset(fastmem + va + 4096u - tail * 4u, 0xB6, tail * 4u);
                                cpu::MarkGuestDirtyPages(k_dp[1], va, 4096u);
                                rec.SetCurrentDirtyTableIndex(1u, false);
                                run_ssbo_frame(0u, {}, nullptr);
                                if (dormant) rec.TestSetSsboDeferred(va, 1u, 65u, true);
                                rec.TestEnqueueDeferredReadbacks(1u);
                                // An unrelated generation bump is not a replacement. A moved
                                // mapping must leave both the old and new backing untouched.
                                if (remap || layout == Layout::Bookends)
                                    rec.SetGpuTlbEpoch(6u + ownership_runs * 2u);
                                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, remap ? +moved : +translate_va,
                                                                       &va, remap ? nullptr : +translate_span_ts,
                                                                       false, 0.0, 0ull, true, true);
                                uint32_t bad = 0u;
                                for (uint32_t w = 0u; w < 1024u; ++w) {
                                    uint32_t got = 0u;
                                    std::memcpy(&got, fastmem + va + w * 4u, sizeof(got));
                                    const uint32_t expected = w < count - tail || w >= 1024u - tail ? 0xB6B6B6B6u :
                                        (!remap && !replace && w >= first && w < end ? 0x5A5A5A5Au : 0u);
                                    if (got != expected) ++bad;
                                    if (remap) {
                                        std::memcpy(&got, fastmem + moved_va + w * 4u, sizeof(got));
                                        if (got != 0u) ++bad;
                                    }
                                }
                                if (!addr || bad) {
                                    std::fprintf(stderr, "vk-self-test FAIL: deferred ownership words=%u dormant=%d "
                                                 "layout=%u bad=%u\n", count, dormant, static_cast<unsigned>(layout), bad);
                                    ++ownership_errors;
                                }
                            }
                        }
                    }
                    // A change elsewhere in the address space must leave a split writer drainable.
                    // Replacing just its middle page must never copy old results into the new page.
                    unsigned middle_run = 0;
                    for (const bool worker : {false, true}) {
                        for (const bool split : {false, true}) {
                            for (const bool change : {false, true}) {
                                // Reach two 32 KiB chunks on the threaded drain.
                                const uint32_t bytes = worker ? 9u * 4096u : 3u * 4096u;
                                const uint64_t base = 0x4C40000ull + 65536u * middle_run++;
                                const uint64_t mid = base + (bytes / 8192u) * 4096u;
                                MiddlePage map{mid, split ? 0x4DE0000ull : mid};
                                const uint64_t original = map.cpu;
                                rec.SetGpuTlbEpoch(64u + 2u * middle_run);
                                std::memset(fastmem + base, 0, bytes);
                                std::memset(fastmem + original, 0, 4096u);
                                std::memset(fastmem + moved_va, 0, 4096u);
                                std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                                rec.SetCurrentDirtyTableIndex(0u, false);
                                const auto addr = rec.TestEnsureGwSsbo(fastmem, base, bytes,
                                    MiddlePage::Translate, &map, MiddlePage::Span, true);
                                gpu::GpuCopyPacket copy{};
                                copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                                copy.dst_va = map.guest;
                                copy.copy_bytes = 4096u;
                                std::vector<uint8_t> data(4096u, 0x5Au);
                                submit_ssbo_only(1u, {copy}, &data, &map);
                                rec.CompleteSlotFence(1u);
                                rec.TestSetSsboDeferred(base, 1u, 4u, true);
                                rec.TestEnqueueDeferredReadbacks(1u);
                                if (change) map.cpu = moved_va;
                                rec.SetGpuTlbEpoch(65u + 2u * middle_run);
                                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, MiddlePage::Translate, &map,
                                    worker ? MiddlePage::Worker : nullptr, false, 0.0, 0ull, true, true);
                                uint32_t bad = 0u;
                                for (uint32_t b = 0; b < 4096u; ++b) {
                                    if (fastmem[original + b] != (change ? 0u : 0x5Au) ||
                                        fastmem[moved_va + b] != 0u) ++bad;
                                }
                                if (!addr || bad) {
                                    std::fprintf(stderr, "vk-self-test FAIL: middle page worker=%d split=%d "
                                                 "change=%d bad=%u\n", worker, split, change, bad);
                                    ++ownership_errors;
                                }
                            }
                        }
                    }
                    ownership_runs += middle_run;
                    // A 4 KiB shadow block can straddle two physical dirty pages, and
                    // two blocks can share a single one. Never infer one from the other.
                    auto check_dirty_pages = [&](uint64_t base, uint32_t half_bytes,
                                                 bool straddle, bool suffix, bool concurrent,
                                                 MiddlePage* split = nullptr) {
                        const uint32_t bytes = 2u * half_bytes + (split ? 4096u : 0u);
                        const uint64_t header = base + (suffix ? half_bytes : 0u);
                        const uint64_t payload = base + (suffix ? 0u : half_bytes);
                        rec.SetGpuTlbEpoch(96u + ownership_runs++);
                        std::memset(fastmem + base, 0, bytes);
                        if (split) std::memset(fastmem + split->cpu, 0, 4096u);
                        std::memset(k_dp_storage.data(), 0, k_dp_storage.size());
                        rec.SetCurrentDirtyTableIndex(0u, false);
                        const auto addr = rec.TestEnsureGwSsbo(
                            fastmem, base, bytes, split ? MiddlePage::Translate : +translate_va, split,
                            split ? MiddlePage::Span : +translate_span, true);
                        std::vector<uint8_t> data(half_bytes, 0x5Au);
                        gpu::GpuCopyPacket copy{};
                        copy.kind = gpu::GpuCopyKind::InlineBufferWrite;
                        copy.dst_va = payload;
                        copy.copy_bytes = half_bytes;
                        submit_ssbo_only(1u, {copy}, &data, split);
                        rec.CompleteSlotFence(1u);
                        rec.TestSetSsboDeferred(base, 1u, 4u, true);
                        std::memset(fastmem + header, 0xB6, 256u);
                        cpu::MarkGuestDirtyPages(k_dp[1], header, 256u);
                        if (straddle) {
                            std::memset(fastmem + payload, 0, half_bytes);
                            cpu::MarkGuestDirtyPages(k_dp[1], payload, half_bytes);
                        }
                        rec.SetCurrentDirtyTableIndex(1u, false);
                        if (split) {
                            submit_ssbo_only(0u, {}, nullptr, split);
                            rec.CompleteSlotFence(0u);
                        } else {
                            run_ssbo_frame(0u, {}, nullptr);
                        }
                        rec.TestSetSsboDeferred(base, 1u, 65u, true);
                        rec.TestEnqueueDeferredReadbacks(1u);
                        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, split ? MiddlePage::Translate : +translate_va,
                                                               split, split ? MiddlePage::Worker : +translate_span_ts,
                                                               false, 0.0, 0ull, true, concurrent);
                        uint32_t bad = 0u;
                        for (uint32_t i = 0; i < half_bytes; ++i) {
                            if (fastmem[header + i] != (i < 256u ? 0xB6u : 0u) ||
                                fastmem[payload + i] != (straddle ? 0u : 0x5Au)) ++bad;
                        }
                        if (!addr || bad) {
                            std::fprintf(stderr, "vk-self-test FAIL: dirty page half=%u concurrent=%d split=%d "
                                             "straddle=%d suffix=%d bad=%u\n",
                                         half_bytes, concurrent, split != nullptr, straddle, suffix, bad);
                            ++ownership_errors;
                        }
                    };
                    for (const bool straddle : {false, true}) {
                        for (const bool suffix : {false, true}) {
                            const uint64_t off = 0x10000u * straddle + 0x8000u * suffix;
                            check_dirty_pages(0x4DB0000ull + off + (straddle ? 12288u : 0u),
                                              4096u, straddle, suffix, true);
                            // Moving only the trailing page must not change ownership
                            // of the first two pages or merge distinct dirty pages.
                            const uint64_t base = 0x4C10000ull + off + (straddle ? 12288u : 0u);
                            MiddlePage split{base + 8192u, 0x4C30000ull + off / 8u};
                            check_dirty_pages(base, 4096u, straddle, suffix, true, &split);
                            for (const bool concurrent : {false, true}) {
                                const uint64_t region = concurrent ? 0x4CE0000ull : 0x4CC0000ull;
                                check_dirty_pages(region + off + (straddle ? 14336u : 12288u),
                                                  2048u, straddle, suffix, concurrent);
                            }
                        }
                    }
                    rec.SetGpuTlbEpoch(0u);
                    if (ownership_errors) ++errs;
                    else std::printf("vk-self-test: deferred ownership (%u cases) PASS\n", ownership_runs);
                }

                uint8_t* null_dp[4]{nullptr, nullptr, nullptr, nullptr};
                rec.SetDirtyPageRing(null_dp);
            }
        }
        rec.SetForceSsboBlockHash(false);
    }

    // ---- Pitch-Linear GPU->CPU Readback Self-Test (Linear RT + Fermi2D non-RT + DMA I2B + 2D-Array slices) ----
    {
        constexpr uint64_t kLinRtVa = 0x3100000ull;       // 16x4 RGBA16F pitch-linear RT (pitch=128)
        constexpr uint64_t kBlRtVa = 0x3110000ull;        // 10x4 RGBA16F block-linear RT
        constexpr uint64_t kFermiDstVa = 0x3120000ull;    // non-RT linear dst for Fermi2DBlit (pitch=128)
        constexpr uint64_t kDmaDstVa = 0x3130000ull;      // non-RT linear dst for DmaImageToBuffer (pitch=128)
        constexpr uint64_t kArrVa = 0x3140000ull;         // 10x4x3 RGBA16F 2D-array (layer_stride=0x2000)
        constexpr uint64_t kArrFermiDstVa = 0x3150000ull; // slice 1 via Fermi2DBlit(src_layer=1)
        constexpr uint64_t kArrDmaDstVa = 0x3160000ull;   // slice 2 via DmaImageToBuffer(src_layer=2)
        constexpr uint64_t kArrOffDstVa = 0x3170000ull;   // slice 2 via DmaImageToBuffer(src_va + 2*stride)
        constexpr uint32_t kArrStride = 0x2000u;
        constexpr uint32_t kPitch = 128u;
        constexpr uint32_t kH = 4u;

        std::memset(fastmem + kLinRtVa, 0x33, kPitch * kH);
        std::memset(fastmem + kFermiDstVa, 0x5A, kPitch * kH);
        std::memset(fastmem + kDmaDstVa, 0xA5, kPitch * kH);
        std::memset(fastmem + kArrFermiDstVa, 0x6B, kPitch * kH);
        std::memset(fastmem + kArrDmaDstVa, 0xB6, kPitch * kH);
        std::memset(fastmem + kArrOffDstVa, 0xC9, kPitch * kH);

        rec.BeginFrameSlot(1u);
        fe.BeginFrame(1u);
        const uint32_t pb_rb[] = {
            hdr(0x0000u, 1u, 0u), 0xC797u,
            hdr(0x0000u, 1u, 3u), 0x902Du,
            hdr(0x0000u, 1u, 4u), 0xC7B5u,
            hdr(0x043Eu, 1u, 0u), 0u, // clear_control = full clear
            hdr(0x0487u, 1u, 0u), 1u, // 1 color RT

            // Pass A: Pitch-linear Maxwell3D RGBA16F RT (pitch=128 -> 16x4), clear=(0.5, 1.0, -2.0, 0.25)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kLinRtVa), kPitch, kH, 0xCAu, (1u << 12), 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.5f), f32u(1.0f), f32u(-2.0f), f32u(0.25f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,

            // Pass B: Block-linear RGBA16F RT (10x4), clear=(2.0, -0.5, 0.125, 4.0)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kBlRtVa), 10u, kH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(2.0f), f32u(-0.5f), f32u(0.125f), f32u(4.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,

            // Fermi2DBlit: block-linear kBlRtVa -> non-RT linear kFermiDstVa (pitch=128)
            hdr(0x0080u, 10u, 3u), 0xCAu, 1u, 0u, 1u, 0u, kPitch, 10u, kH, 0u, static_cast<uint32_t>(kFermiDstVa),
            hdr(0x008Cu, 10u, 3u), 0xCAu, 0u, 0u, 1u, 0u, 0u, 10u, kH, 0u, static_cast<uint32_t>(kBlRtVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, 10u, kH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,

            // MaxwellDMA CopyBlockLinearToPitch: kBlRtVa (byte-addressed sw=80, bpp=1) -> kDmaDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kBlRtVa), 0u, static_cast<uint32_t>(kDmaDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // Pass C/D/E: Block-linear 10x4x3 RGBA16F 2D-array (vol_pool_), distinct color per slice!
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kArrVa), 10u, kH, 0xCAu, 0u, 3u, kArrStride / 4u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 0 (and initial all-slice clear)
            hdr(0x0208u, 1u, 0u), 1u,    // rt_base_layer = 1
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(2.0f), f32u(0.0f), f32u(0.5f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 1
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kArrVa + 2u * kArrStride), 10u, kH, 0xCAu, 0u, 1u, kArrStride / 4u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(-4.0f), f32u(0.25f),
            hdr(0x0674u, 1u, 0u), 0x3Cu, // slice 2 via slice-offset VA

            // Fermi2DBlit slice 1 of 2D-array -> kArrFermiDstVa (pitch=128)
            hdr(0x0080u, 10u, 3u), 0xCAu, 1u, 0u, 1u, 0u, kPitch, 10u, kH, 0u, static_cast<uint32_t>(kArrFermiDstVa),
            hdr(0x008Cu, 10u, 3u), 0xCAu, 0u, 0u, 3u, 1u, 0u, 10u, kH, 0u, static_cast<uint32_t>(kArrVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, 10u, kH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,

            // MaxwellDMA CopyBlockLinearToPitch slice 2 by src_layer=2 -> kArrDmaDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kArrVa), 0u, static_cast<uint32_t>(kArrDmaDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 3u, 2u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // MaxwellDMA CopyBlockLinearToPitch slice 2 by slice-offset VA -> kArrOffDstVa (pitch=128)
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kArrVa + 2u * kArrStride), 0u, static_cast<uint32_t>(kArrOffDstVa), 0u, kPitch, 80u, kH,
            hdr(0x01CAu, 6u, 4u), 0u, 80u, kH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,
        };
        fe.ProcessPushbuffer(pb_rb, sizeof(pb_rb) / sizeof(pb_rb[0]), 0x1050000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft_rb = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                               translate_span_ts, false, 0.0, 0ull, false);
        auto check_fp16_rect = [&](const char* label, uint64_t dst_va, uint32_t w_px,
                                   uint16_t e0, uint16_t e1, uint16_t e2, uint16_t e3, uint8_t pad_sentinel) {
            bool ok = ft_rb.ok;
            uint16_t bad[4]{};
            uint32_t bad_x = 0, bad_y = 0;
            uint8_t bad_pad = pad_sentinel;
            for (uint32_t y = 0; y < kH && ok; ++y) {
                const uint8_t* row = fastmem + dst_va + static_cast<size_t>(y) * kPitch;
                for (uint32_t x = 0; x < w_px; ++x) {
                    uint16_t got[4]{};
                    std::memcpy(got, row + x * 8u, 8u);
                    if (got[0] != e0 || got[1] != e1 || got[2] != e2 || got[3] != e3) {
                        std::memcpy(bad, got, 8u);
                        bad_x = x; bad_y = y;
                        ok = false;
                        break;
                    }
                }
                for (uint32_t b = w_px * 8u; b < kPitch && ok; ++b) {
                    if (row[b] != pad_sentinel) {
                        bad_pad = row[b];
                        bad_x = b; bad_y = y;
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: linear readback %s mismatch at (%u,%u) got=[%04x,%04x,%04x,%04x] pad=0x%02x "
                             "(want=[%04x,%04x,%04x,%04x] pad=0x%02x)\n",
                             label, bad_x, bad_y, bad[0], bad[1], bad[2], bad[3], bad_pad, e0, e1, e2, e3, pad_sentinel);
                ++errs;
            }
        };
        // IEEE FP16 bit patterns: 0.5=0x3800, 1.0=0x3C00, -2.0=0xC000, 0.25=0x3400
        check_fp16_rect("LinearM3dRT", kLinRtVa, 16u, 0x3800u, 0x3C00u, 0xC000u, 0x3400u, 0x33u);
        // 2.0=0x4000, -0.5=0xB800, 0.125=0x3000, 4.0=0x4400
        check_fp16_rect("Fermi2D_NonRtDst", kFermiDstVa, 10u, 0x4000u, 0xB800u, 0x3000u, 0x4400u, 0x5Au);
        check_fp16_rect("DmaImageToBuffer_RT", kDmaDstVa, 10u, 0x4000u, 0xB800u, 0x3000u, 0x4400u, 0xA5u);
        // Slice 1: (0.0, 2.0, 0.0, 0.5) -> [0x0000, 0x4000, 0x0000, 0x3800]
        check_fp16_rect("Fermi2D_2DArray_Slice1", kArrFermiDstVa, 10u, 0x0000u, 0x4000u, 0x0000u, 0x3800u, 0x6Bu);
        // Slice 2: (0.0, 0.0, -4.0, 0.25) -> [0x0000, 0x0000, 0xC400, 0x3400]
        check_fp16_rect("DmaI2B_2DArray_Slice2_Layer", kArrDmaDstVa, 10u, 0x0000u, 0x0000u, 0xC400u, 0x3400u, 0xB6u);
        check_fp16_rect("DmaI2B_2DArray_Slice2_OffsetVA", kArrOffDstVa, 10u, 0x0000u, 0x0000u, 0xC400u, 0x3400u, 0xC9u);
        if (errs == 0) {
            std::printf("vk-self-test: LinearM3dRT + Fermi2D(non-RT & 2D-array) + DmaImageToBuffer(RT & 2D-array) readback PASS\n");
        }
    }

    // Sub-test: Partial-scissor clear followed by full-screen clear on same RT (draw_count == 0)
    // followed by a standalone partial-scissor clear on another RT. Verifies strict chronological
    // clear execution on Vulkan (full LOAD_OP_CLEAR must NOT execute before an earlier ClearRectOp).
    {
        constexpr uint64_t kPrtRtVa = 0x3500000ull;   // 64x32 RGBA16F: partial (0,0,0,0) -> full (0,0,0,1)
        constexpr uint64_t kPrtOutVa = 0x3540000ull;  // 64x32 linear readback (pitch = 512)
        constexpr uint64_t kSoloRtVa = 0x3580000ull;  // 64x32 RGBA16F: full (0,0,0,1) -> standalone partial (1,0,0,0)
        constexpr uint64_t kSoloOutVa = 0x35C0000ull; // 64x32 linear readback (pitch = 512)
        constexpr uint32_t kPW = 64u, kPH = 32u, kPPitch = 512u;
        std::memset(fastmem + kPrtOutVa, 0x55, kPPitch * kPH);
        std::memset(fastmem + kSoloOutVa, 0x66, kPPitch * kPH);

        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const uint32_t pb_clr_order[] = {
            // Bind kPrtRtVa (64x32 RGBA16F = 0xCA)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kPrtRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0487u, 1u, 0u), 1u,
            // 1) Partial scissor (0,0)-(32,16) clear to (0,0,0,0)
            hdr(0x0380u, 3u, 0u), 1u, (32u << 16) | 0u, (16u << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(0.0f),
            hdr(0x043Eu, 1u, 0u), 0x101u, // ClearControl: respect_stencil_mask | use_scissor
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // 2) Full scissor (0,0)-(64,32) clear to (0,0,0,1) -> MUST overwrite entire 64x32 including TL (0,0)-(32,16)!
            hdr(0x0380u, 3u, 0u), 1u, (kPW << 16) | 0u, (kPH << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // Read back kPrtRtVa -> kPrtOutVa via MaxwellDMA CopyBlockLinearToPitch
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kPrtRtVa), 0u, static_cast<uint32_t>(kPrtOutVa), 0u, kPPitch, kPW * 8u, kPH,
            hdr(0x01CAu, 6u, 4u), 0u, kPW * 8u, kPH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,

            // Bind kSoloRtVa (64x32 RGBA16F): full clear (0,0,0,1) -> switch away & back -> standalone partial clear (1,0,0,0)
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kSoloRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0380u, 3u, 0u), 1u, (kPW << 16) | 0u, (kPH << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kPrtRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0200u, 9u, 0u), 0u, static_cast<uint32_t>(kSoloRtVa), kPW, kPH, 0xCAu, 0u, 1u, 0u, 0u,
            hdr(0x0380u, 3u, 0u), 1u, (32u << 16) | 0u, (16u << 16) | 0u,
            hdr(0x0360u, 4u, 0u), f32u(1.0f), f32u(0.0f), f32u(0.0f), f32u(0.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            // Read back kSoloRtVa -> kSoloOutVa
            hdr(0x0100u, 8u, 4u), 0u, static_cast<uint32_t>(kSoloRtVa), 0u, static_cast<uint32_t>(kSoloOutVa), 0u, kPPitch, kPW * 8u, kPH,
            hdr(0x01CAu, 6u, 4u), 0u, kPW * 8u, kPH, 1u, 0u, 0u,
            hdr(0x00C0u, 1u, 4u), 0x302u,
        };
        fe.ProcessPushbuffer(pb_clr_order, sizeof(pb_clr_order) / sizeof(pb_clr_order[0]), 0x1060000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
        const auto ft_co = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                               translate_span_ts, false, 0.0, 0ull, false);
        auto chk_px = [&](const char* name, uint64_t va, uint32_t x, uint32_t y,
                          uint16_t e0, uint16_t e1, uint16_t e2, uint16_t e3) {
            uint16_t got[4]{};
            std::memcpy(got, fastmem + va + static_cast<size_t>(y) * kPPitch + x * 8u, 8u);
            if (!ft_co.ok || got[0] != e0 || got[1] != e1 || got[2] != e2 || got[3] != e3) {
                std::fprintf(stderr, "vk-self-test FAIL: %s (%u,%u) got=[%04x,%04x,%04x,%04x] want=[%04x,%04x,%04x,%04x]\n",
                             name, x, y, got[0], got[1], got[2], got[3], e0, e1, e2, e3);
                ++errs;
            }
        };
        // kPrtRtVa: BOTH top-left (inside earlier partial scissor) AND top-right must be (0,0,0,1)
        chk_px("PartialThenFull_TL", kPrtOutVa, 8u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("PartialThenFull_TR", kPrtOutVa, 48u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("PartialThenFull_BR", kPrtOutVa, 48u, 24u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        // kSoloRtVa: top-left must be (1,0,0,0), outside must remain (0,0,0,1)
        chk_px("StandalonePartial_TL", kSoloOutVa, 8u, 4u, 0x3C00u, 0x0000u, 0x0000u, 0x0000u);
        chk_px("StandalonePartial_TR", kSoloOutVa, 48u, 4u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        chk_px("StandalonePartial_BR", kSoloOutVa, 48u, 24u, 0x0000u, 0x0000u, 0x0000u, 0x3C00u);
        if (errs == 0) {
            std::printf("vk-self-test: partial->full & standalone partial-scissor clear ordering PASS\n");
        }
    }

    // Sub-test: #3360 sub-page NativeOrderRanges mark/merge/split/clear + #3272b whole-surface
    // zero RT clear SSBO mirror (exact block-aligned unconditional zero clear zeroes overlapping
    // GPU-written SSBO; padded height or conditional render_enable leaves overlapping SSBO intact).
    {
        // 1) Sub-page NativeOrderRanges invariant check (#3360)
        const std::pair<uint64_t, uint64_t> m0[1] = {{0x4100000ull, 0x400ull}};
        const std::pair<uint64_t, uint64_t> m1[1] = {{0x4100400ull, 0x400ull}};
        const std::pair<uint64_t, uint64_t> hole[1] = {{0x4100200ull, 0x200ull}};
        const std::pair<uint64_t, uint64_t> all[1] = {{0x4100000ull, 0x800ull}};
        rec.MarkNativeOrderRanges(m0, 1u);
        if (!rec.IsNativeOrderRange(0x4100000ull, 0x400ull) || rec.IsNativeOrderRange(0x4100400ull, 0x400ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges sub-page isolation failed\n");
            ++errs;
        }
        rec.MarkNativeOrderRanges(m1, 1u);
        rec.ClearNativeOrderRanges(hole, 1u);
        if (!rec.IsNativeOrderRange(0x4100000ull, 0x200ull) || rec.IsNativeOrderRange(0x4100200ull, 0x200ull) ||
            !rec.IsNativeOrderRange(0x4100400ull, 0x400ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges merge/split failed\n");
            ++errs;
        }
        rec.ClearNativeOrderRanges(all, 1u);
        if (rec.IsNativeOrderRange(0x4100000ull, 0x800ull)) {
            std::fprintf(stderr, "vk-self-test FAIL: NativeOrderRanges full clear failed\n");
            ++errs;
        }

        // 2) Whole-surface zero RT clear -> overlapping GPU SSBO mirror (#3272b)
        constexpr uint64_t kZeroRtVa = 0x3600000ull; // 64x32 RGBA16F bh=4 (16384 B exact, unconditional)
        constexpr uint64_t kPadRtVa  = 0x3620000ull; // 64x24 RGBA16F bh=4 (16384 B tiled != 12288 B px)
        constexpr uint64_t kCondRtVa = 0x3640000ull; // 64x32 RGBA16F bh=4 (conditional re_mode=2)
        constexpr uint32_t kSz = 16384u;
        for (uint32_t w = 0u; w < kSz / 4u; ++w) {
            const uint32_t v0 = 0xDEADBEEFu, v1 = 0xCAFEBABEu, v2 = 0x11223344u;
            std::memcpy(fastmem + kZeroRtVa + w * 4u, &v0, 4u);
            std::memcpy(fastmem + kPadRtVa  + w * 4u, &v1, 4u);
            std::memcpy(fastmem + kCondRtVa + w * 4u, &v2, 4u);
        }
        const uint64_t h0 = rec.TestEnsureGwSsbo(fastmem, kZeroRtVa, kSz, translate_va, nullptr, translate_span);
        const uint64_t h1 = rec.TestEnsureGwSsbo(fastmem, kPadRtVa,  kSz, translate_va, nullptr, translate_span);
        const uint64_t h2 = rec.TestEnsureGwSsbo(fastmem, kCondRtVa, kSz, translate_va, nullptr, translate_span);
        if (h0 == 0ull || h1 == 0ull || h2 == 0ull) {
            std::fprintf(stderr, "vk-self-test FAIL: #3272b TestEnsureGwSsbo failed\n");
            ++errs;
        } else {
            uint64_t bloom[512]{};
            const std::pair<uint64_t, uint64_t> gw_ranges[3] = {
                {kZeroRtVa, kZeroRtVa + kSz},
                {kPadRtVa,  kPadRtVa  + kSz},
                {kCondRtVa, kCondRtVa + kSz},
            };
            fe.SetGpuWrittenFilter(bloom, true, kZeroRtVa, kCondRtVa + kSz, gw_ranges, 3u);

            rec.BeginFrameSlot(1u);
            fe.BeginFrame(1u);
            const uint32_t pb_zc[] = {
                hdr(0x0487u, 1u), 1u,
                hdr(0x043Eu, 1u), 0u, // ClearControl: full clear
                hdr(0x0360u, 4u), 0u, 0u, 0u, 0u, // RGBA = (0,0,0,0)
                // RT0 = kZeroRtVa (64x32 RGBA16F=0xCA, rmem=0x20 -> bh_gobs=4 -> 32 rows exact)
                hdr(0x0556u, 1u), 1u, hdr(0x0651u, 1u), 0u, // render_enable=True, override=None
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kZeroRtVa), 64u, 32u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                // RT0 = kPadRtVa (64x24 RGBA16F, bh_gobs=4 -> has 8 rows of tiling padding -> MUST NOT mirror!)
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kPadRtVa), 64u, 24u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                // RT0 = kCondRtVa (64x32 RGBA16F, bh_gobs=4, render_enable=Conditional -> MUST NOT mirror!)
                hdr(0x0556u, 1u), 2u, hdr(0x0651u, 1u), 0u,
                hdr(0x0200u, 9u), 0u, static_cast<uint32_t>(kCondRtVa), 64u, 32u, 0xCAu, 0x20u, 1u, 0u, 0u,
                hdr(0x0674u, 1u), 0x3Cu,
                hdr(0x0556u, 1u), 1u,
            };
            fe.ProcessPushbuffer(pb_zc, sizeof(pb_zc) / sizeof(pb_zc[0]), 0x1070000ull);
            fe.EndFrame();
            rec.UboRing().FlushWritten();
            rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                    translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts,
                                    nullptr, &fe.GpuCopies());
            const auto ft_zc = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                       &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
            rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, true);
            uint32_t z0 = 1u, z_last = 1u, p0 = 0u, c0 = 0u;
            std::memcpy(&z0,     fastmem + kZeroRtVa, 4u);
            std::memcpy(&z_last, fastmem + kZeroRtVa + kSz - 4u, 4u);
            std::memcpy(&p0,     fastmem + kPadRtVa, 4u);
            std::memcpy(&c0,     fastmem + kCondRtVa, 4u);
            if (!ft_zc.ok || z0 != 0u || z_last != 0u || p0 != 0xCAFEBABEu || c0 != 0x11223344u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: #3272b zero-clear mirror z0=0x%08x z_last=0x%08x p0=0x%08x c0=0x%08x\n",
                             z0, z_last, p0, c0);
                ++errs;
            } else {
                std::printf("vk-self-test: #3360 NativeOrderRanges + #3272b zero-clear SSBO mirror PASS\n");
            }
        }
    }

    // ---- Sub-test: Dual-mapped 256x3 RGBA32F Block-Linear Offscreen RT Direct CPU Readback & Same-CPU-VA Alias Copy ----
    // Verifies that compact GPU-rendered block-linear color RTs (e.g. 256x3 RGBA32F LUTs rendered on an offscreen sync flush)
    // swizzle bit-accurately back to guest RAM in Switch 2 native GOB order without clobbering unused GOB rows, AND that
    // same-cpu_va alias Fermi2DBlit(dst_linear=1) copies (0x81... -> 1:1 CPU alias) land linear pixels instead of dropping.
    {
        constexpr uint64_t kLutPoolGpu = 0x812ec80000ull;
        constexpr uint64_t kLutPoolCpu = 0x3700000ull;
        constexpr uint64_t kLut1GpuVa  = kLutPoolGpu + 0x0000ull; // 256x3 RGBA32F bh=1 (0x8000 B)
        constexpr uint64_t kLut1CpuVa  = kLutPoolCpu + 0x0000ull;
        constexpr uint64_t kLut2GpuVa  = kLutPoolGpu + 0x8000ull; // 256x3 RGBA32F bh=1 (0x8000 B)
        constexpr uint64_t kLut2CpuVa  = kLutPoolCpu + 0x8000ull;
        constexpr uint64_t kAliasGpuVa = kLutPoolGpu + 0x10000ull; // 16x4 RGBA32F same-cpu_va Fermi2DBlit(dst_linear=1)
        constexpr uint64_t kAliasCpuVa = kLutPoolCpu + 0x10000ull;
        constexpr uint32_t kLutW = 256u, kLutH = 3u, kLutBpp = 16u;
        constexpr uint32_t kAliasW = 16u, kAliasH = 4u, kAliasPitch = kAliasW * kLutBpp;

        auto fill_u32 = [&](uint64_t cpu_va, size_t bytes, uint32_t v) {
            for (size_t off = 0u; off < bytes; off += 4u) {
                std::memcpy(fastmem + cpu_va + off, &v, 4u);
            }
        };
        fill_u32(kLut1CpuVa, 0x8000u, 0xDEADBEEFu);
        fill_u32(kLut2CpuVa, 0x8000u, 0xBEEFCAFEu);
        fill_u32(kAliasCpuVa, 0x4000u, 0x55AA55AAu);

        auto dual_va = [](uint64_t gva, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                return kLutPoolCpu + (gva - kLutPoolGpu);
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return gva;
            return 0ull;
        };
        auto dual_span = [](uint64_t gva, uint64_t* out_contig, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                const uint64_t off = gva - kLutPoolGpu;
                if (out_contig) *out_contig = 0x20000ull - off;
                return kLutPoolCpu + off;
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
                if (out_contig) *out_contig = (kGuestLo + kGuestSize) - gva;
                return gva;
            }
            if (out_contig) *out_contig = 0ull;
            return 0ull;
        };
        auto dual_span_ts = [](uint64_t gva, uint64_t* out_contig, uint32_t, void*) -> uint64_t {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                const uint64_t off = gva - kLutPoolGpu;
                if (out_contig) *out_contig = 0x20000ull - off;
                return kLutPoolCpu + off;
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) {
                if (out_contig) *out_contig = (kGuestLo + kGuestSize) - gva;
                return gva;
            }
            if (out_contig) *out_contig = 0ull;
            return 0ull;
        };
        fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
            if (gva >= kLutPoolGpu && gva < kLutPoolGpu + 0x20000ull) {
                return static_cast<uint8_t*>(u) + kLutPoolCpu + (gva - kLutPoolGpu);
            }
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
            return nullptr;
        }, fastmem);
        fe.SetGpuWrittenFilter(nullptr, false, 0ull, 0ull, nullptr, 0u);

        rec.BeginFrameSlot(0u);
        fe.BeginFrame(0u);
        const float sky1[4] = {0.258824f, 0.980392f, 1.647059f, 0.505882f};
        const float sky2[4] = {0.130934f, 0.495963f, 0.833218f, 0.505882f};
        const float alias_c[4] = {0.404700f, 0.575300f, 0.920500f, 1.000000f};
        const uint32_t pb_bl[] = {
            hdr(0x0000u, 1u, 0u), 0xC797u, // Ampere3D (Switch 2 native GOB)
            hdr(0x0000u, 1u, 3u), 0x902Du, // Fermi2D
            hdr(0x0380u, 3u, 0u), 0u, (kLutW << 16) | 0u, (kLutH << 16) | 0u, // disable stale scissor
            hdr(0x043Eu, 1u, 0u), 0u,      // ClearControl full
            hdr(0x0487u, 1u, 0u), 1u,      // 1 color RT

            // Pass 0: Render 256x3 RGBA32F (0xC0) block-linear LUT #1 at kLut1GpuVa (full draw, zero DMA copy!)
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kLut1GpuVa >> 32), static_cast<uint32_t>(kLut1GpuVa),
            kLutW, kLutH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(-1.0f), f32u(16.0f), f32u(16.0f),
                                 f32u(sky1[0]), f32u(sky1[1]), f32u(sky1[2]), f32u(sky1[3]),
            hdr(0x035Eu, 1u, 0u), 3u, hdr(0x0586u, 1u, 0u), 4u, hdr(0x0585u, 1u, 0u), 0u,

            // Pass 1: Render 256x3 RGBA32F (0xC0) block-linear LUT #2 at kLut2GpuVa (full draw, zero DMA copy!)
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kLut2GpuVa >> 32), static_cast<uint32_t>(kLut2GpuVa),
            kLutW, kLutH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(0.0f), f32u(0.0f), f32u(0.0f), f32u(1.0f),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr_ni(0x08E4u, 8u), f32u(0.0f), f32u(-1.0f), f32u(16.0f), f32u(16.0f),
                                 f32u(sky2[0]), f32u(sky2[1]), f32u(sky2[2]), f32u(sky2[3]),
            hdr(0x035Eu, 1u, 0u), 3u, hdr(0x0586u, 1u, 0u), 4u, hdr(0x0585u, 1u, 0u), 0u,

            // Pass 2: Clear-only 16x4 RGBA32F RT at kAliasGpuVa, then same-cpu_va Fermi2DBlit(dst_linear=1)
            // from kAliasGpuVa -> kAliasCpuVa (src_rt == dst_rt!). Clear-only ensures bl_dirty does NOT run on it;
            // ONLY the fixed same-cpu_va Fermi2DBlit(dst_linear=1) can populate linear pixels at kAliasCpuVa!
            hdr(0x0200u, 9u, 0u), static_cast<uint32_t>(kAliasGpuVa >> 32), static_cast<uint32_t>(kAliasGpuVa),
            kAliasW, kAliasH, 0xC0u, 0x00u, 1u, 0u, 0u,
            hdr(0x0360u, 4u, 0u), f32u(alias_c[0]), f32u(alias_c[1]), f32u(alias_c[2]), f32u(alias_c[3]),
            hdr(0x0674u, 1u, 0u), 0x3Cu,
            hdr(0x0080u, 10u, 3u), 0xC0u, 1u, 0u, 1u, 0u, kAliasPitch, kAliasW, kAliasH,
            static_cast<uint32_t>(kAliasCpuVa >> 32), static_cast<uint32_t>(kAliasCpuVa),
            hdr(0x008Cu, 10u, 3u), 0xC0u, 0u, 0u, 1u, 0u, 0u, kAliasW, kAliasH,
            static_cast<uint32_t>(kAliasGpuVa >> 32), static_cast<uint32_t>(kAliasGpuVa),
            hdr(0x0223u, 1u, 3u), 0u,
            hdr(0x022Cu, 12u, 3u), 0u, 0u, kAliasW, kAliasH, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u,
        };
        fe.ProcessPushbuffer(pb_bl, sizeof(pb_bl) / sizeof(pb_bl[0]), 0x1080000ull);
        fe.EndFrame();
        rec.UboRing().FlushWritten();
        rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                dual_va, nullptr, &fe.MutableComputes(), dual_span, dual_span_ts,
                                nullptr, &fe.GpuCopies());
        const auto ft_bl = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, false,
                                                   &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, dual_va, nullptr,
                                               dual_span_ts, false, 0.0, 0ull, false);

        // Deswizzle both 256x3 RGBA32F LUTs from guest RAM exactly as CPU nvnTextureReadTexels does!
        std::vector<uint8_t> dec1(kLutW * kLutH * kLutBpp, 0u);
        std::vector<uint8_t> dec2(kLutW * kLutH * kLutBpp, 0u);
        gpu::DeswizzleBlockLinear(dec1.data(), fastmem + kLut1CpuVa, kLutW, kLutH, kLutBpp, 1u, false);
        gpu::DeswizzleBlockLinear(dec2.data(), fastmem + kLut2CpuVa, kLutW, kLutH, kLutBpp, 1u, false);
        auto chk_lut = [&](const char* label, const std::vector<uint8_t>& dec, const float want[4]) {
            bool ok = ft_bl.ok;
            float got[4]{};
            uint32_t bx = 0u, by = 0u;
            for (uint32_t y = 0u; y < kLutH && ok; ++y) {
                for (const uint32_t x : {0u, 64u, 128u, 255u}) {
                    std::memcpy(got, dec.data() + (static_cast<size_t>(y) * kLutW + x) * kLutBpp, 16u);
                    for (int c = 0; c < 4; ++c) {
                        if (std::fabs(got[c] - want[c]) > 1e-4f) {
                            bx = x; by = y; ok = false; break;
                        }
                    }
                    if (!ok) break;
                }
            }
            if (!ok) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: block-linear RT readback %s (%u,%u) got=(%.5f,%.5f,%.5f,%.5f) want=(%.5f,%.5f,%.5f,%.5f)\n",
                             label, bx, by, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
                ++errs;
            }
        };
        chk_lut("SkyLut1_256x3_RGBA32F", dec1, sky1);
        chk_lut("SkyLut2_256x3_RGBA32F", dec2, sky2);
        // Verify unused GOB row y=3 in GOB 0 was NOT overwritten (sentinel 0xDEADBEEF preserved).
        const uint32_t tail_off = gpu::TegraIntraGobOffset(0u, 3u, false);
        uint32_t tail_w = 0u;
        std::memcpy(&tail_w, fastmem + kLut1CpuVa + tail_off, 4u);
        if (tail_w != 0xDEADBEEFu) {
            std::fprintf(stderr, "vk-self-test FAIL: block-linear RT readback clobbered unused GOB row y=3 (0x%08x)\n", tail_w);
            ++errs;
        }
        // Verify same-cpu_va alias Fermi2DBlit(dst_linear=1) wrote linear RGBA32F pixels into kAliasCpuVa!
        float got_al[4]{};
        std::memcpy(got_al, fastmem + kAliasCpuVa + (2u * kAliasW + 7u) * kLutBpp, 16u);
        if (!ft_bl.ok || std::fabs(got_al[0] - alias_c[0]) > 1e-4f || std::fabs(got_al[1] - alias_c[1]) > 1e-4f ||
            std::fabs(got_al[2] - alias_c[2]) > 1e-4f || std::fabs(got_al[3] - alias_c[3]) > 1e-4f) {
            std::fprintf(stderr,
                         "vk-self-test FAIL: same-cpu_va Fermi2DBlit(dst_linear) got=(%.5f,%.5f,%.5f,%.5f) want=(%.5f,%.5f,%.5f,%.5f)\n",
                         got_al[0], got_al[1], got_al[2], got_al[3], alias_c[0], alias_c[1], alias_c[2], alias_c[3]);
            ++errs;
        }
        // Restore standard Stage1 VA mapper for remaining sub-tests.
        fe.SetGpuVaMapper([](uint64_t gva, void* u) -> uint8_t* {
            if (gva >= kGuestLo && gva < kGuestLo + kGuestSize) return static_cast<uint8_t*>(u) + gva;
            return nullptr;
        }, fastmem);
        if (errs == 0) {
            std::printf("vk-self-test: dual-mapped 256x3 RGBA32F block-linear RT readback + same-cpu_va Fermi2DBlit PASS\n");
        }
    }

    // ---- Sub-test: WSI swapchain image release on primary CB end OOM (-2) ----
    // Verifies both VK_EXT_swapchain_maintenance1 release and QueuePresentKHR fallback drain img_avail_sem_
    // and never leak swapchain images across repeated primary CB allocation failures.
    {
        VkImage mock_img = VK_NULL_HANDLE;
        VkDeviceMemory mock_mem = VK_NULL_HANDLE;
        VkImageView mock_view = VK_NULL_HANDLE;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent = {W, H, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        bool mock_ok = (vk.CreateImage(vk.device, &ici, nullptr, &mock_img) == VK_SUCCESS);
        if (mock_ok) {
            VkMemoryRequirements mr{};
            vk.GetImageMemoryRequirements(vk.device, mock_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                     vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            mock_ok = (vk.AllocateMemory(vk.device, &mai, nullptr, &mock_mem) == VK_SUCCESS &&
                       vk.BindImageMemory(vk.device, mock_img, mock_mem, 0) == VK_SUCCESS);
        }
        if (mock_ok) {
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = mock_img;
            ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ivci.format = VK_FORMAT_B8G8R8A8_UNORM;
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            mock_ok = (vk.CreateImageView(vk.device, &ivci, nullptr, &mock_view) == VK_SUCCESS);
        }
        if (!mock_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: WSI recovery mock image setup failed\n");
            ++errs;
        } else {
            struct MockWsiState {
                bool held[4]{};
                bool sem_signaled = false;
                bool pres_sem_signaled = false;
                VkSemaphore acq_sem = VK_NULL_HANDLE;
                VkSemaphore pres_sem = VK_NULL_HANDLE;
                uint32_t next_idx = 0;
                uint32_t acq_ok = 0;
                uint32_t rel_ok = 0;
                uint32_t pres_ok = 0;
                bool proto_err = false;
                PFN_vkEndCommandBuffer orig_end = nullptr;
                PFN_vkCmdPipelineBarrier orig_bar = nullptr;
            };
            static MockWsiState s_wsi;
            s_wsi = MockWsiState{};
            s_wsi.orig_end = vk.EndCommandBuffer;
            s_wsi.orig_bar = vk.CmdPipelineBarrier;

            const bool orig_has_sc = vk.has_swapchain;
            const VkSwapchainKHR orig_sc = vk.swapchain;
            const uint32_t orig_sc_cnt = vk.swapchain_image_count;
            const bool orig_can_dst = vk.swapchain_can_transfer_dst;
            const VkExtent2D orig_ext = vk.swapchain_extent;
            const auto orig_acq = vk.AcquireNextImageKHR;
            const auto orig_sub = vk.QueueSubmit;
            const auto orig_pres = vk.QueuePresentKHR;
            const auto orig_rel = vk.ReleaseSwapchainImagesEXT;
            const auto orig_end = vk.EndCommandBuffer;
            const auto orig_bar = vk.CmdPipelineBarrier;

            vk.has_swapchain = true;
            vk.swapchain = reinterpret_cast<VkSwapchainKHR>(0x1234ull);
            vk.swapchain_image_count = 4u;
            vk.swapchain_can_transfer_dst = true;
            vk.swapchain_extent = {W, H};
            vk.CmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
                                       VkDependencyFlags df, uint32_t mc, const VkMemoryBarrier* mb,
                                       uint32_t bc, const VkBufferMemoryBarrier* bb,
                                       uint32_t ic, const VkImageMemoryBarrier* ib) {
                if (ic > 0u && ib != nullptr) {
                    std::vector<VkImageMemoryBarrier> patched(ib, ib + ic);
                    for (auto& b : patched) {
                        if (b.oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                        if (b.newLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    }
                    s_wsi.orig_bar(cb, ss, ds, df, mc, mb, bc, bb, ic, patched.data());
                    return;
                }
                s_wsi.orig_bar(cb, ss, ds, df, mc, mb, bc, bb, ic, ib);
            };
            for (uint32_t i = 0u; i < 4u; ++i) {
                vk.swapchain_images[i] = mock_img;
                vk.swapchain_views[i] = mock_view;
            }
            vk.AcquireNextImageKHR = [](VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore sem,
                                        VkFence, uint32_t* pIdx) -> VkResult {
                if (s_wsi.sem_signaled) { s_wsi.proto_err = true; return VK_ERROR_VALIDATION_FAILED_EXT; }
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t idx = (s_wsi.next_idx + k) % 4u;
                    if (!s_wsi.held[idx]) {
                        s_wsi.held[idx] = true;
                        s_wsi.sem_signaled = true;
                        s_wsi.acq_sem = sem;
                        s_wsi.next_idx = (idx + 1u) % 4u;
                        ++s_wsi.acq_ok;
                        *pIdx = idx;
                        return VK_SUCCESS;
                    }
                }
                return VK_TIMEOUT;
            };
            vk.EndCommandBuffer = [](VkCommandBuffer cb) -> VkResult {
                (void)s_wsi.orig_end(cb);
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            };
            vk.QueueSubmit = [](VkQueue, uint32_t count, const VkSubmitInfo* submits, VkFence) -> VkResult {
                if (count != 1u || submits[0].commandBufferCount != 0u ||
                    submits[0].waitSemaphoreCount != 1u || submits[0].pWaitSemaphores[0] != s_wsi.acq_sem ||
                    !s_wsi.sem_signaled) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.sem_signaled = false;
                if (submits[0].signalSemaphoreCount == 1u) {
                    s_wsi.pres_sem = submits[0].pSignalSemaphores[0];
                    s_wsi.pres_sem_signaled = true;
                }
                return VK_SUCCESS;
            };
            auto mock_release = [](VkDevice, const VkReleaseSwapchainImagesInfoEXT* info) -> VkResult {
                if (s_wsi.sem_signaled || !info || info->imageIndexCount != 1u) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                const uint32_t idx = info->pImageIndices[0];
                if (idx >= 4u || !s_wsi.held[idx]) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.held[idx] = false;
                ++s_wsi.rel_ok;
                return VK_SUCCESS;
            };
            vk.QueuePresentKHR = [](VkQueue, const VkPresentInfoKHR* info) -> VkResult {
                if (s_wsi.sem_signaled || !s_wsi.pres_sem_signaled || !info || info->swapchainCount != 1u ||
                    info->waitSemaphoreCount != 1u || info->pWaitSemaphores[0] != s_wsi.pres_sem) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                const uint32_t idx = info->pImageIndices[0];
                if (idx >= 4u || !s_wsi.held[idx]) {
                    s_wsi.proto_err = true;
                    return VK_ERROR_VALIDATION_FAILED_EXT;
                }
                s_wsi.pres_sem_signaled = false;
                s_wsi.held[idx] = false;
                ++s_wsi.pres_ok;
                return VK_SUCCESS;
            };

            auto run_oom_batch = [&](bool use_release_ext) {
                s_wsi = MockWsiState{};
                s_wsi.orig_end = orig_end;
                s_wsi.orig_bar = orig_bar;
                vk.ReleaseSwapchainImagesEXT = use_release_ext ? mock_release : nullptr;
                for (uint32_t iter = 0u; iter < 6u; ++iter) {
                    rec.BeginFrameSlot(iter & 1u, iter);
                    fe.BeginFrame(iter);
                    const uint32_t pb_oom[] = {
                        hdr(0x0200u, 5u), 0u, static_cast<uint32_t>(kRtVa), 64u, 64u, 0x000000D5u,
                        hdr(0x0487u, 1u), 1u,
                        hdr(0x0360u, 4u), 0u, 0u, 0u, f32u(1.0f),
                        hdr(0x043Eu, 1u), 0u,
                        hdr(0x0674u, 1u), 0x3Cu,
                    };
                    fe.ProcessPushbuffer(pb_oom, sizeof(pb_oom) / sizeof(pb_oom[0]), 0x1090000ull);
                    fe.EndFrame();
                    rec.UboRing().FlushWritten();
                    rec.ResolveDrawTextures(fastmem, fe.MutablePasses(), fe.Draws(), fe.MutableDrawResources(),
                                            translate_va, nullptr, &fe.MutableComputes(), translate_span, translate_span_ts);
                    const auto ft = rec.RenderFrameParallel(fe.Passes(), fe.Draws(), 4u, nullptr, true,
                                                            &fe.DrawResourcesList(), &fe.Computes(), &fe.GpuCopies());
                    if (ft.ok) s_wsi.proto_err = true;
                }
                const bool any_held = s_wsi.held[0] || s_wsi.held[1] || s_wsi.held[2] || s_wsi.held[3];
                const uint32_t want_rel = use_release_ext ? 6u : 0u;
                const uint32_t want_pres = use_release_ext ? 0u : 6u;
                if (s_wsi.proto_err || any_held || s_wsi.sem_signaled || s_wsi.pres_sem_signaled ||
                    s_wsi.acq_ok != 6u || s_wsi.rel_ok != want_rel || s_wsi.pres_ok != want_pres) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: WSI primary OOM recovery (ext=%d) proto=%d held=%d acq=%u rel=%u pres=%u\n",
                                 use_release_ext ? 1 : 0, s_wsi.proto_err ? 1 : 0, any_held ? 1 : 0,
                                 s_wsi.acq_ok, s_wsi.rel_ok, s_wsi.pres_ok);
                    ++errs;
                }
            };
            run_oom_batch(true);
            run_oom_batch(false);
            if (errs == 0) {
                std::printf("vk-self-test: WSI swapchain release on primary CB OOM (ext + present fallback) PASS\n");
            }

            vk.has_swapchain = orig_has_sc;
            vk.swapchain = orig_sc;
            vk.swapchain_image_count = orig_sc_cnt;
            vk.swapchain_can_transfer_dst = orig_can_dst;
            vk.swapchain_extent = orig_ext;
            for (uint32_t i = 0u; i < 4u; ++i) {
                vk.swapchain_images[i] = VK_NULL_HANDLE;
                vk.swapchain_views[i] = VK_NULL_HANDLE;
            }
            vk.AcquireNextImageKHR = orig_acq;
            vk.QueueSubmit = orig_sub;
            vk.QueuePresentKHR = orig_pres;
            vk.ReleaseSwapchainImagesEXT = orig_rel;
            vk.EndCommandBuffer = orig_end;
            vk.CmdPipelineBarrier = orig_bar;
        }
        vk.DeviceWaitIdle(vk.device);
        if (mock_view) vk.DestroyImageView(vk.device, mock_view, nullptr);
        if (mock_img) vk.DestroyImage(vk.device, mock_img, nullptr);
        if (mock_mem) vk.FreeMemory(vk.device, mock_mem, nullptr);
    }

    // Tier-1 TextureCache::DefragSparseSlabs validation + pixel-exact GPU-copy migration test
    {
        gpu::TextureCache dcache;
        if (!dcache.Init(&vk, 32ull * 1024 * 1024)) {
            std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs TextureCache::Init failed\n");
            ++errs;
        } else {
            VkCommandPool dpool = VK_NULL_HANDLE;
            VkCommandBuffer dcb = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo dpci{};
            dpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            dpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            dpci.queueFamilyIndex = vk.graphics_queue_family;
            vk.CreateCommandPool(vk.device, &dpci, nullptr, &dpool);
            VkCommandBufferAllocateInfo dcai{};
            dcai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            dcai.commandPool = dpool;
            dcai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            dcai.commandBufferCount = 1;
            vk.AllocateCommandBuffers(vk.device, &dcai, &dcb);

            auto submit_dcb = [&]() {
                vk.EndCommandBuffer(dcb);
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &dcb;
                vk.QueueSubmit(vk.graphics_queue, 1, &si, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);
                vk.ResetCommandPool(vk.device, dpool, 0);
            };

            // Upload 4 x 1024x1024 RGBA8 pitch textures (4 MiB each -> class 14 -> 2 blocks per 8 MiB slab)
            constexpr uint32_t kDim = 1024u;
            constexpr uint32_t kPitch = kDim * 4u;
            constexpr uint32_t kColors[4] = {0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFF00FFFFu};
            std::vector<uint32_t> pix(kDim * kDim);
            dcache.SetFrame(10u);
            dcache.ResetStaging();
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            vk.BeginCommandBuffer(dcb, &bi);
            // Populate the 3 reserved fallback slots (kReservedTextures = 3) before uploading test textures
            std::vector<uint32_t> tiny(16u, 0xFFFFFFFFu);
            for (uint32_t r = 0; r < 3u; ++r) {
                (void)dcache.UploadFromTic(
                    dcb, 0x40000000ull + static_cast<uint64_t>(r) * 0x10000ull,
                    reinterpret_cast<const uint8_t*>(tiny.data()), 4u, 4u,
                    /*tic_format=*/0x08u, false, /*block_linear=*/false, 1u, 16u);
            }
            const gpu::CachedTexture* texs[4]{};
            for (uint32_t t = 0; t < 4u; ++t) {
                std::fill(pix.begin(), pix.end(), kColors[t]);
                texs[t] = dcache.UploadFromTic(
                    dcb, 0x50000000ull + static_cast<uint64_t>(t) * 0x1000000ull,
                    reinterpret_cast<const uint8_t*>(pix.data()), kDim, kDim,
                    /*tic_format=*/0x08u /*A8B8G8R8*/, false, /*block_linear=*/false, 1u, kPitch);
            }
            dcache.FlushStaging();
            submit_dcb();
            if (!texs[0] || !texs[1] || !texs[2] || !texs[3] ||
                texs[0]->slab_id < 0 || texs[1]->slab_id != texs[0]->slab_id ||
                texs[2]->slab_id < 0 || texs[3]->slab_id != texs[2]->slab_id ||
                texs[0]->slab_id == texs[2]->slab_id) {
                std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs initial slab layout unexpected (%d,%d,%d,%d)\n",
                             texs[0] ? texs[0]->slab_id : -9, texs[1] ? texs[1]->slab_id : -9,
                             texs[2] ? texs[2]->slab_id : -9, texs[3] ? texs[3]->slab_id : -9);
                ++errs;
            } else {
                const int32_t slab0 = texs[0]->slab_id;
                const VkImage old_img3 = texs[3]->image;
                const VkImageView old_view3 = texs[3]->view;
                // Evict texture 0 (in slab 0) and texture 2 (in slab 1) -> both slabs 50% occupied!
                const std::pair<uint64_t, uint64_t> inv[2] = {
                    {0x50000000ull, 0x400000ull},
                    {0x52000000ull, 0x400000ull},
                };
                dcache.InvalidateRanges(inv, 2u);
                for (uint32_t f = 11u; f <= 16u; ++f) dcache.SetFrame(f);
                const size_t free_before = dcache.SlabFreeBytes();
                const uint32_t gen_before = dcache.Generation();

                bool defrag_open = false;
                struct DcbCtx { gpu::VkContext* vk; VkCommandBuffer cb; bool* open; } dctx{&vk, dcb, &defrag_open};
                const uint32_t migrated = dcache.DefragSparseSlabs(
                    [](void* u) -> VkCommandBuffer {
                        auto* c = static_cast<DcbCtx*>(u);
                        if (!*c->open) {
                            VkCommandBufferBeginInfo dbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                                         VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                            c->vk->BeginCommandBuffer(c->cb, &dbi);
                            *c->open = true;
                        }
                        return c->cb;
                    },
                    &dctx, /*max_textures=*/4u, /*max_bytes=*/16ull << 20, /*min_free_bytes=*/0ull);
                if (defrag_open) submit_dcb();

                // Advance 5 frames so retired old image is reaped and emptied slab 1 is freed!
                for (uint32_t f = 17u; f <= 22u; ++f) dcache.SetFrame(f);
                dcache.ReleaseEmptySlabs(false);

                const size_t free_after = dcache.SlabFreeBytes();
                const uint32_t gen_after = dcache.Generation();
                if (migrated != 1u || gen_after == gen_before || texs[3]->slab_id != slab0 ||
                    texs[3]->image == old_img3 || texs[3]->view == old_view3 ||
                    free_before == 0u || free_after >= free_before) {
                    std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs mig=%u gen=%u->%u slab=%d(want %d) free=%zu->%zu\n",
                                 migrated, gen_before, gen_after, texs[3]->slab_id, slab0, free_before, free_after);
                    ++errs;
                } else {
                    // Verify pixel-exact content survived vkCmdCopyImage migration!
                    gpu::DeviceBumpBuffer rb;
                    if (!rb.Init(&vk, kDim * kDim * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                        std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs readback init failed\n");
                        ++errs;
                    } else {
                        vk.BeginCommandBuffer(dcb, &bi);
                        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                texs[3]->image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                        vk.CmdPipelineBarrier(dcb, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                              0, 0, nullptr, 0, nullptr, 1, &b0);
                        VkBufferImageCopy bic{};
                        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        bic.imageExtent = {kDim, kDim, 1};
                        vk.CmdCopyImageToBuffer(dcb, texs[3]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                rb.Handle(), 1, &bic);
                        VkImageMemoryBarrier b1 = b0;
                        b1.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        b1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        vk.CmdPipelineBarrier(dcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                              0, 0, nullptr, 0, nullptr, 1, &b1);
                        submit_dcb();
                        const auto* out_px = reinterpret_cast<const uint32_t*>(rb.MappedBase());
                        if (out_px[0] != kColors[3] || out_px[kDim * 512u + 512u] != kColors[3]) {
                            std::fprintf(stderr, "vk-self-test FAIL: DefragSparseSlabs pixel mismatch got 0x%08x/0x%08x want 0x%08x\n",
                                         out_px[0], out_px[kDim * 512u + 512u], kColors[3]);
                            ++errs;
                        } else {
                            std::printf("vk-self-test: TextureCache::DefragSparseSlabs GPU-copy migration + slab free + pixel check PASS\n");
                        }
                        rb.Shutdown();
                    }
                }
            }
            vk.DestroyCommandPool(vk.device, dpool, nullptr);
            dcache.Shutdown();
        }
    }

    // Cold-cache EDS3 key-collapse + GPL 4-part stage reuse + IsGplFastLinkReady validation test
    if (vk.has_vk13_dyn_state && vk.has_vertex_input_dynamic_state &&
        vk.has_eds3_blend && vk.has_eds3_color_write_mask &&
        vk.has_eds3_depth_clamp_enable && vk.has_eds3_alpha_to_coverage && vk.has_gpl_fast_link) {
        VkDescriptorSetLayout dummy_dsl = VK_NULL_HANDLE;
        VkPipelineLayout dummy_pl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dummy_dsl;
        if (vk.CreateDescriptorSetLayout(vk.device, &dci, nullptr, &dummy_dsl) == VK_SUCCESS &&
            vk.CreatePipelineLayout(vk.device, &plci, nullptr, &dummy_pl) == VK_SUCCESS) {
            shader::PipelineCache gpl_pc;
            if (!gpl_pc.Init(&vk, dummy_pl, VK_FORMAT_R8G8B8A8_UNORM, 0ull)) {
                std::fprintf(stderr, "vk-self-test FAIL: GPL PipelineCache::Init failed\n");
                ++errs;
            } else {
                std::vector<uint32_t> vs1(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
                std::vector<uint32_t> vs2 = vs1;
                for (auto& w : vs2) {
                    if (w == 0xbf000000u) { w = 0xbe800000u; break; }
                }
                std::vector<uint32_t> vs3 = vs1;
                for (auto& w : vs3) {
                    if (w == 0xbf000000u) { w = 0xbd800000u; break; }
                }
                std::vector<uint32_t> fs1(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
                std::vector<uint32_t> fs2 = fs1;
                for (auto& w : fs2) {
                    if (w == 0x5f74756fu) { w = 0x5f747561u; break; }
                }
                auto make_pair = [](const std::vector<uint32_t>& vs, const std::vector<uint32_t>& fs) {
                    shader::Switch2GraphicsSpirvPair p{};
                    p.ok = true;
                    p.split_descriptor_sets = true;
                    p.frag_color_mask = 0xFu;
                    p.vs_spirv = vs;
                    p.fs_spirv = fs;
                    shader::DescriptorBindingSpec ubo{};
                    ubo.binding = 0u;
                    ubo.type = 0u;
                    ubo.stage_mask = 1u;
                    ubo.cbuf_index = 0u;
                    ubo.count = 1u;
                    p.bindings.push_back(ubo);
                    return p;
                };
                const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
                const uint32_t blend_off[8]{0u};
                const uint32_t blend_on[8]{1u | (6u << 1) | (7u << 6) | (6u << 14) | (7u << 19)};
                const auto p0 = shader::GetGlobalPsoCompileStats();
                auto p11 = make_pair(vs1, fs1);
                const auto* cp_a = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x20000ull, p11, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto* cp_b = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x20000ull, p11, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0x00000007u, &fmt, blend_on, (1u << 25) | (1u << 26), VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p1 = shader::GetGlobalPsoCompileStats();
                auto p12 = make_pair(vs1, fs2);
                const auto* cp_12 = gpl_pc.GetOrCompileSwitch2(
                    0x10000ull, 0x21000ull, p12, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p2 = shader::GetGlobalPsoCompileStats();
                auto p21 = make_pair(vs2, fs1);
                const auto* cp_21 = gpl_pc.GetOrCompileSwitch2(
                    0x11000ull, 0x20000ull, p21, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p3 = shader::GetGlobalPsoCompileStats();

                shader::PipelineCache::PendingAcoJob ready_job{};
                ready_job.kind = shader::PipelineCache::PendingAcoKind::Graphics;
                ready_job.gfx_pair = make_pair(vs2, fs2);
                const bool ready_22 = gpl_pc.IsGplFastLinkReady(ready_job);

                shader::PipelineCache::PendingAcoJob cold_job{};
                cold_job.kind = shader::PipelineCache::PendingAcoKind::Graphics;
                cold_job.gfx_pair = make_pair(vs3, fs2);
                const bool ready_32 = gpl_pc.IsGplFastLinkReady(cold_job);

                auto p22 = make_pair(vs2, fs2);
                const auto* cp_22 = gpl_pc.GetOrCompileSwitch2(
                    0x11000ull, 0x21000ull, p22, nullptr, nullptr, 4u, 0u, fmt, 1u, 0u,
                    0xFFFFFFFFu, &fmt, blend_off, 0u, VK_FORMAT_D32_SFLOAT_S8_UINT);
                const auto p4 = shader::GetGlobalPsoCompileStats();

                const bool ok_eds3 = (cp_a != nullptr && cp_b != nullptr &&
                                      cp_a->pipeline_id == cp_b->pipeline_id && cp_a->uses_split_sets);
                const bool ok_reuse = (cp_12 != nullptr && cp_21 != nullptr && cp_22 != nullptr &&
                                       (p1.gpl_vs_lib_n - p0.gpl_vs_lib_n) == 1u &&
                                       (p1.gpl_fs_lib_n - p0.gpl_fs_lib_n) == 1u &&
                                       (p2.gpl_vs_lib_n - p1.gpl_vs_lib_n) == 0u &&
                                       (p2.gpl_fs_lib_n - p1.gpl_fs_lib_n) == 1u &&
                                       (p3.gpl_vs_lib_n - p2.gpl_vs_lib_n) == 1u &&
                                       (p3.gpl_fs_lib_n - p2.gpl_fs_lib_n) == 0u &&
                                       (p4.gpl_vs_lib_n - p3.gpl_vs_lib_n) == 0u &&
                                       (p4.gpl_fs_lib_n - p3.gpl_fs_lib_n) == 0u &&
                                       (p4.gpl_link_n - p0.gpl_link_n) == 4u &&
                                       ready_22 && !ready_32);
                if (!ok_eds3 || !ok_reuse) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: EDS3/GPL check failed (eds3=%d reuse=%d ready22=%d ready32=%d vs=%llu/%llu/%llu/%llu fs=%llu/%llu/%llu/%llu links=%llu)\n",
                                 ok_eds3 ? 1 : 0, ok_reuse ? 1 : 0, ready_22 ? 1 : 0, ready_32 ? 1 : 0,
                                 static_cast<unsigned long long>(p1.gpl_vs_lib_n - p0.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p2.gpl_vs_lib_n - p1.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p3.gpl_vs_lib_n - p2.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_vs_lib_n - p3.gpl_vs_lib_n),
                                 static_cast<unsigned long long>(p1.gpl_fs_lib_n - p0.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p2.gpl_fs_lib_n - p1.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p3.gpl_fs_lib_n - p2.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_fs_lib_n - p3.gpl_fs_lib_n),
                                 static_cast<unsigned long long>(p4.gpl_link_n - p0.gpl_link_n));
                    ++errs;
                } else {
                    std::printf("vk-self-test: EDS3 key-collapse + GPL 4-part stage reuse + IsGplFastLinkReady PASS\n");
                }
                gpl_pc.Shutdown();
            }
            vk.DestroyPipelineLayout(vk.device, dummy_pl, nullptr);
            vk.DestroyDescriptorSetLayout(vk.device, dummy_dsl, nullptr);
        }
    }

    if (!TestEarlyPipelineBuilds(rec)) {
        std::fprintf(stderr, "vk-self-test FAIL: early pipeline publication or join\n");
        ++errs;
    } else {
        std::printf("vk-self-test: required background pipelines + foreground join PASS\n");
    }
    // PipelineCache::entries_ pointer stability across >1024 pushes (prevents CsParSlot/last_cs_cp UAF)
    {
        shader::PipelineCache stab_pc;
        stab_pc.Init(&vk, VK_NULL_HANDLE, VK_FORMAT_B8G8R8A8_UNORM, 0ull);
        const uint32_t wg[3]{64u, 1u, 1u};
        shader::Switch2SpirvOutput cs0{};
        cs0.ok = true;
        cs0.spirv = {0x07230203u, 0x00010500u, 0u, 1u, 0u};
        const auto* first = stab_pc.ReflectAndEnqueueSwitch2Compute(0x140000000ull, std::move(cs0), wg);
        bool stab_ok = (first != nullptr && first->pipeline_id == 1u);
        for (uint32_t i = 1u; stab_ok && i < 1100u; ++i) {
            shader::Switch2SpirvOutput csi{};
            csi.ok = true;
            csi.spirv = {0x07230203u, 0x00010500u, 0u, 1u, i};
            const auto* p = stab_pc.ReflectAndEnqueueSwitch2Compute(
                0x140000000ull + static_cast<uint64_t>(i) * 0x100ull, std::move(csi), wg);
            if (p == nullptr || p->pipeline_id != i + 1u) stab_ok = false;
        }
        const auto* first_after = stab_pc.FindById(1u);
        if (!stab_ok || first_after != first || first_after->pipeline_id != 1u ||
            first_after->cs_gpu_va != 0x140000000ull) {
            std::fprintf(stderr, "vk-self-test FAIL: PipelineCache::entries_ pointer stability across >1024 entries\n");
            ++errs;
        } else {
            std::printf("vk-self-test: PipelineCache::entries_ pointer stability (>1024 entries) PASS\n");
        }
        stab_pc.Shutdown();
    }

    // Sub-test: RtSubCropSlot — GOB-padded RT (128x96, rows 0..63 colored, 64..95 black padding)
    // sampled by smaller logical 128x64 TIC at v=0.95 (row 60 on cropped 128x64 vs row 91 black on 128x96),
    // plus mid-frame RT overwrite + re-copy verification (Pass 1 GREEN -> Pass 3 BLUE).
    {
        static constexpr uint32_t kCropFsVertSpv[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000028u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000020u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
            0x00000078u, 0x00060005u, 0x0000000bu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00030005u,
            0x00000014u, 0x00000079u, 0x00060005u, 0x0000001eu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u,
            0x00060006u, 0x0000001eu, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001eu,
            0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001eu, 0x00000002u,
            0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000001eu, 0x00000003u, 0x435f6c67u,
            0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000020u, 0x00000000u, 0x00040047u, 0x0000000bu,
            0x0000000bu, 0x0000002au, 0x00030047u, 0x0000001eu, 0x00000002u, 0x00050048u, 0x0000001eu, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x0000001eu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x0000001eu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000001eu, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
            0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040015u, 0x00000009u, 0x00000020u,
            0x00000001u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu,
            0x00000001u, 0x0004002bu, 0x00000009u, 0x0000000du, 0x00000001u, 0x0004002bu, 0x00000009u, 0x0000000fu,
            0x00000002u, 0x0004002bu, 0x00000006u, 0x00000012u, 0x3f800000u, 0x00040017u, 0x0000001au, 0x00000006u,
            0x00000004u, 0x00040015u, 0x0000001bu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001bu, 0x0000001cu,
            0x00000001u, 0x0004001cu, 0x0000001du, 0x00000006u, 0x0000001cu, 0x0006001eu, 0x0000001eu, 0x0000001au,
            0x00000006u, 0x0000001du, 0x0000001du, 0x00040020u, 0x0000001fu, 0x00000003u, 0x0000001eu, 0x0004003bu,
            0x0000001fu, 0x00000020u, 0x00000003u, 0x0004002bu, 0x00000009u, 0x00000021u, 0x00000000u, 0x0004002bu,
            0x00000006u, 0x00000024u, 0x00000000u, 0x00040020u, 0x00000026u, 0x00000003u, 0x0000001au, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u,
            0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000014u, 0x00000007u, 0x0004003du, 0x00000009u,
            0x0000000cu, 0x0000000bu, 0x000500c7u, 0x00000009u, 0x0000000eu, 0x0000000cu, 0x0000000du, 0x000500c4u,
            0x00000009u, 0x00000010u, 0x0000000eu, 0x0000000fu, 0x0004006fu, 0x00000006u, 0x00000011u, 0x00000010u,
            0x00050083u, 0x00000006u, 0x00000013u, 0x00000011u, 0x00000012u, 0x0003003eu, 0x00000008u, 0x00000013u,
            0x0004003du, 0x00000009u, 0x00000015u, 0x0000000bu, 0x000500c7u, 0x00000009u, 0x00000016u, 0x00000015u,
            0x0000000fu, 0x000500c4u, 0x00000009u, 0x00000017u, 0x00000016u, 0x0000000du, 0x0004006fu, 0x00000006u,
            0x00000018u, 0x00000017u, 0x00050083u, 0x00000006u, 0x00000019u, 0x00000018u, 0x00000012u, 0x0003003eu,
            0x00000014u, 0x00000019u, 0x0004003du, 0x00000006u, 0x00000022u, 0x00000008u, 0x0004003du, 0x00000006u,
            0x00000023u, 0x00000014u, 0x00070050u, 0x0000001au, 0x00000025u, 0x00000022u, 0x00000023u, 0x00000024u,
            0x00000012u, 0x00050041u, 0x00000026u, 0x00000027u, 0x00000020u, 0x00000021u, 0x0003003eu, 0x00000027u,
            0x00000025u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kCropSampleFragSpv[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
            0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
            0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u,
            0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u,
            0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
            0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
            0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
            0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
            0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu,
            0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u,
            0x0004002bu, 0x00000006u, 0x00000010u, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x00000011u, 0x3f733333u,
            0x0005002cu, 0x0000000fu, 0x00000012u, 0x00000010u, 0x00000011u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du,
            0x00050057u, 0x00000007u, 0x00000013u, 0x0000000eu, 0x00000012u, 0x0003003eu, 0x00000009u, 0x00000013u,
            0x000100fdu, 0x00010038u,
        };
        shader::Switch2GraphicsSpirvPair cpair{};
        cpair.ok = true;
        cpair.frag_color_mask = 0xFu;
        cpair.vs_spirv.assign(std::begin(kCropFsVertSpv), std::end(kCropFsVertSpv));
        cpair.fs_spirv.assign(std::begin(kCropSampleFragSpv), std::end(kCropSampleFragSpv));
        shader::DescriptorBindingSpec samp{};
        samp.binding = 0u;
        samp.type = 2u; // SampledImage
        samp.stage_mask = 2u; // Fragment
        samp.cbuf_index = 0u;
        samp.cbuf_offset = 0u;
        samp.count = 1u;
        cpair.bindings.push_back(samp);
        shader::PipelineCache::PendingAcoJob cjob{};
        shader::CompiledPipeline cmeta{};
        const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
        constexpr uint64_t kCropVsVa = 0x45000ull;
        constexpr uint64_t kCropFsVa = 0x46000ull;
        uint32_t crop_pid = 0u;
        if (rec.TestPipelineCache().ReflectSwitch2Pipeline(kCropVsVa, kCropFsVa, std::move(cpair), nullptr, nullptr,
                4u, 0u, cfmt, 1u, 0u, 0xffffffffu, &cfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                0u, false, &cmeta, &cjob)) {
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(std::move(cmeta), kCropVsVa, 0u, kCropFsVa, false, &fresh);
            if (cp != nullptr) {
                cjob.pipeline_id = cp->pipeline_id;
                rec.TestPipelineCache().EnqueuePendingAco(std::move(cjob));
                rec.FinalizePendingPipelines();
                crop_pid = cp->pipeline_id;
            }
        }
        if (crop_pid == 0u || !rec.FindPipelineById(crop_pid) || !rec.FindPipelineById(crop_pid)->pipeline) {
            std::fprintf(stderr, "vk-self-test FAIL: RtSubCropSlot pipeline creation failed\n");
            ++errs;
        } else {
            constexpr uint64_t kCropRtVa = 0x3600000ull;   // 128x96 RGBA8 GOB-padded RT
            constexpr uint64_t kCropOut1Va = 0x3620000ull; // 128x64 RGBA8 output after pass 0 (GREEN)
            constexpr uint64_t kCropOut2Va = 0x3640000ull; // 128x64 RGBA8 output after pass 2 (BLUE)
            constexpr uint64_t kCropRb1Va = 0x3660000ull;  // 128x64 RGBA8 readback 1
            constexpr uint64_t kCropRb2Va = 0x3680000ull;  // 128x64 RGBA8 readback 2
            constexpr uint64_t kCropTicVa = 0x36a0000ull;
            constexpr uint64_t kCropTscVa = 0x36a1000ull;
            constexpr uint64_t kCropCbVa = 0x36a2000ull;

            std::memset(fastmem + kCropRb1Va, 0xCC, 128u * 64u * 4u);
            std::memset(fastmem + kCropRb2Va, 0xCC, 128u * 64u * 4u);
            // TIC[0]: 128x64 RGBA8 (tic_fmt=0x08 UNORM), tex_type=1 (2D), RGBA swizzle (2,3,4,5), gpu_va=kCropRtVa
            uint32_t tic0[8]{};
            tic0[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                      (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
            tic0[1] = static_cast<uint32_t>(kCropRtVa & 0xFFFFFFFFull);
            tic0[2] = static_cast<uint32_t>((kCropRtVa >> 32) & 0xFFFFull) | (2u << 21); // block-linear hdr_ver=2
            tic0[3] = 0u;
            tic0[4] = (128u - 1u) | (1u << 23); // width=128, tex_type=1 (2D)
            tic0[5] = (64u - 1u);               // height=64 (< 96 RT height!)
            std::memcpy(fastmem + kCropTicVa + 32u, tic0, sizeof(tic0));
            // TSC[1]: clamp-to-edge + nearest
            uint32_t tsc0[8]{};
            tsc0[0] = (2u << 0) | (2u << 3) | (2u << 6);
            tsc0[1] = (1u << 0) | (1u << 4);
            std::memcpy(fastmem + kCropTscVa + 32u, tsc0, sizeof(tsc0));
            // cbuf[0][0] = handle (tic=1, tsc=1; tic_idx=0 is reserved as null handle)
            uint32_t cb0_val = 1u | (1u << 20);
            std::memcpy(fastmem + kCropCbVa, &cb0_val, sizeof(cb0_val));

            rec.BeginFrameSlot(0u);
            std::vector<gpu::PassBatch> cpasses(4);
            // Pass 0: kCropRtVa 128x96 full BLACK clear + partial (0,0,128,64) GREEN clear
            cpasses[0].pass_index = 0u;
            cpasses[0].rt_va = kCropRtVa;
            cpasses[0].rt_vas[0] = kCropRtVa;
            cpasses[0].rt_count = 1u;
            cpasses[0].width = 128u;
            cpasses[0].height = 96u;
            cpasses[0].rt0_fmt = 0xD5u;
            cpasses[0].rt_fmts[0] = 0xD5u;
            cpasses[0].clear_on_load = true;
            cpasses[0].rt_clear_mask = 1u;
            cpasses[0].clear_color[3] = 1.0f;
            cpasses[0].rt_clear_colors[0][3] = 1.0f;
            cpasses[0].clear_rect_count = 1u;
            cpasses[0].clear_rects[0].x0 = 0u;
            cpasses[0].clear_rects[0].y0 = 0u;
            cpasses[0].clear_rects[0].x1 = 128u;
            cpasses[0].clear_rects[0].y1 = 64u;
            cpasses[0].clear_rects[0].aspect_mask = 1u;
            cpasses[0].clear_rects[0].rt_index = 0u;
            cpasses[0].clear_rects[0].color[1] = 1.0f;
            cpasses[0].clear_rects[0].color[3] = 1.0f;
            // Pass 1: kCropOut1Va 128x64 draw sampling kCropRtVa via 128x64 TIC at (0.5, 0.95)
            cpasses[1].pass_index = 1u;
            cpasses[1].rt_va = kCropOut1Va;
            cpasses[1].rt_vas[0] = kCropOut1Va;
            cpasses[1].rt_count = 1u;
            cpasses[1].width = 128u;
            cpasses[1].height = 64u;
            cpasses[1].rt0_fmt = 0xD5u;
            cpasses[1].rt_fmts[0] = 0xD5u;
            cpasses[1].clear_on_load = true;
            cpasses[1].rt_clear_mask = 1u;
            cpasses[1].clear_color[0] = 1.0f; cpasses[1].clear_color[3] = 1.0f;
            cpasses[1].rt_clear_colors[0][0] = 1.0f; cpasses[1].rt_clear_colors[0][3] = 1.0f;
            cpasses[1].first_draw = 0u;
            cpasses[1].draw_count = 1u;
            // Pass 2: kCropRtVa 128x96 full BLACK clear + partial (0,0,128,64) BLUE clear
            cpasses[2].pass_index = 2u;
            cpasses[2].rt_va = kCropRtVa;
            cpasses[2].rt_vas[0] = kCropRtVa;
            cpasses[2].rt_count = 1u;
            cpasses[2].width = 128u;
            cpasses[2].height = 96u;
            cpasses[2].rt0_fmt = 0xD5u;
            cpasses[2].rt_fmts[0] = 0xD5u;
            cpasses[2].clear_on_load = true;
            cpasses[2].rt_clear_mask = 1u;
            cpasses[2].clear_color[3] = 1.0f;
            cpasses[2].rt_clear_colors[0][3] = 1.0f;
            cpasses[2].clear_rect_count = 1u;
            cpasses[2].clear_rects[0].x0 = 0u;
            cpasses[2].clear_rects[0].y0 = 0u;
            cpasses[2].clear_rects[0].x1 = 128u;
            cpasses[2].clear_rects[0].y1 = 64u;
            cpasses[2].clear_rects[0].aspect_mask = 1u;
            cpasses[2].clear_rects[0].rt_index = 0u;
            cpasses[2].clear_rects[0].color[2] = 1.0f;
            cpasses[2].clear_rects[0].color[3] = 1.0f;
            // Pass 3: kCropOut2Va 128x64 draw sampling SAME kCropRtVa via SAME 128x64 TIC
            cpasses[3].pass_index = 3u;
            cpasses[3].rt_va = kCropOut2Va;
            cpasses[3].rt_vas[0] = kCropOut2Va;
            cpasses[3].rt_count = 1u;
            cpasses[3].width = 128u;
            cpasses[3].height = 64u;
            cpasses[3].rt0_fmt = 0xD5u;
            cpasses[3].rt_fmts[0] = 0xD5u;
            cpasses[3].clear_on_load = true;
            cpasses[3].rt_clear_mask = 1u;
            cpasses[3].clear_color[0] = 1.0f; cpasses[3].clear_color[3] = 1.0f;
            cpasses[3].rt_clear_colors[0][0] = 1.0f; cpasses[3].rt_clear_colors[0][3] = 1.0f;
            cpasses[3].first_draw = 1u;
            cpasses[3].draw_count = 1u;

            gpu::DrawRenderState cstate{};
            cstate.vp_w = 128.0f;
            cstate.vp_h = 64.0f;
            cstate.vp_max_z = 1.0f;
            cstate.has_viewport = true;
            cstate.sc_w = 128u;
            cstate.sc_h = 64u;
            cstate.has_scissor = true;
            cstate.color_mask_packed = 0xFFFFFFFFu;
            alignas(64) uint8_t ccb_mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            auto* ccb = reinterpret_cast<gpu::DrawCbufBlock*>(ccb_mem);
            ccb->guest_mask[1] = 1u;
            ccb->present_mask[1] = 1u;
            ccb->stage_off[0] = 0u;
            ccb->stage_off[1] = 0u;
            ccb->stage_off[2] = 1u;
            ccb->count = 1u;
            ccb->Entry(1u, 0u) = {kCropCbVa, 0ull, 256u, 1u, 0u, 0u, 0u};

            std::vector<gpu::DrawPacket> cdraws(2);
            std::vector<gpu::DrawResources> cres(2);
            for (uint32_t di = 0u; di < 2u; ++di) {
                std::memset(static_cast<void*>(&cres[di]), 0, sizeof(gpu::DrawResources));
                cdraws[di].pass_index = (di == 0u) ? 1u : 3u;
                cdraws[di].pipeline_id = crop_pid;
                cdraws[di].vertex_count = 3u;
                cdraws[di].instance_count = 1u;
                cdraws[di].topology = 4u;
                cdraws[di].vs_gpu_va = kCropVsVa;
                cdraws[di].fs_gpu_va = kCropFsVa;
                cres[di].state = &cstate;
                cres[di].cbufs = ccb;
                cres[di].tic_pool_va = kCropTicVa;
                cres[di].tsc_pool_va = kCropTscVa;
            }
            std::vector<gpu::GpuCopyPacket> ccopies(2);
            ccopies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            ccopies[0].before_pass_index = 4u;
            ccopies[0].dst_linear = 1u;
            ccopies[0].src_rt_fmt = 0xD5u;
            ccopies[0].src_va = kCropOut1Va;
            ccopies[0].dst_va = kCropRb1Va;
            ccopies[0].src_w = 128u; ccopies[0].src_h = 64u;
            ccopies[0].dst_w = 128u; ccopies[0].dst_h = 64u;
            ccopies[0].sx1 = 128; ccopies[0].sy1 = 64;
            ccopies[0].dx1 = 128; ccopies[0].dy1 = 64;
            ccopies[0].dst_pitch = 128u * 4u;
            ccopies[0].bpp = 4u;
            ccopies[1] = ccopies[0];
            ccopies[1].src_va = kCropOut2Va;
            ccopies[1].dst_va = kCropRb2Va;

            rec.ResolveDrawTextures(fastmem, cpasses, cdraws, cres, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &ccopies);
            const auto cft = rec.RenderFrameParallel(cpasses, cdraws, 4u, nullptr, false, &cres, nullptr, &ccopies);
            rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, false);
            uint32_t px1 = 0u, px2 = 0u;
            std::memcpy(&px1, fastmem + kCropRb1Va + (32u * 128u + 64u) * 4u, 4u);
            std::memcpy(&px2, fastmem + kCropRb2Va + (32u * 128u + 64u) * 4u, 4u);
            uint8_t r1, g1, b1, r2, g2, b2;
            unpack_rgb(px1, r1, g1, b1);
            unpack_rgb(px2, r2, g2, b2);
            if (!cft.ok || r1 > 4u || g1 < 250u || b1 > 4u || r2 > 4u || g2 > 4u || b2 < 250u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: RtSubCropSlot mismatch ok=%d p1=(%u,%u,%u want 0,255,0) p2=(%u,%u,%u want 0,0,255)\n",
                             cft.ok ? 1 : 0, r1, g1, b1, r2, g2, b2);
                ++errs;
            } else {
                std::printf("vk-self-test: RtSubCropSlot GOB-padded 128x96->128x64 crop + mid-frame re-copy PASS\n");
            }
        }
    }

    // Sub-test 6: Read-only v4 SSBO fastmem seeding preserves uncaptured RO SSBO pages across
    // multi-frame live replay without overwriting captured mf.pages or GPU-written aliases.
    {
        constexpr uint64_t kRoBaseVa = 0x100000ull;
        constexpr uint64_t kGwBaseVa = 0x102000ull;
        std::vector<uint8_t> ro_fm(0x110000u, 0u);
        gpu::GmmuTable sgmmu;
        sgmmu.AddMap({kRoBaseVa, kRoBaseVa, 0x10000ull, 0ull, false}, false);
        sgmmu.BumpTlbEpoch();

        gpu::MframeData::SsboPatch ro_p{};
        ro_p.gpu_va = kRoBaseVa;
        ro_p.flags = 0u;
        ro_p.data.resize(0x200u);
        for (size_t k = 0; k < ro_p.data.size(); ++k) ro_p.data[k] = static_cast<uint8_t>((k * 7u + 0x5Au) & 0xFFu);

        gpu::MframeData::SsboPatch gw_p{};
        gw_p.gpu_va = kGwBaseVa;
        gw_p.flags = gpu::kStorageWritten;
        gw_p.data.assign(0x100u, 0xCCu);

        std::vector<gpu::MframeData::SsboPatch> patches{ro_p, gw_p};
        SeedReadOnlySsboPagesIntoFastmem(ro_fm.data(), ro_fm.size(), sgmmu, patches);
        // Simulate captured mf.pages overriding a word in fastmem after seeding
        const uint32_t captured_override = 0xDEADBEEFu;
        std::memcpy(ro_fm.data() + kRoBaseVa + 0x1000u, &captured_override, 4u);

        bool seed_ok = (std::memcmp(ro_fm.data() + kRoBaseVa, ro_p.data.data(), ro_p.data.size()) == 0);
        bool gw_untouched = true;
        for (size_t k = 0; k < 0x100u; ++k) {
            if (ro_fm[kGwBaseVa + k] != 0u) { gw_untouched = false; break; }
        }
        uint32_t ov_read = 0u;
        std::memcpy(&ov_read, ro_fm.data() + kRoBaseVa + 0x1000u, 4u);
        if (!seed_ok || !gw_untouched || ov_read != captured_override) {
            std::fprintf(stderr, "vk-self-test FAIL: SeedReadOnlySsboPagesIntoFastmem seed_ok=%d gw_ok=%d ov=0x%x\n",
                         seed_ok ? 1 : 0, gw_untouched ? 1 : 0, ov_read);
            ++errs;
        } else {
            std::printf("vk-self-test: SeedReadOnlySsboPagesIntoFastmem RO seed + GW isolation PASS\n");
        }
    }

    // Sub-test 7: Pillar 1 (bindless cbuf table span resolver) + Pillar 2 (set 2 GPU bindless
    // TIC/TSC descriptor buffer heap init, upload, sync, and reset under Khronos validation).
    {
        constexpr uint64_t kTblGva = 0x200000ull;
        constexpr uint64_t kMatBase = 0x220000ull;
        constexpr uint64_t kTicPoolGva = 0x240000ull;
        constexpr uint64_t kTscPoolGva = 0x260000ull;
        constexpr uint64_t kTexDataGva = 0x280000ull;
        std::vector<uint8_t> bl_fm(0x300000u, 0u);
        gpu::GmmuTable bl_gmmu;
        bl_gmmu.AddMap({kTblGva, kTblGva, 0x100000ull, 0ull, false}, false);
        bl_gmmu.BumpTlbEpoch();

        // Populate bindless cbuf descriptor table with 4 valid descriptors in [kMatBase..kMatBase+0x2000)
        // plus one out-of-bucket outlier far away (64 MiB+ away) to test dominant-bucket clustering.
        auto make_cbuf_desc = [](uint64_t va, uint64_t sz_bytes) -> uint64_t {
            return ((va >> 4) & 0xFFFFFFFFFull) | (((sz_bytes >> 4) & 0x3FFFFull) << 45);
        };
        const uint64_t descs[5] = {
            make_cbuf_desc(kMatBase + 0x0000ull, 0x100u),
            make_cbuf_desc(kMatBase + 0x0400ull, 0x200u),
            make_cbuf_desc(kMatBase + 0x1000ull, 0x400u),
            make_cbuf_desc(kMatBase + 0x1c00ull, 0x400u),
            make_cbuf_desc(0x900000000ull, 0x100u), // outlier > 64 MiB away
        };
        std::memcpy(bl_fm.data() + kTblGva + 8u, &descs[0], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 16u, &descs[1], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 24u, &descs[2], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 32u, &descs[3], 8u);
        std::memcpy(bl_fm.data() + kTblGva + 40u, &descs[4], 8u);

        auto bl_tva = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, nullptr);
        };
        auto bl_tspan = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
            return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, out_c);
        };
        uint64_t resolved_base = 0ull;
        uint32_t resolved_sz = 0u, resolved_tbl_sz = 0u;
        // Pass packed {u32 byte_size=0x100000, u32 count=0x20000} root table hint.
        const uint64_t packed_hint = (0x20000ull << 32) | 0x100000ull;
        const bool tbl_ok = rec.TestResolveBindlessCbufTableSpan(
            kTblGva, packed_hint, bl_fm.data(), bl_tspan, bl_tva, &bl_gmmu,
            &resolved_base, &resolved_sz, &resolved_tbl_sz);

        // Populate TIC slot 37 (4x4 RGBA8 block-linear 2D texture) & TSC slot 11 (linear sampler).
        std::memset(bl_fm.data() + kTexDataGva, 0x7Fu, 512u);
        uint32_t tic37[8]{};
        tic37[0] = 0x08u | (2u << 7) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28); // RGBA8 UNORM, RGBA swiz
        tic37[1] = static_cast<uint32_t>(kTexDataGva);
        tic37[2] = static_cast<uint32_t>((kTexDataGva >> 32) & 0xFFFFu) | (3u << 21); // hdr_ver=3 (block-linear)
        tic37[3] = 0u; // bh_gobs=1, max_mip=0
        tic37[4] = (4u - 1u) | (1u << 23); // width=4, tex_type=1 (2D)
        tic37[5] = (4u - 1u); // height=4, depth=1
        std::memcpy(bl_fm.data() + kTicPoolGva + 37u * 32u, tic37, 32u);
        uint32_t tsc11[8]{};
        tsc11[0] = 0x2u | (0x2u << 3) | (0x2u << 6); // clamp-to-edge
        tsc11[1] = (2u << 0) | (2u << 4) | (2u << 6); // linear mag/min/mip
        std::memcpy(bl_fm.data() + kTscPoolGva + 11u * 32u, tsc11, 32u);

        struct BlUploadCtx {
            gpu::VkContext* vk = nullptr;
            VkCommandPool pool = VK_NULL_HANDLE;
            VkCommandBuffer cb = VK_NULL_HANDLE;
            VkFence fence = VK_NULL_HANDLE;
            bool open = false;
        } bl_up{&vk};
        {
            VkCommandPoolCreateInfo pci{};
            pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pci.queueFamilyIndex = vk.graphics_queue_family;
            pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            vk.CreateCommandPool(vk.device, &pci, nullptr, &bl_up.pool);
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = bl_up.pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1u;
            vk.AllocateCommandBuffers(vk.device, &cbai, &bl_up.cb);
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vk.CreateFence(vk.device, &fci, nullptr, &bl_up.fence);
        }
        auto bl_ensure_cb = [](void* u) -> VkCommandBuffer {
            auto* c = static_cast<BlUploadCtx*>(u);
            if (!c->open) {
                c->vk->BeginOneShot(c->pool, c->cb);
                c->open = true;
            }
            return c->cb;
        };
        auto bl_flush_cb = [](void* u) {
            auto* c = static_cast<BlUploadCtx*>(u);
            if (!c->open) return;
            c->vk->EndCommandBuffer(c->cb);
            c->vk->ResetFence(c->fence);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1u;
            si.pCommandBuffers = &c->cb;
            c->vk->QueueSubmit(c->vk->graphics_queue, 1u, &si, c->fence);
            c->vk->WaitFence(c->fence);
            c->open = false;
        };
        gpu::BindlessDemand demand;
        auto sync = [&](uint64_t frame, const gpu::BindlessDemand* wanted) {
            rec.TestSyncBindlessTicTscHeap(kTicPoolGva, kTscPoolGva, bl_fm.data(), bl_tspan, bl_tva,
                                          &bl_gmmu, bl_ensure_cb, bl_flush_cb, &bl_up, frame, wanted);
            bl_flush_cb(&bl_up);
            return rec.TestBindlessTicActive(37);
        };
        demand.Begin();
        const bool absent = !sync(1, &demand);
        const uint32_t handle = 37u | (11u << 20);
        demand.Include(reinterpret_cast<const uint8_t*>(&handle), sizeof(handle));
        const bool appeared = sync(2, &demand);
        demand.Begin();
        const bool retired = !sync(3, &demand);
        const bool restored = sync(4, nullptr);
        const bool heap_ok = absent && appeared && retired && restored && rec.TestBindlessHeapReady() &&
                             rec.TestEmptySetDsl() != VK_NULL_HANDLE &&
                             rec.TestBindlessHeapDsl() != VK_NULL_HANDLE;
        vk.DestroyFence(vk.device, bl_up.fence, nullptr);
        vk.DestroyCommandPool(vk.device, bl_up.pool, nullptr);

        if (!tbl_ok || resolved_base != kMatBase || resolved_sz != 0x2000u ||
            resolved_tbl_sz < 0x10000u || !heap_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: Pillar1/2 bindless tbl_ok=%d base=0x%llx sz=0x%x tbl_sz=0x%x heap_ok=%d\n",
                         tbl_ok ? 1 : 0, (unsigned long long)resolved_base, resolved_sz, resolved_tbl_sz, heap_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: Pillar 1 bindless cbuf table + Pillar 2 set2 TIC/TSC heap PASS\n");
        }
    }

    // Sub-test 8: VolSlot TIC mip-range view clamping (5-mip cubemap TIC on 8-mip allocation)
    // under Khronos validation so explicit-LOD sampling clamps to populated guest mips.
    {
        VkImageView full_v = VK_NULL_HANDLE, sub_v = VK_NULL_HANDLE;
        const bool mip_ok = rec.TestVolCubeMipSubrangeView(0x8151530000ull, 8u, 0u, 5u, &full_v, &sub_v);
        if (!mip_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: VolSlot TIC mip-range clamping full=0x%llx sub=0x%llx\n",
                         (unsigned long long)full_v, (unsigned long long)sub_v);
            ++errs;
        } else {
            std::printf("vk-self-test: VolSlot TIC mip-range cubemap view clamping PASS\n");
        }
    }

    // Sub-test 9: Live cbuf range guard (1.8 GiB out-of-range
    // rejection) + PipelineCache SPIR-V hash & 1x/2x/4x MSAA key isolation.
    {
        const bool cbuf_null_ok = (rec.TryMapCbufHostPtr(0ull, 0u, 8u) == nullptr);
        const bool cbuf_oob_ok = (rec.TryMapCbufHostPtr(0xFFFFFFFF00000000ull, 0u, 8u) == nullptr) &&
                                 (rec.TryMapCbufHostPtr(0x100000000ull, 1876u << 20, 8u) == nullptr);
        const bool ssbo_oob_ok = !rec.IsValidSsboHostRange(0xFFFFFFFF00000000ull, 64ull);
        shader::PipelineCache key_cache{};
        shader::Switch2GraphicsSpirvPair p_a{};
        p_a.vs_spirv = {0x07230203u, 0x00010500u, 0u, 10u, 0u, 0xAAAAAAAAu};
        p_a.fs_spirv = {0x07230203u, 0x00010500u, 0u, 10u, 0u, 0x11111111u};
        shader::Switch2GraphicsSpirvPair p_b = p_a;
        p_b.fs_spirv.back() = 0x22222222u;
        const uint64_t k_a1 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 1u);
        const uint64_t k_b1 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_b, 1u);
        const uint64_t k_a2 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 2u);
        const uint64_t k_a4 = key_cache.TestComputeSwitch2Key(0x20000000ull, 0x20001000ull, p_a, 4u);
        const bool key_ok = (k_a1 != k_b1) && (k_a1 != k_a2) && (k_a2 != k_a4) && (k_a1 != k_a4);
        if (!cbuf_null_ok || !cbuf_oob_ok || !ssbo_oob_ok || !key_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: oracle15 guards null=%d oob=%d ssbo=%d key=%d\n",
                         cbuf_null_ok ? 1 : 0, cbuf_oob_ok ? 1 : 0, ssbo_oob_ok ? 1 : 0, key_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: cbuf range guards + SPIR-V/MSAA key isolation PASS\n");
        }
    }

    // Frame M1: Giant-pass (>5,000 draws) PS5 RADV command-stream splitting
    // M1a: Single pass with 5,120 draws WITH occlusion queries both in an earlier pass (frame-wide
    //      has_occ_spans=true) AND spanning split boundaries inside the giant pass itself.
    // M1b: Single 4x MSAA pass with 5,120 draws WITH an inline resolve attachment
    //      (VK_RESOLVE_MODE_AVERAGE_BIT + VK_ATTACHMENT_STORE_OP_DONT_CARE) verifying that
    //      intermediate splits suppress resolve + preserve MSAA samples and resolve runs once at the end.
    {
        auto compile_m1_pipe = [&](uint64_t vs_va, uint64_t fs_va, uint8_t msaa_n) -> uint32_t {
            shader::Switch2GraphicsSpirvPair mpair{};
            mpair.ok = true;
            mpair.frag_color_mask = 0xFu;
            mpair.vs_cbuf_mask = 1u;
            mpair.vs_cbuf_sizes[0] = 256u;
            mpair.vs_spirv.assign(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
            mpair.fs_spirv.assign(std::begin(gpu::kTestFragSpv), std::end(gpu::kTestFragSpv));
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 1u;
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            mpair.bindings.push_back(ubo);
            shader::PipelineCache::PendingAcoJob mjob{};
            shader::CompiledPipeline mmeta{};
            const VkFormat mfmt = VK_FORMAT_R8G8B8A8_UNORM;
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(mpair), nullptr, nullptr,
                    4u, 0u, mfmt, 1u, 0u, 0xFFFFFFFFu, &mfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &mmeta, &mjob, 0ull, 0ull, 0u, 0u, msaa_n)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(mmeta), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            mjob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(mjob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        constexpr uint32_t kM1W = 64u;
        constexpr uint32_t kM1H = 64u;
        constexpr uint32_t kM1Draws = 5120u;
        constexpr uint64_t kM1Vs1x = 0x48000ull;
        constexpr uint64_t kM1Fs1x = 0x48100ull;
        constexpr uint64_t kM1Vs4x = 0x48200ull;
        constexpr uint64_t kM1Fs4x = 0x48300ull;
        constexpr uint64_t kM1UboBlueVa   = 0x4E00000ull;
        constexpr uint64_t kM1UboTinyVa   = 0x4E00100ull;
        constexpr uint64_t kM1UboYellowVa = 0x4E00200ull;
        constexpr uint64_t kM1UboGreenVa  = 0x4E00300ull;
        constexpr uint64_t kM1aOccRtVa    = 0x4E10000ull;
        constexpr uint64_t kM1aMainRtVa   = 0x4E20000ull;
        constexpr uint64_t kM1aRbVa       = 0x4E30000ull;
        constexpr uint64_t kM1aOcc0Va     = 0x4E40000ull;
        constexpr uint64_t kM1aOcc1Va     = 0x4E40100ull;
        constexpr uint64_t kM1bMsaaRtVa   = 0x4E50000ull;

        const float ubo_blue[8]   = {-0.50f,  0.00f, 0.80f, 0.80f, 0.0f, 0.0f, 1.0f, 1.0f};
        const float ubo_tiny[8]   = {-0.92f, -0.92f, 0.04f, 0.04f, 0.2f, 0.2f, 0.2f, 1.0f};
        const float ubo_yellow[8] = { 0.00f,  0.65f, 0.40f, 0.40f, 1.0f, 1.0f, 0.0f, 1.0f};
        const float ubo_green[8]  = { 0.50f,  0.00f, 0.80f, 0.80f, 0.0f, 1.0f, 0.0f, 1.0f};
        std::memcpy(fastmem + kM1UboBlueVa,   ubo_blue,   sizeof(ubo_blue));
        std::memcpy(fastmem + kM1UboTinyVa,   ubo_tiny,   sizeof(ubo_tiny));
        std::memcpy(fastmem + kM1UboYellowVa, ubo_yellow, sizeof(ubo_yellow));
        std::memcpy(fastmem + kM1UboGreenVa,  ubo_green,  sizeof(ubo_green));

        struct alignas(64) SingleUboBlock {
            uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                std::memset(mem, 0, sizeof(mem));
                auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                b->guest_mask[0] = 1u;
                b->present_mask[0] = 1u;
                b->owner_draw = owner_draw;
                b->stage_off[0] = 0u;
                b->stage_off[1] = 1u;
                b->stage_off[2] = 1u;
                b->count = 1u;
                b->Entry(0u, 0u) = {gva, 0ull, 256u, 0u, 0u, 0u, 0u};
                return b;
            }
        };

        gpu::DrawRenderState m1_state{};
        m1_state.vp_w = static_cast<float>(kM1W);
        m1_state.vp_h = static_cast<float>(kM1H);
        m1_state.vp_max_z = 1.0f;
        m1_state.has_viewport = true;
        m1_state.sc_w = kM1W;
        m1_state.sc_h = kM1H;
        m1_state.has_scissor = true;
        m1_state.color_mask_packed = 0xFFFFFFFFu;

        // ---- Frame M1a: 5,120 draws in a single pass + occlusion queries (other pass & cross-split) ----
        const uint32_t m1a_pid = compile_m1_pipe(kM1Vs1x, kM1Fs1x, 1u);
        if (m1a_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame M1a 1x pipeline creation failed\n");
            ++errs;
        } else {
            std::memset(fastmem + kM1aRbVa, 0xCC, kM1W * kM1H * 4u);
            std::memset(fastmem + kM1aOcc0Va, 0xAA, 32u);
            std::memset(fastmem + kM1aOcc1Va, 0xAA, 32u);
            rec.BeginFrameSlot(1u);

            std::vector<gpu::PassBatch> m1a_passes(2);
            // Pass 0: small pass with 1 draw under occlusion query 0
            m1a_passes[0].pass_index = 0u;
            m1a_passes[0].rt_va = kM1aOccRtVa;
            m1a_passes[0].rt_vas[0] = kM1aOccRtVa;
            m1a_passes[0].rt_count = 1u;
            m1a_passes[0].width = kM1W;
            m1a_passes[0].height = kM1H;
            m1a_passes[0].rt0_fmt = 0xD5u;
            m1a_passes[0].rt_fmts[0] = 0xD5u;
            m1a_passes[0].clear_on_load = true;
            m1a_passes[0].rt_clear_mask = 1u;
            m1a_passes[0].clear_color[3] = 1.0f;
            m1a_passes[0].rt_clear_colors[0][3] = 1.0f;
            m1a_passes[0].first_draw = 0u;
            m1a_passes[0].draw_count = 1u;

            // Pass 1: giant single pass with 5,120 draws (spanning 5 split render segments)
            m1a_passes[1].pass_index = 1u;
            m1a_passes[1].rt_va = kM1aMainRtVa;
            m1a_passes[1].rt_vas[0] = kM1aMainRtVa;
            m1a_passes[1].rt_count = 1u;
            m1a_passes[1].width = kM1W;
            m1a_passes[1].height = kM1H;
            m1a_passes[1].rt0_fmt = 0xD5u;
            m1a_passes[1].rt_fmts[0] = 0xD5u;
            m1a_passes[1].clear_on_load = true;
            m1a_passes[1].rt_clear_mask = 1u;
            m1a_passes[1].clear_color[0] = 0.1f; m1a_passes[1].clear_color[1] = 0.1f;
            m1a_passes[1].clear_color[2] = 0.1f; m1a_passes[1].clear_color[3] = 1.0f;
            std::memcpy(m1a_passes[1].rt_clear_colors[0], m1a_passes[1].clear_color, 16u);
            m1a_passes[1].first_draw = 1u;
            m1a_passes[1].draw_count = kM1Draws;

            SingleUboBlock blk_p0, blk_blue, blk_tiny, blk_yellow, blk_green;
            auto* cb_p0     = blk_p0.Init(kM1UboBlueVa, 0u);
            auto* cb_blue   = blk_blue.Init(kM1UboBlueVa, 1u);
            auto* cb_tiny   = blk_tiny.Init(kM1UboTinyVa, 2u);
            auto* cb_yellow = blk_yellow.Init(kM1UboYellowVa, 1u + 1500u);
            auto* cb_green  = blk_green.Init(kM1UboGreenVa, 1u + kM1Draws - 1u);

            const uint32_t total_m1a_draws = 1u + kM1Draws;
            std::vector<gpu::DrawPacket> m1a_draws(total_m1a_draws);
            std::vector<gpu::DrawResources> m1a_res(total_m1a_draws);
            for (uint32_t di = 0u; di < total_m1a_draws; ++di) {
                std::memset(static_cast<void*>(&m1a_res[di]), 0, sizeof(gpu::DrawResources));
                m1a_draws[di].pass_index = (di == 0u) ? 0u : 1u;
                m1a_draws[di].pipeline_id = m1a_pid;
                m1a_draws[di].vertex_count = 3u;
                m1a_draws[di].instance_count = 1u;
                m1a_draws[di].topology = 4u;
                m1a_draws[di].vs_gpu_va = kM1Vs1x;
                m1a_draws[di].fs_gpu_va = kM1Fs1x;
                m1a_res[di].state = &m1_state;
                if (di == 0u) m1a_res[di].cbufs = cb_p0;
                else if (di == 1u) m1a_res[di].cbufs = cb_blue;
                else if (di == 1u + 1500u) m1a_res[di].cbufs = cb_yellow;
                else if (di == total_m1a_draws - 1u) m1a_res[di].cbufs = cb_green;
                else m1a_res[di].cbufs = cb_tiny;
            }

            std::vector<gpu::OccSpan> m1a_spans = {
                {0u, 1u},              // Pass 0 query
                {1u + 1000u, 2000u},   // Giant Pass 1 query spanning across split render segments!
            };
            std::vector<gpu::OcclusionQueryOp> m1a_queries = {
                {0u, 1u, kM1aOcc0Va, true},
                {1u, 1u, kM1aOcc1Va, true},
            };
            const gpu::OccQueryFrame m1a_occ{&m1a_spans, &m1a_queries};

            std::vector<gpu::GpuCopyPacket> m1a_copies(1);
            m1a_copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            m1a_copies[0].before_pass_index = 2u;
            m1a_copies[0].dst_linear = 1u;
            m1a_copies[0].src_rt_fmt = 0xD5u;
            m1a_copies[0].src_va = kM1aMainRtVa;
            m1a_copies[0].dst_va = kM1aRbVa;
            m1a_copies[0].src_w = kM1W; m1a_copies[0].src_h = kM1H;
            m1a_copies[0].dst_w = kM1W; m1a_copies[0].dst_h = kM1H;
            m1a_copies[0].sx1 = static_cast<int32_t>(kM1W); m1a_copies[0].sy1 = static_cast<int32_t>(kM1H);
            m1a_copies[0].dx1 = static_cast<int32_t>(kM1W); m1a_copies[0].dy1 = static_cast<int32_t>(kM1H);
            m1a_copies[0].dst_pitch = kM1W * 4u;
            m1a_copies[0].bpp = 4u;

            rec.ResolveDrawTextures(fastmem, m1a_passes, m1a_draws, m1a_res, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &m1a_copies);
            const auto ft_m1a = rec.RenderFrameParallel(m1a_passes, m1a_draws, 4u, nullptr, false,
                                                        &m1a_res, nullptr, &m1a_copies, nullptr, &m1a_occ);
            const uint32_t m1a_splits = rec.LastFrameRenderSplits();
            rec.CompleteSlotFence(1u);
            rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 777777ull, false);
            uint64_t q0[2]{}, q1[2]{};
            std::memcpy(q0, fastmem + kM1aOcc0Va, sizeof(q0));
            std::memcpy(q1, fastmem + kM1aOcc1Va, sizeof(q1));
            uint32_t px_l = 0u, px_r = 0u, px_bg = 0u;
            std::memcpy(&px_l,  fastmem + kM1aRbVa + (35u * kM1W + 16u) * 4u, 4u);
            std::memcpy(&px_r,  fastmem + kM1aRbVa + (35u * kM1W + 48u) * 4u, 4u);
            std::memcpy(&px_bg, fastmem + kM1aRbVa + (4u  * kM1W + 32u) * 4u, 4u);
            uint8_t rl, gl, bl, rr, gr, br, rbg, gbg, bbg;
            unpack_rgb(px_l, rl, gl, bl);
            unpack_rgb(px_r, rr, gr, br);
            unpack_rgb(px_bg, rbg, gbg, bbg);
            if (!ft_m1a.ok || m1a_splits < 4u || q0[0] == 0ull || q1[0] == 0ull ||
                q0[1] != 777777ull || q1[1] != 777777ull ||
                rl > 4u || gl > 4u || bl < 250u ||
                rr > 4u || gr < 250u || br > 4u ||
                rbg < 20u || rbg > 32u || gbg < 20u || gbg > 32u || bbg < 20u || bbg > 32u) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: Frame M1a giant-pass+occ ok=%d splits=%u q0=%llu q1=%llu "
                             "L=(%u,%u,%u) R=(%u,%u,%u) BG=(%u,%u,%u)\n",
                             ft_m1a.ok ? 1 : 0, m1a_splits,
                             static_cast<unsigned long long>(q0[0]), static_cast<unsigned long long>(q1[0]),
                             rl, gl, bl, rr, gr, br, rbg, gbg, bbg);
                ++errs;
            } else {
                std::printf("vk-self-test: Frame M1a giant-pass (5120 draws, %u splits) + cross-split occ (q0=%llu q1=%llu) PASS\n",
                            m1a_splits, static_cast<unsigned long long>(q0[0]), static_cast<unsigned long long>(q1[0]));
            }
        }

        // ---- Frame M1b: 5,120 draws in a single 4x MSAA pass with inline VK_RESOLVE_MODE_AVERAGE_BIT ----
        const uint32_t m1b_pid = compile_m1_pipe(kM1Vs4x, kM1Fs4x, 4u);
        if (m1b_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame M1b 4x MSAA pipeline creation failed\n");
            ++errs;
        } else {
            VkImage res_img = VK_NULL_HANDLE;
            VkDeviceMemory res_mem = VK_NULL_HANDLE;
            VkImageView res_view = VK_NULL_HANDLE;
            VkCommandPool m1_pool = VK_NULL_HANDLE;
            VkCommandBuffer m1_cb = VK_NULL_HANDLE;
            gpu::DeviceBumpBuffer m1_rb;
            bool m1b_setup_ok = false;

            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = VK_FORMAT_R8G8B8A8_UNORM;
            ici.extent = {kM1W, kM1H, 1u};
            ici.mipLevels = 1u;
            ici.arrayLayers = 1u;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vk.CreateImage(vk.device, &ici, nullptr, &res_img) == VK_SUCCESS) {
                VkMemoryRequirements mr{};
                vk.GetImageMemoryRequirements(vk.device, res_img, &mr);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                                         vk.FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                if (vk.AllocateMemory(vk.device, &mai, nullptr, &res_mem) == VK_SUCCESS &&
                    vk.BindImageMemory(vk.device, res_img, res_mem, 0) == VK_SUCCESS) {
                    VkImageViewCreateInfo ivci{};
                    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    ivci.image = res_img;
                    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
                    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, vk.graphics_queue_family};
                    if (vk.CreateImageView(vk.device, &ivci, nullptr, &res_view) == VK_SUCCESS &&
                        vk.CreateCommandPool(vk.device, &pci, nullptr, &m1_pool) == VK_SUCCESS &&
                        m1_rb.Init(&vk, kM1W * kM1H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                                        m1_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
                        if (vk.AllocateCommandBuffers(vk.device, &cai, &m1_cb) == VK_SUCCESS) {
                            m1b_setup_ok = true;
                        }
                    }
                }
            }
            if (!m1b_setup_ok) {
                std::fprintf(stderr, "vk-self-test FAIL: Frame M1b resolve image setup failed\n");
                ++errs;
            } else {
                // Transition 1x resolve target UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL before rendering
                VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                vk.BeginCommandBuffer(m1_cb, &cbi);
                VkImageMemoryBarrier to_col{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                            0u, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                            res_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
                vk.CmdPipelineBarrier(m1_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      0u, 0u, nullptr, 0u, nullptr, 1u, &to_col);
                vk.EndCommandBuffer(m1_cb);
                VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &m1_cb, 0u, nullptr};
                vk.QueueSubmit(vk.graphics_queue, 1u, &si0, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);
                vk.ResetCommandPool(vk.device, m1_pool, 0u);

                rec.BeginFrameSlot(0u);
                std::vector<gpu::PassBatch> m1b_passes(1);
                m1b_passes[0].pass_index = 0u;
                m1b_passes[0].rt_va = kM1bMsaaRtVa;
                m1b_passes[0].rt_vas[0] = kM1bMsaaRtVa;
                m1b_passes[0].rt_count = 1u;
                m1b_passes[0].width = kM1W;
                m1b_passes[0].height = kM1H;
                m1b_passes[0].rt0_fmt = 0xD5u;
                m1b_passes[0].rt_fmts[0] = 0xD5u;
                m1b_passes[0].msaa_samples = 4u;
                m1b_passes[0].clear_on_load = true;
                m1b_passes[0].rt_clear_mask = 1u;
                m1b_passes[0].clear_color[0] = 0.1f; m1b_passes[0].clear_color[1] = 0.1f;
                m1b_passes[0].clear_color[2] = 0.1f; m1b_passes[0].clear_color[3] = 1.0f;
                std::memcpy(m1b_passes[0].rt_clear_colors[0], m1b_passes[0].clear_color, 16u);
                m1b_passes[0].first_draw = 0u;
                m1b_passes[0].draw_count = kM1Draws;

                SingleUboBlock blk_b, blk_t, blk_g;
                auto* cb_b = blk_b.Init(kM1UboBlueVa, 0u);
                auto* cb_t = blk_t.Init(kM1UboTinyVa, 1u);
                auto* cb_g = blk_g.Init(kM1UboGreenVa, kM1Draws - 1u);

                std::vector<gpu::DrawPacket> m1b_draws(kM1Draws);
                std::vector<gpu::DrawResources> m1b_res(kM1Draws);
                for (uint32_t di = 0u; di < kM1Draws; ++di) {
                    std::memset(static_cast<void*>(&m1b_res[di]), 0, sizeof(gpu::DrawResources));
                    m1b_draws[di].pass_index = 0u;
                    m1b_draws[di].pipeline_id = m1b_pid;
                    m1b_draws[di].vertex_count = 3u;
                    m1b_draws[di].instance_count = 1u;
                    m1b_draws[di].topology = 4u;
                    m1b_draws[di].vs_gpu_va = kM1Vs4x;
                    m1b_draws[di].fs_gpu_va = kM1Fs4x;
                    m1b_res[di].state = &m1_state;
                    if (di == 0u) m1b_res[di].cbufs = cb_b;
                    else if (di == kM1Draws - 1u) m1b_res[di].cbufs = cb_g;
                    else m1b_res[di].cbufs = cb_t;
                }

                rec.ResolveDrawTextures(fastmem, m1b_passes, m1b_draws, m1b_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, nullptr);
                // Attach 1x inline MSAA resolve with STORE_OP_DONT_CARE on the 4x MSAA target so any
                // broken intermediate storeOp or premature resolve loses segment 0's blue triangle!
                rec.test_inline_resolve_ = {0u, res_view, VK_RESOLVE_MODE_AVERAGE_BIT,
                                            VK_ATTACHMENT_STORE_OP_DONT_CARE};
                const auto ft_m1b = rec.RenderFrameParallel(m1b_passes, m1b_draws, 4u, nullptr, false,
                                                            &m1b_res, nullptr, nullptr, nullptr, nullptr);
                rec.test_inline_resolve_ = {};
                const uint32_t m1b_splits = rec.LastFrameRenderSplits();
                rec.CompleteSlotFence(0u);

                // Read back the 1x resolved image
                vk.BeginCommandBuffer(m1_cb, &cbi);
                VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                            res_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u}};
                vk.CmdPipelineBarrier(m1_cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      0u, 0u, nullptr, 0u, nullptr, 1u, &to_src);
                VkBufferImageCopy bic{};
                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                bic.imageExtent = {kM1W, kM1H, 1u};
                vk.CmdCopyImageToBuffer(m1_cb, res_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        m1_rb.Handle(), 1u, &bic);
                vk.EndCommandBuffer(m1_cb);
                vk.QueueSubmit(vk.graphics_queue, 1u, &si0, VK_NULL_HANDLE);
                vk.DeviceWaitIdle(vk.device);

                const auto* rpx = reinterpret_cast<const uint32_t*>(m1_rb.MappedBase());
                uint8_t rl, gl, bl, rr, gr, br, rbg, gbg, bbg;
                unpack_rgb(rpx[35u * kM1W + 16u], rl, gl, bl);
                unpack_rgb(rpx[35u * kM1W + 48u], rr, gr, br);
                unpack_rgb(rpx[4u  * kM1W + 32u], rbg, gbg, bbg);
                if (!ft_m1b.ok || m1b_splits < 4u ||
                    rl > 4u || gl > 4u || bl < 250u ||
                    rr > 4u || gr < 250u || br > 4u ||
                    rbg < 20u || rbg > 32u || gbg < 20u || gbg > 32u || bbg < 20u || bbg > 32u) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame M1b 4xMSAA+inline-resolve ok=%d splits=%u "
                                 "L=(%u,%u,%u) R=(%u,%u,%u) BG=(%u,%u,%u)\n",
                                 ft_m1b.ok ? 1 : 0, m1b_splits,
                                 rl, gl, bl, rr, gr, br, rbg, gbg, bbg);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame M1b giant-pass 4x MSAA (5120 draws, %u splits) + deferred inline resolve PASS\n",
                                m1b_splits);
                }
            }
            vk.DeviceWaitIdle(vk.device);
            m1_rb.Shutdown();
            if (m1_pool) vk.DestroyCommandPool(vk.device, m1_pool, nullptr);
            if (res_view) vk.DestroyImageView(vk.device, res_view, nullptr);
            if (res_img) vk.DestroyImage(vk.device, res_img, nullptr);
            if (res_mem) vk.FreeMemory(vk.device, res_mem, nullptr);
        }
    }

    // Frame N1: Cubemap pyramid on reusable scratch VA + in-place cubemap mip-feedback
    // Part 1: Render 64x64x6 -> 32x32x6 -> 16x16x6 -> 8x8x6 (1-mip packed strides 0x4000/0x1000/0x400/0x200)
    //         all reusing the SAME scratch VA A (sampling the prior size at A), copy all 4 mips into a 4-mip
    //         destination cubemap B (64x64x6, stride 0x6000), sample B at Lod=3.0, and assert exact RGB.
    // Part 2: In-place cubemap mip-feedback on B (downsample mip 0 -> mip 1 and mip 2 -> mip 3 while sampling B
    //         via samplerCube + textureLod), asserting exact RGB and 0 Khronos VUID errors.
    {
        static constexpr uint32_t kN1VertSpv[284] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000021u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
            0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
            0x0000001fu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001fu, 0x00000000u,
            0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001fu, 0x00000001u, 0x505f6c67u, 0x746e696fu,
            0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001fu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
            0x0065636eu, 0x00070006u, 0x0000001fu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
            0x00030005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u,
            0x0000001fu, 0x00000002u, 0x00050048u, 0x0000001fu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
            0x0000001fu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001fu, 0x00000002u, 0x0000000bu,
            0x00000003u, 0x00050048u, 0x0000001fu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00020013u, 0x00000002u,
            0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x0000000au,
            0x00000010u, 0x00000004u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000002u, 0x00040017u, 0x0000001bu,
            0x00000006u, 0x00000004u, 0x00040015u, 0x0000001cu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001cu,
            0x0000001du, 0x00000001u, 0x0004001cu, 0x0000001eu, 0x00000006u, 0x0000001du, 0x0006001eu, 0x0000001fu,
            0x0000001bu, 0x00000006u, 0x0000001eu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x00000003u, 0x0000001fu,
            0x0004003bu, 0x00000020u, 0x00000021u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000022u, 0x00000000u,
            0x0004002bu, 0x00000006u, 0x00000024u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000025u, 0x3f800000u,
            0x00040020u, 0x00000029u, 0x00000003u, 0x0000001bu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu, 0x0000000du, 0x0000000eu,
            0x00050084u, 0x0000000au, 0x00000011u, 0x0000000fu, 0x00000010u, 0x00050082u, 0x0000000au, 0x00000012u,
            0x00000011u, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000013u, 0x00000012u, 0x0004003du, 0x0000000au,
            0x00000014u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000016u, 0x00000014u, 0x00000015u, 0x00050084u,
            0x0000000au, 0x00000017u, 0x00000016u, 0x00000015u, 0x00050082u, 0x0000000au, 0x00000018u, 0x00000017u,
            0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000019u, 0x00000018u, 0x00050050u, 0x00000007u, 0x0000001au,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000009u, 0x0000001au, 0x0004003du, 0x00000007u, 0x00000023u,
            0x00000009u, 0x00050051u, 0x00000006u, 0x00000026u, 0x00000023u, 0x00000000u, 0x00050051u, 0x00000006u,
            0x00000027u, 0x00000023u, 0x00000001u, 0x00070050u, 0x0000001bu, 0x00000028u, 0x00000026u, 0x00000027u,
            0x00000024u, 0x00000025u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000021u, 0x00000022u, 0x0003003eu,
            0x0000002au, 0x00000028u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kN1CubeFragSpv[317] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000014u, 0x00000022u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00000063u, 0x00040005u, 0x0000000du, 0x75635f75u,
            0x00006562u, 0x00050005u, 0x00000012u, 0x65627543u, 0x61726150u, 0x0000736du, 0x00050006u, 0x00000012u,
            0x00000000u, 0x5f726964u, 0x00646f6cu, 0x00060006u, 0x00000012u, 0x00000001u, 0x6c616373u, 0x69625f65u,
            0x00007361u, 0x00050006u, 0x00000012u, 0x00000002u, 0x646e6168u, 0x0073656cu, 0x00030005u, 0x00000014u,
            0x00000075u, 0x00040005u, 0x00000022u, 0x6f635f6fu, 0x00726f6cu, 0x00040047u, 0x0000000du, 0x00000021u,
            0x00000001u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000012u, 0x00000002u,
            0x00050048u, 0x00000012u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000012u, 0x00000001u,
            0x00000023u, 0x00000010u, 0x00050048u, 0x00000012u, 0x00000002u, 0x00000023u, 0x00000020u, 0x00040047u,
            0x00000014u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000022u, 0x00000000u, 0x00040047u,
            0x00000022u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
            0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000003u, 0x00040020u,
            0x00000008u, 0x00000007u, 0x00000007u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000003u, 0x00000000u,
            0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u,
            0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u,
            0x0000000fu, 0x00000006u, 0x00000004u, 0x00040015u, 0x00000010u, 0x00000020u, 0x00000000u, 0x00040017u,
            0x00000011u, 0x00000010u, 0x00000004u, 0x0005001eu, 0x00000012u, 0x0000000fu, 0x0000000fu, 0x00000011u,
            0x00040020u, 0x00000013u, 0x00000002u, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000002u,
            0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000015u, 0x00000016u, 0x00000000u,
            0x00040020u, 0x00000017u, 0x00000002u, 0x0000000fu, 0x0004002bu, 0x00000010u, 0x0000001bu, 0x00000003u,
            0x00040020u, 0x0000001cu, 0x00000002u, 0x00000006u, 0x00040020u, 0x00000021u, 0x00000003u, 0x0000000fu,
            0x0004003bu, 0x00000021u, 0x00000022u, 0x00000003u, 0x0004002bu, 0x00000015u, 0x00000024u, 0x00000001u,
            0x0004002bu, 0x00000006u, 0x00000029u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000bu, 0x0000000eu, 0x0000000du, 0x00050041u, 0x00000017u, 0x00000018u, 0x00000014u, 0x00000016u,
            0x0004003du, 0x0000000fu, 0x00000019u, 0x00000018u, 0x0008004fu, 0x00000007u, 0x0000001au, 0x00000019u,
            0x00000019u, 0x00000000u, 0x00000001u, 0x00000002u, 0x00060041u, 0x0000001cu, 0x0000001du, 0x00000014u,
            0x00000016u, 0x0000001bu, 0x0004003du, 0x00000006u, 0x0000001eu, 0x0000001du, 0x00070058u, 0x0000000fu,
            0x0000001fu, 0x0000000eu, 0x0000001au, 0x00000002u, 0x0000001eu, 0x0008004fu, 0x00000007u, 0x00000020u,
            0x0000001fu, 0x0000001fu, 0x00000000u, 0x00000001u, 0x00000002u, 0x0003003eu, 0x00000009u, 0x00000020u,
            0x0004003du, 0x00000007u, 0x00000023u, 0x00000009u, 0x00050041u, 0x00000017u, 0x00000025u, 0x00000014u,
            0x00000024u, 0x0004003du, 0x0000000fu, 0x00000026u, 0x00000025u, 0x0008004fu, 0x00000007u, 0x00000027u,
            0x00000026u, 0x00000026u, 0x00000000u, 0x00000001u, 0x00000002u, 0x00050085u, 0x00000007u, 0x00000028u,
            0x00000023u, 0x00000027u, 0x00050051u, 0x00000006u, 0x0000002au, 0x00000028u, 0x00000000u, 0x00050051u,
            0x00000006u, 0x0000002bu, 0x00000028u, 0x00000001u, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000028u,
            0x00000002u, 0x00070050u, 0x0000000fu, 0x0000002du, 0x0000002au, 0x0000002bu, 0x0000002cu, 0x00000029u,
            0x0003003eu, 0x00000022u, 0x0000002du, 0x000100fdu, 0x00010038u,
        };

        auto compile_n1_pipe = [&](uint64_t vs_va, uint64_t fs_va, VkFormat color_fmt) -> uint32_t {
            shader::Switch2GraphicsSpirvPair npair{};
            npair.ok = true;
            npair.frag_color_mask = 0xFu;
            npair.fs_cbuf_mask = 1u;
            npair.fs_cbuf_sizes[0] = 256u;
            npair.vs_spirv.assign(std::begin(kN1VertSpv), std::end(kN1VertSpv));
            npair.fs_spirv.assign(std::begin(kN1CubeFragSpv), std::end(kN1CubeFragSpv));
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 2u; // FS
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            npair.bindings.push_back(ubo);
            shader::DescriptorBindingSpec samp{};
            samp.binding = 1u;
            samp.type = 2u; // SampledImage
            samp.stage_mask = 2u; // FS
            samp.cbuf_index = 0u;
            samp.cbuf_offset = 0x20u;
            samp.count = 1u;
            samp.tex_type = 4u; // Cube
            npair.bindings.push_back(samp);
            shader::PipelineCache::PendingAcoJob njob{};
            shader::CompiledPipeline nmeta{};
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(npair), nullptr, nullptr,
                    4u, 0u, color_fmt, 1u, 0u, 0xFFFFFFFFu, &color_fmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &nmeta, &njob, 0ull, 0ull, 0u, 0u, 1u)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(nmeta), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            njob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(njob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        constexpr uint64_t kN1VsCube  = 0x49000ull;
        constexpr uint64_t kN1FsCube  = 0x49100ull;
        constexpr uint64_t kN1VsOut   = 0x49200ull;
        constexpr uint64_t kN1FsOut   = 0x49300ull;
        constexpr uint64_t kN1TicPool = 0x4F00000ull;
        constexpr uint64_t kN1TscPool = 0x4F01000ull;
        constexpr uint64_t kN1UboPool = 0x4F02000ull;
        constexpr uint64_t kN1Scratch = 0x4F10000ull; // 64x64x6 (0x18000), reused by 32/16/8
        constexpr uint64_t kN1DestB   = 0x4F30000ull; // 64x64x6 4-mip (stride 0x6000, total 0x24000)
        constexpr uint64_t kN1Out1Va  = 0x4F60000ull;
        constexpr uint64_t kN1Rb1Va   = 0x4F61000ull;
        constexpr uint64_t kN1Out2Va  = 0x4F62000ull;
        constexpr uint64_t kN1Rb2Va   = 0x4F63000ull;
        constexpr uint32_t kN1OutDim  = 16u;

        const uint32_t n1_cube_pid = compile_n1_pipe(kN1VsCube, kN1FsCube, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        const uint32_t n1_out_pid  = compile_n1_pipe(kN1VsOut,  kN1FsOut,  VK_FORMAT_R8G8B8A8_UNORM);
        if (n1_cube_pid == 0u || n1_out_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame N1 pipeline creation failed (cube=%u out=%u)\n",
                         n1_cube_pid, n1_out_pid);
            ++errs;
        } else {
            std::memset(fastmem + kN1TicPool, 0, 4096u);
            std::memset(fastmem + kN1TscPool, 0, 4096u);
            std::memset(fastmem + kN1UboPool, 0, 16384u);

            auto write_cube_tic = [&](uint32_t tic_idx, uint64_t gva, uint32_t dim, uint32_t nmips, uint32_t bh_log2) {
                uint32_t tic[8]{};
                // tic_fmt=0x21 (B10G11R11_UFLOAT), comp_type=7 (FLOAT), default swizzle R/G/B/A = 2/3/4/5
                tic[0] = 0x21u | (7u << 7) | (7u << 10) | (7u << 13) | (7u << 16) |
                         (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
                tic[1] = static_cast<uint32_t>(gva & 0xFFFFFFFFull);
                tic[2] = static_cast<uint32_t>((gva >> 32) & 0xFFFFu) | (3u << 21); // hdr_ver=3 (BlockLinear)
                tic[3] = ((bh_log2 & 7u) << 3) | (((nmips - 1u) & 0xFu) << 28);
                tic[4] = (dim - 1u) | (3u << 23); // tex_type=3 (Cube)
                tic[5] = (dim - 1u);              // depth=1
                tic[6] = 0u;
                tic[7] = ((nmips - 1u) & 0xFu) << 4; // min_mip=0, res_max_mip=nmips-1
                std::memcpy(fastmem + kN1TicPool + static_cast<uint64_t>(tic_idx) * 32ull, tic, sizeof(tic));
            };
            // TIC 1..4: 1-mip packed scratch cubemaps sharing VA kN1Scratch; TIC 5: 4-mip destination cubemap B
            write_cube_tic(1u, kN1Scratch, 64u, 1u, 3u); // bh=8, stride=0x4000
            write_cube_tic(2u, kN1Scratch, 32u, 1u, 2u); // bh=4, stride=0x1000
            write_cube_tic(3u, kN1Scratch, 16u, 1u, 1u); // bh=2, stride=0x400
            write_cube_tic(4u, kN1Scratch,  8u, 1u, 0u); // bh=1, stride=0x200
            write_cube_tic(5u, kN1DestB,   64u, 4u, 3u); // bh=8, 4-mip, stride=0x6000

            // TSC 1: CLAMP_TO_EDGE, LINEAR mag/min, NEAREST mipmap, maxLod=8.0
            uint32_t tsc1[8]{};
            tsc1[0] = 2u | (2u << 3) | (2u << 6);
            tsc1[1] = 2u | (2u << 4) | (2u << 6);
            tsc1[2] = (8u * 256u) << 12;
            std::memcpy(fastmem + kN1TscPool + 32ull, tsc1, sizeof(tsc1));

            struct alignas(64) FsUboBlock {
                uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
                gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                    std::memset(mem, 0, sizeof(mem));
                    auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                    b->guest_mask[1] = 1u;
                    b->present_mask[1] = 1u;
                    b->owner_draw = owner_draw;
                    b->stage_off[0] = 0u;
                    b->stage_off[1] = 0u;
                    b->stage_off[2] = 1u;
                    b->count = 1u;
                    b->Entry(1u, 0u) = {gva, 0ull, 256u, 1u, 0u, 0u, 0u};
                    return b;
                }
            };
            struct N1UboData {
                float dir[3];
                float lod;
                float scale[4];
                uint32_t handles[4];
            };
            static constexpr float kFaceDirs[6][3] = {
                { 1.0f,  0.0f,  0.0f}, // +X
                {-1.0f,  0.0f,  0.0f}, // -X
                { 0.0f,  1.0f,  0.0f}, // +Y
                { 0.0f, -1.0f,  0.0f}, // -Y
                { 0.0f,  0.0f,  1.0f}, // +Z
                { 0.0f,  0.0f, -1.0f}, // -Z
            };
            static constexpr float kFaceSeed[6][4] = {
                {0.80f, 0.40f, 0.20f, 1.0f},
                {0.20f, 0.80f, 0.40f, 1.0f},
                {0.20f, 0.20f, 0.80f, 1.0f},
                {0.80f, 0.80f, 0.20f, 1.0f},
                {0.80f, 0.20f, 0.80f, 1.0f},
                {0.20f, 0.80f, 0.80f, 1.0f},
            };
            auto make_state = [](uint32_t vx, uint32_t vy, uint32_t vw, uint32_t vh) {
                gpu::DrawRenderState st{};
                st.vp_x = static_cast<float>(vx);
                st.vp_y = static_cast<float>(vy);
                st.vp_w = static_cast<float>(vw);
                st.vp_h = static_cast<float>(vh);
                st.vp_max_z = 1.0f;
                st.has_viewport = true;
                st.sc_x = vx;
                st.sc_y = vy;
                st.sc_w = vw;
                st.sc_h = vh;
                st.has_scissor = true;
                st.color_mask_packed = 0xFFFFFFFFu;
                return st;
            };
            const gpu::DrawRenderState st_32 = make_state(0u, 0u, 32u, 32u);
            const gpu::DrawRenderState st_16 = make_state(0u, 0u, 16u, 16u);
            const gpu::DrawRenderState st_8  = make_state(0u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q0 = make_state(0u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q1 = make_state(8u, 0u,  8u,  8u);
            const gpu::DrawRenderState st_q2 = make_state(0u, 8u,  8u,  8u);
            const gpu::DrawRenderState st_q3 = make_state(8u, 8u,  8u,  8u);

            // ---- Part 1: Reusable scratch VA cubemap pyramid 64->32->16->8 copied into 4-mip dest B ----
            {
                std::memset(fastmem + kN1Rb1Va, 0xCC, kN1OutDim * kN1OutDim * 4u);
                rec.BeginFrameSlot(0u);
                std::vector<gpu::PassBatch> p1_passes(25);
                std::vector<gpu::DrawPacket> p1_draws;
                std::vector<gpu::DrawResources> p1_res;
                std::vector<FsUboBlock> p1_ubos(32);
                uint32_t ubo_alloc = 0u;
                auto add_p1_draw = [&](uint32_t pass_idx, uint32_t pid, uint64_t vs_va, uint64_t fs_va,
                                       const gpu::DrawRenderState* st, uint32_t tic_idx,
                                       const float dir[3], float lod, float sr, float sg, float sb) {
                    const uint32_t di = static_cast<uint32_t>(p1_draws.size());
                    const uint64_t uva = kN1UboPool + static_cast<uint64_t>(ubo_alloc) * 256ull;
                    N1UboData ud{{dir[0], dir[1], dir[2]}, lod, {sr, sg, sb, 1.0f}, {(1u << 20) | tic_idx, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    auto* cb = p1_ubos[ubo_alloc++].Init(uva, di);
                    gpu::DrawPacket dp{};
                    dp.pass_index = pass_idx;
                    dp.pipeline_id = pid;
                    dp.vertex_count = 3u;
                    dp.instance_count = 1u;
                    dp.topology = 4u;
                    dp.vs_gpu_va = vs_va;
                    dp.fs_gpu_va = fs_va;
                    gpu::DrawResources dr{};
                    std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
                    dr.state = st;
                    dr.cbufs = cb;
                    dr.tic_pool_va = kN1TicPool;
                    dr.tsc_pool_va = kN1TscPool;
                    p1_draws.push_back(dp);
                    p1_res.push_back(dr);
                };

                // Passes 0..5: 64x64x6 at kN1Scratch (stride 0x4000) cleared to 6 distinct colors
                for (uint32_t f = 0u; f < 6u; ++f) {
                    auto& pb = p1_passes[f];
                    pb.rt_va = kN1Scratch + static_cast<uint64_t>(f) * 0x4000ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 64u; pb.height = 64u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    std::memcpy(pb.clear_color, kFaceSeed[f], 16u);
                    std::memcpy(pb.rt_clear_colors[0], kFaceSeed[f], 16u);
                    pb.first_draw = 0u; pb.draw_count = 0u;
                }
                // Passes 6..11 (32x32 stride 0x1000), 12..17 (16x16 stride 0x400), 18..23 (8x8 stride 0x200)
                struct MipPassCfg {
                    uint32_t base_pass, dim, src_tic;
                    uint64_t stride;
                    const gpu::DrawRenderState* st;
                    float sr, sg, sb;
                };
                const MipPassCfg mcfgs[3] = {
                    { 6u, 32u, 1u, 0x1000ull, &st_32, 0.5f, 1.0f, 1.0f}, // R halved
                    {12u, 16u, 2u, 0x0400ull, &st_16, 1.0f, 0.5f, 1.0f}, // G halved
                    {18u,  8u, 3u, 0x0200ull, &st_8,  1.0f, 1.0f, 2.0f}, // B doubled
                };
                for (const auto& mc : mcfgs) {
                    for (uint32_t f = 0u; f < 6u; ++f) {
                        const uint32_t pi = mc.base_pass + f;
                        auto& pb = p1_passes[pi];
                        pb.rt_va = kN1Scratch + static_cast<uint64_t>(f) * mc.stride;
                        pb.rt_vas[0] = pb.rt_va;
                        pb.rt_count = 1u;
                        pb.width = mc.dim; pb.height = mc.dim;
                        pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                        pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                        pb.first_draw = static_cast<uint32_t>(p1_draws.size());
                        pb.draw_count = 1u;
                        add_p1_draw(pi, n1_cube_pid, kN1VsCube, kN1FsCube, mc.st, mc.src_tic,
                                    kFaceDirs[f], 0.0f, mc.sr, mc.sg, mc.sb);
                    }
                }
                // Pass 24: sample destination 4-mip cubemap B at Lod=3.0 (left=+X, right=-X)
                {
                    auto& pb = p1_passes[24];
                    pb.rt_va = kN1Out1Va; pb.rt_vas[0] = kN1Out1Va;
                    pb.rt_count = 1u;
                    pb.width = kN1OutDim; pb.height = kN1OutDim;
                    pb.rt0_fmt = 0xD5u; pb.rt_fmts[0] = 0xD5u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p1_draws.size());
                    pb.draw_count = 2u;
                    add_p1_draw(24u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q0, 5u, kFaceDirs[0], 3.0f, 1.0f, 1.0f, 1.0f);
                    add_p1_draw(24u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q1, 5u, kFaceDirs[1], 3.0f, 1.0f, 1.0f, 1.0f);
                }

                // 24 Fermi2D copies (6 faces x 4 mips) from scratch A -> 4-mip destination B + 1 readback
                std::vector<gpu::GpuCopyPacket> p1_copies;
                static constexpr uint32_t kMipDims[4]     = {64u, 32u, 16u, 8u};
                static constexpr uint64_t kSrcStrides[4]  = {0x4000ull, 0x1000ull, 0x0400ull, 0x0200ull};
                static constexpr uint64_t kDstMipOffs[4]  = {0x0000ull, 0x4000ull, 0x5000ull, 0x5400ull};
                static constexpr uint32_t kBeforePass[4]  = {6u, 12u, 18u, 24u};
                for (uint32_t m = 0u; m < 4u; ++m) {
                    for (uint32_t f = 0u; f < 6u; ++f) {
                        gpu::GpuCopyPacket gp{};
                        gp.kind = gpu::GpuCopyKind::Fermi2DBlit;
                        gp.before_pass_index = kBeforePass[m];
                        gp.src_rt_fmt = 0xE0u;
                        gp.dst_rt_fmt = 0xE0u;
                        gp.src_va = kN1Scratch + static_cast<uint64_t>(f) * kSrcStrides[m];
                        gp.dst_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + kDstMipOffs[m];
                        gp.src_w = kMipDims[m]; gp.src_h = kMipDims[m];
                        gp.dst_w = kMipDims[m]; gp.dst_h = kMipDims[m];
                        gp.sx1 = static_cast<int32_t>(kMipDims[m]); gp.sy1 = static_cast<int32_t>(kMipDims[m]);
                        gp.dx1 = static_cast<int32_t>(kMipDims[m]); gp.dy1 = static_cast<int32_t>(kMipDims[m]);
                        gp.bpp = 4u;
                        p1_copies.push_back(gp);
                    }
                }
                {
                    gpu::GpuCopyPacket rb{};
                    rb.kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    rb.before_pass_index = 25u;
                    rb.dst_linear = 1u;
                    rb.src_rt_fmt = 0xD5u;
                    rb.src_va = kN1Out1Va;
                    rb.dst_va = kN1Rb1Va;
                    rb.src_w = kN1OutDim; rb.src_h = kN1OutDim;
                    rb.dst_w = kN1OutDim; rb.dst_h = kN1OutDim;
                    rb.sx1 = static_cast<int32_t>(kN1OutDim); rb.sy1 = static_cast<int32_t>(kN1OutDim);
                    rb.dx1 = static_cast<int32_t>(kN1OutDim); rb.dy1 = static_cast<int32_t>(kN1OutDim);
                    rb.dst_pitch = kN1OutDim * 4u;
                    rb.bpp = 4u;
                    p1_copies.push_back(rb);
                }

                rec.ResolveDrawTextures(fastmem, p1_passes, p1_draws, p1_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, &p1_copies);
                const auto ft_n1a = rec.RenderFrameParallel(p1_passes, p1_draws, 4u, nullptr, false,
                                                            &p1_res, nullptr, &p1_copies, nullptr, nullptr);
                rec.CompleteSlotFence(0u);
                rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, false);
                uint32_t px_pos_x = 0u, px_neg_x = 0u;
                std::memcpy(&px_pos_x, fastmem + kN1Rb1Va + (4u * kN1OutDim + 4u) * 4u, 4u);
                std::memcpy(&px_neg_x, fastmem + kN1Rb1Va + (4u * kN1OutDim + 12u) * 4u, 4u);
                uint8_t r0, g0, b0, r1, g1, b1;
                unpack_rgb(px_pos_x, r0, g0, b0);
                unpack_rgb(px_neg_x, r1, g1, b1);
                // Expected mip 3: +X = (0.40, 0.20, 0.40) -> (102, 51, 102); -X = (0.10, 0.40, 0.80) -> (26, 102, 204)
                auto near = [](uint8_t v, int target) { return std::abs(static_cast<int>(v) - target) <= 6; };
                if (!ft_n1a.ok || !near(r0, 102) || !near(g0, 51) || !near(b0, 102) ||
                    !near(r1, 26) || !near(g1, 102) || !near(b1, 204)) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame N1 Part 1 scratch-VA cubemap pyramid ok=%d "
                                 "+X=(%u,%u,%u want ~102,51,102) -X=(%u,%u,%u want ~26,102,204)\n",
                                 ft_n1a.ok ? 1 : 0, r0, g0, b0, r1, g1, b1);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame N1 Part 1 reusable scratch-VA 64->32->16->8 cubemap pyramid "
                                "(+X=%u,%u,%u -X=%u,%u,%u) PASS\n", r0, g0, b0, r1, g1, b1);
                }
            }

            // ---- Part 2: In-place cubemap mip-feedback on 4-mip B (mip 0->1 and mip 2->3) ----
            {
                std::memset(fastmem + kN1Rb2Va, 0xCC, kN1OutDim * kN1OutDim * 4u);
                rec.BeginFrameSlot(1u);
                std::vector<gpu::PassBatch> p2_passes(13);
                std::vector<gpu::DrawPacket> p2_draws;
                std::vector<gpu::DrawResources> p2_res;
                std::vector<FsUboBlock> p2_ubos(24);
                uint32_t ubo_alloc = 0u;
                auto add_p2_draw = [&](uint32_t pass_idx, uint32_t pid, uint64_t vs_va, uint64_t fs_va,
                                       const gpu::DrawRenderState* st, uint32_t tic_idx,
                                       const float dir[3], float lod, float sr, float sg, float sb) {
                    const uint32_t di = static_cast<uint32_t>(p2_draws.size());
                    const uint64_t uva = kN1UboPool + 8192ull + static_cast<uint64_t>(ubo_alloc) * 256ull;
                    N1UboData ud{{dir[0], dir[1], dir[2]}, lod, {sr, sg, sb, 1.0f}, {(1u << 20) | tic_idx, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    auto* cb = p2_ubos[ubo_alloc++].Init(uva, di);
                    gpu::DrawPacket dp{};
                    dp.pass_index = pass_idx;
                    dp.pipeline_id = pid;
                    dp.vertex_count = 3u;
                    dp.instance_count = 1u;
                    dp.topology = 4u;
                    dp.vs_gpu_va = vs_va;
                    dp.fs_gpu_va = fs_va;
                    gpu::DrawResources dr{};
                    std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
                    dr.state = st;
                    dr.cbufs = cb;
                    dr.tic_pool_va = kN1TicPool;
                    dr.tsc_pool_va = kN1TscPool;
                    p2_draws.push_back(dp);
                    p2_res.push_back(dr);
                };

                // Passes 0..5: render B mip 1 (32x32) in-place while sampling B at Lod=0.0 * (0.25, 0.50, 2.0)
                for (uint32_t f = 0u; f < 6u; ++f) {
                    auto& pb = p2_passes[f];
                    pb.rt_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + 0x4000ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 32u; pb.height = 32u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 1u;
                    add_p2_draw(f, n1_cube_pid, kN1VsCube, kN1FsCube, &st_32, 5u,
                                kFaceDirs[f], 0.0f, 0.25f, 0.50f, 2.0f);
                }
                // Passes 6..11: render B mip 3 (8x8) in-place while sampling B at Lod=2.0 * (0.50, 2.0, 0.50)
                for (uint32_t f = 0u; f < 6u; ++f) {
                    const uint32_t pi = 6u + f;
                    auto& pb = p2_passes[pi];
                    pb.rt_va = kN1DestB + static_cast<uint64_t>(f) * 0x6000ull + 0x5400ull;
                    pb.rt_vas[0] = pb.rt_va;
                    pb.rt_count = 1u;
                    pb.width = 8u; pb.height = 8u;
                    pb.rt0_fmt = 0xE0u; pb.rt_fmts[0] = 0xE0u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 1u;
                    add_p2_draw(pi, n1_cube_pid, kN1VsCube, kN1FsCube, &st_8, 5u,
                                kFaceDirs[f], 2.0f, 0.50f, 2.0f, 0.50f);
                }
                // Pass 12: sample B mip 1 (top row: Q0=+X, Q1=-X) and mip 3 (bottom row: Q2=+X, Q3=-X)
                {
                    auto& pb = p2_passes[12];
                    pb.rt_va = kN1Out2Va; pb.rt_vas[0] = kN1Out2Va;
                    pb.rt_count = 1u;
                    pb.width = kN1OutDim; pb.height = kN1OutDim;
                    pb.rt0_fmt = 0xD5u; pb.rt_fmts[0] = 0xD5u;
                    pb.clear_on_load = true; pb.rt_clear_mask = 1u;
                    pb.first_draw = static_cast<uint32_t>(p2_draws.size());
                    pb.draw_count = 4u;
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q0, 5u, kFaceDirs[0], 1.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q1, 5u, kFaceDirs[1], 1.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q2, 5u, kFaceDirs[0], 3.0f, 1.0f, 1.0f, 1.0f);
                    add_p2_draw(12u, n1_out_pid, kN1VsOut, kN1FsOut, &st_q3, 5u, kFaceDirs[1], 3.0f, 1.0f, 1.0f, 1.0f);
                }

                std::vector<gpu::GpuCopyPacket> p2_copies(1);
                p2_copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                p2_copies[0].before_pass_index = 13u;
                p2_copies[0].dst_linear = 1u;
                p2_copies[0].src_rt_fmt = 0xD5u;
                p2_copies[0].src_va = kN1Out2Va;
                p2_copies[0].dst_va = kN1Rb2Va;
                p2_copies[0].src_w = kN1OutDim; p2_copies[0].src_h = kN1OutDim;
                p2_copies[0].dst_w = kN1OutDim; p2_copies[0].dst_h = kN1OutDim;
                p2_copies[0].sx1 = static_cast<int32_t>(kN1OutDim); p2_copies[0].sy1 = static_cast<int32_t>(kN1OutDim);
                p2_copies[0].dx1 = static_cast<int32_t>(kN1OutDim); p2_copies[0].dy1 = static_cast<int32_t>(kN1OutDim);
                p2_copies[0].dst_pitch = kN1OutDim * 4u;
                p2_copies[0].bpp = 4u;

                rec.ResolveDrawTextures(fastmem, p2_passes, p2_draws, p2_res, translate_va, nullptr,
                                        nullptr, translate_span, translate_span_ts, nullptr, &p2_copies);
                const auto ft_n1b = rec.RenderFrameParallel(p2_passes, p2_draws, 4u, nullptr, false,
                                                            &p2_res, nullptr, &p2_copies, nullptr, nullptr);
                rec.CompleteSlotFence(1u);
                rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                       translate_span_ts, false, 0.0, 0ull, false);
                uint32_t px_m1p = 0u, px_m1n = 0u, px_m3p = 0u, px_m3n = 0u;
                std::memcpy(&px_m1p, fastmem + kN1Rb2Va + ( 4u * kN1OutDim +  4u) * 4u, 4u);
                std::memcpy(&px_m1n, fastmem + kN1Rb2Va + ( 4u * kN1OutDim + 12u) * 4u, 4u);
                std::memcpy(&px_m3p, fastmem + kN1Rb2Va + (12u * kN1OutDim +  4u) * 4u, 4u);
                std::memcpy(&px_m3n, fastmem + kN1Rb2Va + (12u * kN1OutDim + 12u) * 4u, 4u);
                uint8_t r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n;
                unpack_rgb(px_m1p, r1p, g1p, b1p);
                unpack_rgb(px_m1n, r1n, g1n, b1n);
                unpack_rgb(px_m3p, r3p, g3p, b3p);
                unpack_rgb(px_m3n, r3n, g3n, b3n);
                auto near = [](uint8_t v, int target) { return std::abs(static_cast<int>(v) - target) <= 6; };
                // Expected:
                //   mip 1 +X: (0.80,0.40,0.20)*(0.25,0.50,2.0) = (0.20,0.20,0.40) -> (51, 51, 102)
                //   mip 1 -X: (0.20,0.80,0.40)*(0.25,0.50,2.0) = (0.05,0.40,0.80) -> (13, 102, 204)
                //   mip 3 +X: (0.40,0.20,0.20)*(0.50,2.0,0.50) = (0.20,0.40,0.10) -> (51, 102, 26)
                //   mip 3 -X: (0.10,0.40,0.40)*(0.50,2.0,0.50) = (0.05,0.80,0.20) -> (13, 204, 51)
                if (!ft_n1b.ok ||
                    !near(r1p, 51) || !near(g1p, 51) || !near(b1p, 102) ||
                    !near(r1n, 13) || !near(g1n, 102) || !near(b1n, 204) ||
                    !near(r3p, 51) || !near(g3p, 102) || !near(b3p, 26) ||
                    !near(r3n, 13) || !near(g3n, 204) || !near(b3n, 51)) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame N1 Part 2 in-place cubemap mip-feedback ok=%d "
                                 "m1+X=(%u,%u,%u) m1-X=(%u,%u,%u) m3+X=(%u,%u,%u) m3-X=(%u,%u,%u)\n",
                                 ft_n1b.ok ? 1 : 0, r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame N1 Part 2 in-place cubemap mip-feedback "
                                "(m1+X=%u,%u,%u m1-X=%u,%u,%u m3+X=%u,%u,%u m3-X=%u,%u,%u) PASS\n",
                                r1p, g1p, b1p, r1n, g1n, b1n, r3p, g3p, b3p, r3n, g3n, b3n);
                }
            }
        }
    }

    // Frame O1 & Frame O2:
    // - Frame O1: 4 consecutive live frames (no ResetReplayState) with a GOB-padded 496x274
    //   (viewport 484x274) RT A rendered in PASS[0], Fermi2DBlit (before_pass_index=1, 496x274,
    //   rect 0,0..484,274) copying A -> B, and PASS[1] sampling B, swapping A <-> B each frame.
    //   Verifies same-frame fresh RT recognition, GOB-unpadded destination allocation, zero canary
    //   fallback, and zero rt_pool_ growth/churn on frames 2..3.
    // - Frame O2: Switch 1 Maxwell SM53 GOB sector order (tic[2] bit 24 == 0, is_maxwell_sass = true)
    //   in both SyncBindlessTicTscHeap (including false -> true mode-flip invalidation) and
    //   parallel RunWorkerResolveTextures (n = 64 draws, used_parallel_tex = true) with a poisoned
    //   bit 52 = 0 entry in tex_cache_.
    {
        static constexpr uint32_t kO1VertSpv[284] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000021u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
            0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
            0x0000001fu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001fu, 0x00000000u,
            0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001fu, 0x00000001u, 0x505f6c67u, 0x746e696fu,
            0x657a6953u, 0x00000000u, 0x00070006u, 0x0000001fu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
            0x0065636eu, 0x00070006u, 0x0000001fu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
            0x00030005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u,
            0x0000001fu, 0x00000002u, 0x00050048u, 0x0000001fu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
            0x0000001fu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000001fu, 0x00000002u, 0x0000000bu,
            0x00000003u, 0x00050048u, 0x0000001fu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00020013u, 0x00000002u,
            0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x0000000au,
            0x00000010u, 0x00000004u, 0x0004002bu, 0x0000000au, 0x00000015u, 0x00000002u, 0x00040017u, 0x0000001bu,
            0x00000006u, 0x00000004u, 0x00040015u, 0x0000001cu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001cu,
            0x0000001du, 0x00000001u, 0x0004001cu, 0x0000001eu, 0x00000006u, 0x0000001du, 0x0006001eu, 0x0000001fu,
            0x0000001bu, 0x00000006u, 0x0000001eu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x00000003u, 0x0000001fu,
            0x0004003bu, 0x00000020u, 0x00000021u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000022u, 0x00000000u,
            0x0004002bu, 0x00000006u, 0x00000024u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000025u, 0x3f800000u,
            0x00040020u, 0x00000029u, 0x00000003u, 0x0000001bu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu, 0x0000000du, 0x0000000eu,
            0x00050084u, 0x0000000au, 0x00000011u, 0x0000000fu, 0x00000010u, 0x00050082u, 0x0000000au, 0x00000012u,
            0x00000011u, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000013u, 0x00000012u, 0x0004003du, 0x0000000au,
            0x00000014u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000016u, 0x00000014u, 0x00000015u, 0x00050084u,
            0x0000000au, 0x00000017u, 0x00000016u, 0x00000015u, 0x00050082u, 0x0000000au, 0x00000018u, 0x00000017u,
            0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000019u, 0x00000018u, 0x00050050u, 0x00000007u, 0x0000001au,
            0x00000013u, 0x00000019u, 0x0003003eu, 0x00000009u, 0x0000001au, 0x0004003du, 0x00000007u, 0x00000023u,
            0x00000009u, 0x00050051u, 0x00000006u, 0x00000026u, 0x00000023u, 0x00000000u, 0x00050051u, 0x00000006u,
            0x00000027u, 0x00000023u, 0x00000001u, 0x00070050u, 0x0000001bu, 0x00000028u, 0x00000026u, 0x00000027u,
            0x00000024u, 0x00000025u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000021u, 0x00000022u, 0x0003003eu,
            0x0000002au, 0x00000028u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kO1SolidFragSpv[149] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000eu, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00030005u, 0x0000000cu, 0x006f6255u,
            0x00040006u, 0x0000000cu, 0x00000000u, 0x006c6f63u, 0x00040006u, 0x0000000cu, 0x00000001u, 0x00000068u,
            0x00030005u, 0x0000000eu, 0x00000075u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00030047u,
            0x0000000cu, 0x00000002u, 0x00050048u, 0x0000000cu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u,
            0x0000000cu, 0x00000001u, 0x00000023u, 0x00000010u, 0x00040047u, 0x0000000eu, 0x00000021u, 0x00000000u,
            0x00040047u, 0x0000000eu, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
            0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
            0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
            0x00040015u, 0x0000000au, 0x00000020u, 0x00000000u, 0x00040017u, 0x0000000bu, 0x0000000au, 0x00000004u,
            0x0004001eu, 0x0000000cu, 0x00000007u, 0x0000000bu, 0x00040020u, 0x0000000du, 0x00000002u, 0x0000000cu,
            0x0004003bu, 0x0000000du, 0x0000000eu, 0x00000002u, 0x00040015u, 0x0000000fu, 0x00000020u, 0x00000001u,
            0x0004002bu, 0x0000000fu, 0x00000010u, 0x00000000u, 0x00040020u, 0x00000011u, 0x00000002u, 0x00000007u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u,
            0x00000011u, 0x00000012u, 0x0000000eu, 0x00000010u, 0x0004003du, 0x00000007u, 0x00000013u, 0x00000012u,
            0x0003003eu, 0x00000009u, 0x00000013u, 0x000100fdu, 0x00010038u,
        };
        static constexpr uint32_t kO1SampleFragSpv[209] = {
            0x07230203u, 0x00010500u, 0x0008000bu, 0x0000001du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00000013u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000du,
            0x65745f75u, 0x00000078u, 0x00030005u, 0x00000011u, 0x006f6255u, 0x00050006u, 0x00000011u, 0x00000000u,
            0x705f7675u, 0x00006461u, 0x00040006u, 0x00000011u, 0x00000001u, 0x00000068u, 0x00030005u, 0x00000013u,
            0x00000075u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u,
            0x00000001u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000011u, 0x00000002u,
            0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000011u, 0x00000001u,
            0x00000023u, 0x00000010u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u,
            0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
            0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
            0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au,
            0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
            0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
            0x0000000du, 0x00000000u, 0x00040015u, 0x0000000fu, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000010u,
            0x0000000fu, 0x00000004u, 0x0004001eu, 0x00000011u, 0x00000007u, 0x00000010u, 0x00040020u, 0x00000012u,
            0x00000002u, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000002u, 0x00040015u, 0x00000014u,
            0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u, 0x00040017u, 0x00000016u,
            0x00000006u, 0x00000002u, 0x00040020u, 0x00000017u, 0x00000002u, 0x00000007u, 0x0004002bu, 0x00000006u,
            0x0000001bu, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x00050041u, 0x00000017u, 0x00000018u,
            0x00000013u, 0x00000015u, 0x0004003du, 0x00000007u, 0x00000019u, 0x00000018u, 0x0007004fu, 0x00000016u,
            0x0000001au, 0x00000019u, 0x00000019u, 0x00000000u, 0x00000001u, 0x00070058u, 0x00000007u, 0x0000001cu,
            0x0000000eu, 0x0000001au, 0x00000002u, 0x0000001bu, 0x0003003eu, 0x00000009u, 0x0000001cu, 0x000100fdu,
            0x00010038u,
        };
        auto compile_o_pipe = [&](uint64_t vs_va, uint64_t fs_va, bool has_sampler) -> uint32_t {
            shader::Switch2GraphicsSpirvPair opair{};
            opair.ok = true;
            opair.frag_color_mask = 0xFu;
            opair.fs_cbuf_mask = 1u;
            opair.fs_cbuf_sizes[0] = 256u;
            opair.vs_spirv.assign(std::begin(kO1VertSpv), std::end(kO1VertSpv));
            if (has_sampler) {
                opair.fs_spirv.assign(std::begin(kO1SampleFragSpv), std::end(kO1SampleFragSpv));
            } else {
                opair.fs_spirv.assign(std::begin(kO1SolidFragSpv), std::end(kO1SolidFragSpv));
            }
            shader::DescriptorBindingSpec ubo{};
            ubo.binding = 0u;
            ubo.type = 0u;
            ubo.stage_mask = 2u; // FS
            ubo.cbuf_index = 0u;
            ubo.count = 1u;
            opair.bindings.push_back(ubo);
            if (has_sampler) {
                shader::DescriptorBindingSpec samp{};
                samp.binding = 1u;
                samp.type = 2u; // SampledImage
                samp.stage_mask = 2u; // FS
                samp.cbuf_index = 0u;
                samp.cbuf_offset = 0x10u;
                samp.count = 1u;
                samp.tex_type = 0u; // 2D
                opair.bindings.push_back(samp);
            }
            const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
            shader::PipelineCache::PendingAcoJob ojob{};
            shader::CompiledPipeline ometa{};
            if (!rec.TestPipelineCache().ReflectSwitch2Pipeline(
                    vs_va, fs_va, std::move(opair), nullptr, nullptr,
                    4u, 0u, cfmt, 1u, 0u, 0xFFFFFFFFu, &cfmt, nullptr, 0u, VK_FORMAT_UNDEFINED,
                    0u, false, &ometa, &ojob, 0ull, 0ull, 0u, 0u, 1u)) {
                return 0u;
            }
            bool fresh = false;
            auto* cp = rec.TestPipelineCache().PublishCompiledPipeline(
                std::move(ometa), vs_va, 0u, fs_va, false, &fresh);
            if (cp == nullptr) return 0u;
            ojob.pipeline_id = cp->pipeline_id;
            rec.TestPipelineCache().EnqueuePendingAco(std::move(ojob));
            rec.FinalizePendingPipelines();
            const auto* built = rec.FindPipelineById(cp->pipeline_id);
            return (built != nullptr && built->pipeline != VK_NULL_HANDLE) ? cp->pipeline_id : 0u;
        };

        struct alignas(64) OFsUboBlock {
            uint8_t mem[sizeof(gpu::DrawCbufBlock) + sizeof(gpu::DrawCbufEntry)]{};
            gpu::DrawCbufBlock* Init(uint64_t gva, uint32_t owner_draw) {
                std::memset(mem, 0, sizeof(mem));
                auto* b = reinterpret_cast<gpu::DrawCbufBlock*>(mem);
                b->guest_mask[1] = 1u;
                b->present_mask[1] = 1u;
                b->owner_draw = owner_draw;
                b->stage_off[0] = 0u;
                b->stage_off[1] = 0u;
                b->stage_off[2] = 1u;
                b->count = 1u;
                b->Entry(1u, 0u) = {gva, 0ull, 256u, 1u, 0u, 0u, 0u};
                return b;
            }
        };
        struct OUboData {
            float v[4];
            uint32_t h[4];
        };
        auto make_o_state = [](uint32_t vx, uint32_t vy, uint32_t vw, uint32_t vh) {
            gpu::DrawRenderState st{};
            st.vp_x = static_cast<float>(vx);
            st.vp_y = static_cast<float>(vy);
            st.vp_w = static_cast<float>(vw);
            st.vp_h = static_cast<float>(vh);
            st.vp_max_z = 1.0f;
            st.has_viewport = true;
            st.sc_x = vx;
            st.sc_y = vy;
            st.sc_w = vw;
            st.sc_h = vh;
            st.has_scissor = true;
            st.color_mask_packed = 0xFFFFFFFFu;
            return st;
        };
        auto write_rgba8_2d_tic = [&](uint64_t pool_va, uint32_t tic_idx, uint64_t gva,
                                      uint32_t w, uint32_t h, uint32_t bh_log2) {
            uint32_t tic[8]{};
            // tic_fmt=0x08 (RGBA8), comp_type=2 (UNORM), swizzle R/G/B/A = 2/3/4/5
            tic[0] = 0x08u | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                     (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28);
            tic[1] = static_cast<uint32_t>(gva & 0xFFFFFFFFull);
            // hdr_ver=3 (BlockLinear), bit 24 intentionally 0!
            tic[2] = static_cast<uint32_t>((gva >> 32) & 0xFFFFu) | (3u << 21);
            tic[3] = (bh_log2 & 7u) << 3;
            tic[4] = (w - 1u) | (1u << 23); // tex_type=1 (2D)
            tic[5] = (h - 1u);
            tic[6] = 0u;
            tic[7] = 0u;
            std::memcpy(fastmem + pool_va + static_cast<uint64_t>(tic_idx) * 32ull, tic, sizeof(tic));
        };
        auto write_nearest_tsc = [&](uint64_t pool_va, uint32_t tsc_idx) {
            uint32_t tsc[8]{};
            tsc[0] = (2u << 0) | (2u << 3) | (2u << 6); // CLAMP_TO_EDGE
            tsc[1] = (1u << 0) | (1u << 4);             // NEAREST mag/min
            std::memcpy(fastmem + pool_va + static_cast<uint64_t>(tsc_idx) * 32ull, tsc, sizeof(tsc));
        };

        constexpr uint64_t kO1VsSolid  = 0x4A000ull;
        constexpr uint64_t kO1FsSolid  = 0x4A100ull;
        constexpr uint64_t kO1VsSample = 0x4A200ull;
        constexpr uint64_t kO1FsSample = 0x4A300ull;
        const uint32_t o1_solid_pid  = compile_o_pipe(kO1VsSolid,  kO1FsSolid,  false);
        const uint32_t o1_sample_pid = compile_o_pipe(kO1VsSample, kO1FsSample, true);
        if (o1_solid_pid == 0u || o1_sample_pid == 0u) {
            std::fprintf(stderr, "vk-self-test FAIL: Frame O1/O2 pipeline creation failed (solid=%u sample=%u)\n",
                         o1_solid_pid, o1_sample_pid);
            ++errs;
        } else {
            // ---- Frame O1: Same-frame fresh RT Fermi2DBlit + GOB-unpadded ping-pong ----
            {
                constexpr uint64_t kO1RtA     = 0x4A00000ull; // 496x274 RGBA8 (~544 KiB)
                constexpr uint64_t kO1RtB     = 0x4AA0000ull; // 496x274 RGBA8 (~544 KiB)
                constexpr uint64_t kO1TicPool = 0x4B40000ull;
                constexpr uint64_t kO1TscPool = 0x4B41000ull;
                constexpr uint64_t kO1UboPool = 0x4B42000ull;
                constexpr uint64_t kO1OutVa   = 0x4B50000ull;
                constexpr uint64_t kO1RbVa    = 0x4B51000ull;
                constexpr uint32_t kO1OutDim  = 16u;

                // Fill guest RAM at A and B with distinct canary colors (magenta / cyan).
                auto fill_canary = [&](uint64_t va, uint32_t rgba) {
                    const size_t n_px = 496u * 274u;
                    auto* dst = reinterpret_cast<uint32_t*>(fastmem + va);
                    for (size_t i = 0; i < n_px; ++i) dst[i] = rgba;
                };
                fill_canary(kO1RtA, 0xFFFF00FFu); // magenta canary
                fill_canary(kO1RtB, 0xFFFFFF00u); // cyan canary
                std::memset(fastmem + kO1TicPool, 0, 4096u);
                std::memset(fastmem + kO1TscPool, 0, 4096u);
                std::memset(fastmem + kO1UboPool, 0, 16384u);
                write_rgba8_2d_tic(kO1TicPool, 1u, kO1RtA, 484u, 274u, 4u);
                write_rgba8_2d_tic(kO1TicPool, 2u, kO1RtB, 484u, 274u, 4u);
                write_nearest_tsc(kO1TscPool, 1u);

                static constexpr uint8_t kO1Expect[4][3] = {
                    {220u,  40u,  40u}, // Frame 0: Red
                    { 40u, 220u,  40u}, // Frame 1: Green
                    { 40u,  80u, 220u}, // Frame 2: Blue
                    {230u, 210u,  30u}, // Frame 3: Yellow
                };
                const gpu::DrawRenderState st_484 = make_o_state(0u, 0u, 484u, 274u);
                const gpu::DrawRenderState st_16  = make_o_state(0u, 0u, kO1OutDim, kO1OutDim);

                bool o1_ok = true;
                uint32_t rt_active_f1 = 0u;
                uint32_t o1_fail_f = 0u;
                uint8_t got_r = 0u, got_g = 0u, got_b = 0u;
                uint32_t live_a = 0u, live_b = 0u, cur_act = 0u;
                for (uint32_t fi = 0u; fi < 4u; ++fi) {
                    const uint32_t slot = fi & 1u;
                    const uint64_t src_va = (fi % 2u == 0u) ? kO1RtA : kO1RtB;
                    const uint64_t dst_va = (fi % 2u == 0u) ? kO1RtB : kO1RtA;
                    const uint32_t dst_tic = (fi % 2u == 0u) ? 2u : 1u;
                    std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);

                    rec.BeginFrameSlot(slot);
                    std::vector<gpu::PassBatch> passes(2);
                    passes[0].pass_index = 0u;
                    passes[0].rt_va = src_va;
                    passes[0].rt_vas[0] = src_va;
                    passes[0].rt_count = 1u;
                    passes[0].width = 496u;  // GOB-padded width
                    passes[0].height = 274u;
                    passes[0].rt0_fmt = 0xD5u;
                    passes[0].rt_fmts[0] = 0xD5u;
                    passes[0].clear_on_load = true;
                    passes[0].rt_clear_mask = 1u;
                    passes[0].first_draw = 0u;
                    passes[0].draw_count = 1u;

                    passes[1].pass_index = 1u;
                    passes[1].rt_va = kO1OutVa;
                    passes[1].rt_vas[0] = kO1OutVa;
                    passes[1].rt_count = 1u;
                    passes[1].width = kO1OutDim;
                    passes[1].height = kO1OutDim;
                    passes[1].rt0_fmt = 0xD5u;
                    passes[1].rt_fmts[0] = 0xD5u;
                    passes[1].clear_on_load = true;
                    passes[1].rt_clear_mask = 1u;
                    passes[1].first_draw = 1u;
                    passes[1].draw_count = 1u;

                    const uint64_t ubo0_va = kO1UboPool + static_cast<uint64_t>(fi * 2u) * 256ull;
                    const uint64_t ubo1_va = kO1UboPool + static_cast<uint64_t>(fi * 2u + 1u) * 256ull;
                    OUboData ud0{{kO1Expect[fi][0] / 255.0f, kO1Expect[fi][1] / 255.0f,
                                  kO1Expect[fi][2] / 255.0f, 1.0f},
                                 {0u, 0u, 0u, 0u}};
                    OUboData ud1{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | dst_tic, 0u, 0u, 0u}};
                    std::memcpy(fastmem + ubo0_va, &ud0, sizeof(ud0));
                    std::memcpy(fastmem + ubo1_va, &ud1, sizeof(ud1));
                    OFsUboBlock ub0{}, ub1{};
                    auto* cb0 = ub0.Init(ubo0_va, 0u);
                    auto* cb1 = ub1.Init(ubo1_va, 1u);

                    std::vector<gpu::DrawPacket> draws(2);
                    draws[0].pass_index = 0u;
                    draws[0].pipeline_id = o1_solid_pid;
                    draws[0].vertex_count = 3u;
                    draws[0].instance_count = 1u;
                    draws[0].topology = 4u;
                    draws[0].vs_gpu_va = kO1VsSolid;
                    draws[0].fs_gpu_va = kO1FsSolid;

                    draws[1].pass_index = 1u;
                    draws[1].pipeline_id = o1_sample_pid;
                    draws[1].vertex_count = 3u;
                    draws[1].instance_count = 1u;
                    draws[1].topology = 4u;
                    draws[1].vs_gpu_va = kO1VsSample;
                    draws[1].fs_gpu_va = kO1FsSample;

                    std::vector<gpu::DrawResources> dres(2);
                    std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                    dres[0].state = &st_484;
                    dres[0].cbufs = cb0;
                    dres[0].tic_pool_va = kO1TicPool;
                    dres[0].tsc_pool_va = kO1TscPool;
                    dres[1].state = &st_16;
                    dres[1].cbufs = cb1;
                    dres[1].tic_pool_va = kO1TicPool;
                    dres[1].tsc_pool_va = kO1TscPool;

                    std::vector<gpu::GpuCopyPacket> copies(2);
                    copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit;
                    copies[0].before_pass_index = 1u;
                    copies[0].dst_linear = 0u;
                    copies[0].src_rt_fmt = 0xD5u;
                    copies[0].dst_rt_fmt = 0xD5u;
                    copies[0].src_va = src_va;
                    copies[0].dst_va = dst_va;
                    copies[0].src_w = 496u; copies[0].src_h = 274u;
                    copies[0].dst_w = 496u; copies[0].dst_h = 274u;
                    copies[0].sx0 = 0; copies[0].sy0 = 0; copies[0].sx1 = 484; copies[0].sy1 = 274;
                    copies[0].dx0 = 0; copies[0].dy0 = 0; copies[0].dx1 = 484; copies[0].dy1 = 274;
                    copies[0].bpp = 4u;

                    copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    copies[1].before_pass_index = 2u;
                    copies[1].dst_linear = 1u;
                    copies[1].src_rt_fmt = 0xD5u;
                    copies[1].src_va = kO1OutVa;
                    copies[1].dst_va = kO1RbVa;
                    copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                    copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                    copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                    copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                    copies[1].dst_pitch = kO1OutDim * 4u;
                    copies[1].bpp = 4u;

                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                            &dres, nullptr, &copies, nullptr, nullptr);
                    rec.CompleteSlotFence(slot);
                    rec.DrainCompletedSsboReadbacksForSlot(slot, fastmem, translate_va, nullptr,
                                                           translate_span_ts, false, 0.0, 0ull, false);
                    uint32_t px = 0u;
                    std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                    got_r = static_cast<uint8_t>(px & 0xFFu);
                    got_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                    got_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                    live_a = rec.TestCountLiveRtSlotsForVa(kO1RtA);
                    live_b = rec.TestCountLiveRtSlotsForVa(kO1RtB);
                    cur_act = rec.TestRtPoolActive();
                    if (fi == 1u) rt_active_f1 = cur_act;
                    auto near = [](uint8_t v, uint8_t target) {
                        return std::abs(static_cast<int>(v) - static_cast<int>(target)) <= 2;
                    };
                    const bool col_ok = ft.ok && near(got_r, kO1Expect[fi][0]) &&
                                        near(got_g, kO1Expect[fi][1]) && near(got_b, kO1Expect[fi][2]);
                    const bool pool_ok = (live_a == 1u && live_b == 1u) &&
                                         (fi < 2u || cur_act == rt_active_f1);
                    if (!col_ok || !pool_ok) {
                        o1_ok = false;
                        o1_fail_f = fi;
                        break;
                    }
                }
                if (!o1_ok) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame O1 frame=%u got=(%u,%u,%u) "
                                 "want=(%u,%u,%u) live_a=%u live_b=%u active=%u (f1=%u)\n",
                                 o1_fail_f, got_r, got_g, got_b,
                                 kO1Expect[o1_fail_f][0], kO1Expect[o1_fail_f][1], kO1Expect[o1_fail_f][2],
                                 live_a, live_b, cur_act, rt_active_f1);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame O1: 4-frame fresh-RT Fermi2DBlit + "
                                "GOB-unpadded ping-pong (active=%u stable, liveA=1 liveB=1) PASS\n",
                                rt_active_f1);
                }

                // Frame O1b: Pre-existing GOB-padded dst RT (128x64) + unpadded Fermi2DBlit (122x64)
                // followed by next-frame copy from that dst VA. Guards against dst_rt/src_rt split-brain
                // between stale GOB-padded history slots and fresh GOB-unpadded slots.
                {
                    constexpr uint64_t kO1bSrcVa  = 0x4BB0000ull; // 128x64 RGBA8 (32 KiB)
                    constexpr uint64_t kO1bDstVa  = 0x4BC0000ull; // 128x64 RGBA8 (32 KiB)
                    constexpr uint64_t kO1bDst2Va = 0x4BD0000ull; // 128x64 RGBA8 (32 KiB)
                    write_rgba8_2d_tic(kO1TicPool, 3u, kO1bDstVa,  122u, 64u, 4u);
                    write_rgba8_2d_tic(kO1TicPool, 4u, kO1bDst2Va, 122u, 64u, 4u);
                    const gpu::DrawRenderState st_128 = make_o_state(0u, 0u, 128u, 64u);
                    const gpu::DrawRenderState st_122 = make_o_state(0u, 0u, 122u, 64u);

                    // Frame 0: seed stale GOB-padded 128x64 RT at kO1bDstVa (dark blue).
                    {
                        rec.BeginFrameSlot(0u);
                        std::vector<gpu::PassBatch> passes(1);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1bDstVa; passes[0].rt_vas[0] = kO1bDstVa;
                        passes[0].rt_count = 1u; passes[0].width = 128u; passes[0].height = 64u;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        const uint64_t ubo_va = kO1UboPool + 0x1000ull;
                        OUboData ud{{10.0f / 255.0f, 20.0f / 255.0f, 220.0f / 255.0f, 1.0f}, {0u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + ubo_va, &ud, sizeof(ud));
                        OFsUboBlock ub{}; auto* cb = ub.Init(ubo_va, 0u);
                        std::vector<gpu::DrawPacket> draws(1);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_solid_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSolid; draws[0].fs_gpu_va = kO1FsSolid;
                        std::vector<gpu::DrawResources> dres(1);
                        std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
                        dres[0].state = &st_128; dres[0].cbufs = cb;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, nullptr);
                        (void)rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                      &dres, nullptr, nullptr, nullptr, nullptr);
                        rec.CompleteSlotFence(0u);
                    }

                    // Frame 1: render orange (220,140,30) into 122x64 kO1bSrcVa, Fermi2DBlit 128x64
                    // (rect 0..122,0..64) -> kO1bDstVa, and sample kO1bDstVa as 122x64.
                    uint8_t f1_r = 0u, f1_g = 0u, f1_b = 0u;
                    bool f1_ok = false;
                    {
                        std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);
                        rec.BeginFrameSlot(1u);
                        std::vector<gpu::PassBatch> passes(2);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1bSrcVa; passes[0].rt_vas[0] = kO1bSrcVa;
                        passes[0].rt_count = 1u; passes[0].width = 128u; passes[0].height = 64u;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        passes[1].pass_index = 1u;
                        passes[1].rt_va = kO1OutVa; passes[1].rt_vas[0] = kO1OutVa;
                        passes[1].rt_count = 1u; passes[1].width = kO1OutDim; passes[1].height = kO1OutDim;
                        passes[1].rt0_fmt = 0xD5u; passes[1].rt_fmts[0] = 0xD5u;
                        passes[1].clear_on_load = true; passes[1].rt_clear_mask = 1u;
                        passes[1].first_draw = 1u; passes[1].draw_count = 1u;
                        const uint64_t u0_va = kO1UboPool + 0x1100ull;
                        const uint64_t u1_va = kO1UboPool + 0x1200ull;
                        OUboData ud0{{220.0f / 255.0f, 140.0f / 255.0f, 30.0f / 255.0f, 1.0f}, {0u, 0u, 0u, 0u}};
                        OUboData ud1{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | 3u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + u0_va, &ud0, sizeof(ud0));
                        std::memcpy(fastmem + u1_va, &ud1, sizeof(ud1));
                        OFsUboBlock ub0{}, ub1{};
                        auto* cb0 = ub0.Init(u0_va, 0u); auto* cb1 = ub1.Init(u1_va, 1u);
                        std::vector<gpu::DrawPacket> draws(2);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_solid_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSolid; draws[0].fs_gpu_va = kO1FsSolid;
                        draws[1].pass_index = 1u; draws[1].pipeline_id = o1_sample_pid;
                        draws[1].vertex_count = 3u; draws[1].instance_count = 1u; draws[1].topology = 4u;
                        draws[1].vs_gpu_va = kO1VsSample; draws[1].fs_gpu_va = kO1FsSample;
                        std::vector<gpu::DrawResources> dres(2);
                        std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                        dres[0].state = &st_122; dres[0].cbufs = cb0;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        dres[1].state = &st_16; dres[1].cbufs = cb1;
                        dres[1].tic_pool_va = kO1TicPool; dres[1].tsc_pool_va = kO1TscPool;
                        std::vector<gpu::GpuCopyPacket> copies(2);
                        copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit; copies[0].before_pass_index = 1u;
                        copies[0].src_rt_fmt = 0xD5u; copies[0].dst_rt_fmt = 0xD5u;
                        copies[0].src_va = kO1bSrcVa; copies[0].dst_va = kO1bDstVa;
                        copies[0].src_w = 128u; copies[0].src_h = 64u;
                        copies[0].dst_w = 128u; copies[0].dst_h = 64u;
                        copies[0].sx1 = 122; copies[0].sy1 = 64; copies[0].dx1 = 122; copies[0].dy1 = 64;
                        copies[0].bpp = 4u;
                        copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer; copies[1].before_pass_index = 2u;
                        copies[1].dst_linear = 1u; copies[1].src_rt_fmt = 0xD5u;
                        copies[1].src_va = kO1OutVa; copies[1].dst_va = kO1RbVa;
                        copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                        copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                        copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dst_pitch = kO1OutDim * 4u; copies[1].bpp = 4u;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, &copies);
                        const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                                &dres, nullptr, &copies, nullptr, nullptr);
                        rec.CompleteSlotFence(1u);
                        rec.DrainCompletedSsboReadbacksForSlot(1u, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull, false);
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                        f1_r = static_cast<uint8_t>(px & 0xFFu);
                        f1_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        f1_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        f1_ok = ft.ok && std::abs(static_cast<int>(f1_r) - 220) <= 2 &&
                                std::abs(static_cast<int>(f1_g) - 140) <= 2 &&
                                std::abs(static_cast<int>(f1_b) - 30) <= 2;
                    }

                    // Frame 2: copy kO1bDstVa (GOB-padded 128x64 header) -> kO1bDst2Va and verify
                    // copy-source selection picks the fresh 122x64 slot over the stale Frame-0 128x64 slot.
                    uint8_t f2_r = 0u, f2_g = 0u, f2_b = 0u;
                    bool f2_ok = false;
                    {
                        std::memset(fastmem + kO1RbVa, 0xCC, kO1OutDim * kO1OutDim * 4u);
                        rec.BeginFrameSlot(0u);
                        std::vector<gpu::PassBatch> passes(1);
                        passes[0].pass_index = 0u;
                        passes[0].rt_va = kO1OutVa; passes[0].rt_vas[0] = kO1OutVa;
                        passes[0].rt_count = 1u; passes[0].width = kO1OutDim; passes[0].height = kO1OutDim;
                        passes[0].rt0_fmt = 0xD5u; passes[0].rt_fmts[0] = 0xD5u;
                        passes[0].clear_on_load = true; passes[0].rt_clear_mask = 1u;
                        passes[0].first_draw = 0u; passes[0].draw_count = 1u;
                        const uint64_t u2_va = kO1UboPool + 0x1300ull;
                        OUboData ud2{{0.5f, 0.5f, 0.0f, 0.0f}, {(1u << 20) | 4u, 0u, 0u, 0u}};
                        std::memcpy(fastmem + u2_va, &ud2, sizeof(ud2));
                        OFsUboBlock ub2{}; auto* cb2 = ub2.Init(u2_va, 1u);
                        std::vector<gpu::DrawPacket> draws(1);
                        draws[0].pass_index = 0u; draws[0].pipeline_id = o1_sample_pid;
                        draws[0].vertex_count = 3u; draws[0].instance_count = 1u; draws[0].topology = 4u;
                        draws[0].vs_gpu_va = kO1VsSample; draws[0].fs_gpu_va = kO1FsSample;
                        std::vector<gpu::DrawResources> dres(1);
                        std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
                        dres[0].state = &st_16; dres[0].cbufs = cb2;
                        dres[0].tic_pool_va = kO1TicPool; dres[0].tsc_pool_va = kO1TscPool;
                        std::vector<gpu::GpuCopyPacket> copies(2);
                        copies[0].kind = gpu::GpuCopyKind::Fermi2DBlit; copies[0].before_pass_index = 0u;
                        copies[0].src_rt_fmt = 0xD5u; copies[0].dst_rt_fmt = 0xD5u;
                        copies[0].src_va = kO1bDstVa; copies[0].dst_va = kO1bDst2Va;
                        copies[0].src_w = 128u; copies[0].src_h = 64u;
                        copies[0].dst_w = 128u; copies[0].dst_h = 64u;
                        copies[0].sx1 = 122; copies[0].sy1 = 64; copies[0].dx1 = 122; copies[0].dy1 = 64;
                        copies[0].bpp = 4u;
                        copies[1].kind = gpu::GpuCopyKind::DmaImageToBuffer; copies[1].before_pass_index = 1u;
                        copies[1].dst_linear = 1u; copies[1].src_rt_fmt = 0xD5u;
                        copies[1].src_va = kO1OutVa; copies[1].dst_va = kO1RbVa;
                        copies[1].src_w = kO1OutDim; copies[1].src_h = kO1OutDim;
                        copies[1].dst_w = kO1OutDim; copies[1].dst_h = kO1OutDim;
                        copies[1].sx1 = static_cast<int32_t>(kO1OutDim); copies[1].sy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dx1 = static_cast<int32_t>(kO1OutDim); copies[1].dy1 = static_cast<int32_t>(kO1OutDim);
                        copies[1].dst_pitch = kO1OutDim * 4u; copies[1].bpp = 4u;
                        rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                                nullptr, translate_span, translate_span_ts, nullptr, &copies);
                        const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                                &dres, nullptr, &copies, nullptr, nullptr);
                        rec.CompleteSlotFence(0u);
                        rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                               translate_span_ts, false, 0.0, 0ull, false);
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO1RbVa + (8u * kO1OutDim + 8u) * 4u, 4u);
                        f2_r = static_cast<uint8_t>(px & 0xFFu);
                        f2_g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        f2_b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        f2_ok = ft.ok && std::abs(static_cast<int>(f2_r) - 220) <= 2 &&
                                std::abs(static_cast<int>(f2_g) - 140) <= 2 &&
                                std::abs(static_cast<int>(f2_b) - 30) <= 2;
                    }
                    if (!f1_ok || !f2_ok) {
                        std::fprintf(stderr,
                                     "vk-self-test FAIL: Frame O1b pre-existing GOB-padded dst split-brain "
                                     "f1=(%u,%u,%u) f2=(%u,%u,%u) want=(220,140,30)\n",
                                     f1_r, f1_g, f1_b, f2_r, f2_g, f2_b);
                        ++errs;
                    } else {
                        std::printf("vk-self-test: Frame O1b: pre-existing GOB-padded dst + "
                                    "next-frame src recency (f1=%u,%u,%u f2=%u,%u,%u) PASS\n",
                                    f1_r, f1_g, f1_b, f2_r, f2_g, f2_b);
                    }
                }
            }

            // ---- Frame O2: Maxwell SM53 GOB (bit 24 == 0, is_maxwell_sass == true) ----
            {
                constexpr uint64_t kO2TicPool = 0x4B60000ull;
                constexpr uint64_t kO2TscPool = 0x4B61000ull;
                constexpr uint64_t kO2UboPool = 0x4B70000ull;
                constexpr uint64_t kO2BlTex1  = 0x4B80000ull;
                constexpr uint64_t kO2BlTex2  = 0x4B88000ull;
                constexpr uint64_t kO2ParTex  = 0x4B90000ull;
                constexpr uint64_t kO2OutVa   = 0x4BA0000ull;
                constexpr uint64_t kO2RbVa    = 0x4BA4000ull;
                constexpr uint32_t kO2TexW    = 32u;
                constexpr uint32_t kO2TexH    = 16u;
                constexpr uint32_t kO2BhGobs  = 2u; // bh_log2 = 1

                std::memset(fastmem + kO2TicPool, 0, 4096u);
                std::memset(fastmem + kO2TscPool, 0, 4096u);
                std::memset(fastmem + kO2UboPool, 0, 32768u);

                // Linear pattern where Maxwell vs Ampere GOB sector swap turns pixel (5,0) from
                // GREEN (0,240,0) into RED (240,0,0) if deswizzled with wrong GOB sector order.
                std::vector<uint8_t> lin_mw(kO2TexW * kO2TexH * 4u, 0u);
                for (uint32_t y = 0u; y < kO2TexH; ++y) {
                    for (uint32_t x = 0u; x < kO2TexW; ++x) {
                        uint8_t* px = &lin_mw[(y * kO2TexW + x) * 4u];
                        if ((x & 4u) != 0u && (y & 2u) == 0u) {
                            px[0] = 0u; px[1] = 240u; px[2] = 0u; px[3] = 255u;   // GREEN
                        } else if ((x & 4u) == 0u && (y & 2u) != 0u) {
                            px[0] = 240u; px[1] = 0u; px[2] = 0u; px[3] = 255u;   // RED
                        } else {
                            px[0] = 20u; px[1] = 40u; px[2] = 220u; px[3] = 255u; // BLUE
                        }
                    }
                }
                const size_t swiz_sz = gpu::BlockLinearSize(kO2TexW, kO2TexH, 4u, kO2BhGobs);
                std::vector<uint8_t> swiz_mw(swiz_sz, 0u);
                gpu::SwizzleBlockLinear(swiz_mw.data(), lin_mw.data(), kO2TexW, kO2TexH, 4u,
                                        kO2BhGobs, /*maxwell_gob=*/true);
                std::memcpy(fastmem + kO2BlTex1, swiz_mw.data(), swiz_sz);
                std::memcpy(fastmem + kO2BlTex2, swiz_mw.data(), swiz_sz);
                std::memcpy(fastmem + kO2ParTex, swiz_mw.data(), swiz_sz);

                write_rgba8_2d_tic(kO2TicPool, 41u, kO2BlTex1, kO2TexW, kO2TexH, 1u);
                write_rgba8_2d_tic(kO2TicPool, 42u, kO2BlTex2, kO2TexW, kO2TexH, 1u);
                write_rgba8_2d_tic(kO2TicPool,  5u, kO2ParTex, kO2TexW, kO2TexH, 1u);
                write_nearest_tsc(kO2TscPool, 1u);

                const uint32_t swiz_rgba = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9);
                const uint64_t vkey_amp =
                    (static_cast<uint64_t>(0x08u) & 0x7Full) |
                    ((static_cast<uint64_t>(2u) & 7ull) << 7) |
                    (0ull << 10) |
                    ((static_cast<uint64_t>(1u) & 0xFull) << 11) |
                    ((static_cast<uint64_t>(swiz_rgba) & 0xFFFull) << 16) |
                    ((static_cast<uint64_t>(1u) & 0xFFFFull) << 28);
                const uint64_t vkey_mw = vkey_amp | (1ull << 52);

                // Part 1: Bindless TIC/TSC heap with is_maxwell_gob=true + false->true mode flip.
                struct O2BlUploadCtx {
                    gpu::VkContext* vk = nullptr;
                    VkCommandPool pool = VK_NULL_HANDLE;
                    VkCommandBuffer cb = VK_NULL_HANDLE;
                    VkFence fence = VK_NULL_HANDLE;
                    bool open = false;
                } o2_up{&vk};
                {
                    VkCommandPoolCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
                    cpci.queueFamilyIndex = vk.graphics_queue_family;
                    vk.CreateCommandPool(vk.device, &cpci, nullptr, &o2_up.pool);
                    VkCommandBufferAllocateInfo cbai{};
                    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                    cbai.commandPool = o2_up.pool;
                    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    cbai.commandBufferCount = 1u;
                    vk.AllocateCommandBuffers(vk.device, &cbai, &o2_up.cb);
                    VkFenceCreateInfo fci{};
                    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                    vk.CreateFence(vk.device, &fci, nullptr, &o2_up.fence);
                }
                auto o2_ensure_cb = [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<O2BlUploadCtx*>(u);
                    if (!c->open) {
                        c->vk->BeginOneShot(c->pool, c->cb);
                        c->open = true;
                    }
                    return c->cb;
                };
                auto o2_flush_cb = [](void* u) {
                    auto* c = static_cast<O2BlUploadCtx*>(u);
                    if (!c->open) return;
                    c->vk->EndCommandBuffer(c->cb);
                    c->vk->ResetFence(c->fence);
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1u;
                    si.pCommandBuffers = &c->cb;
                    c->vk->QueueSubmit(c->vk->graphics_queue, 1u, &si, c->fence);
                    c->vk->WaitFence(c->fence);
                    c->open = false;
                };
                gpu::BindlessDemand d_p1{};
                d_p1.Begin();
                const uint32_t h41 = 41u | (1u << 20);
                d_p1.Include(reinterpret_cast<const uint8_t*>(&h41), sizeof(h41));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 1u, &d_p1,
                                               /*is_maxwell_gob=*/true);
                o2_flush_cb(&o2_up);
                const bool p1_act41 = rec.TestBindlessTicActive(41u);
                const bool p1_hit_mw = (rec.TestTexCache().Find(kO2BlTex1, kO2TexW, kO2TexH, vkey_mw) != nullptr);
                const bool p1_miss_amp = (rec.TestTexCache().Find(kO2BlTex1, kO2TexW, kO2TexH, vkey_amp) == nullptr);

                // Mode-flip test (false -> true on same TIC pool) + poison kO2ParTex under bit 52 = 0 for Part 2.
                gpu::BindlessDemand d_poison{};
                d_poison.Begin();
                const uint32_t h_poison[2] = {42u | (1u << 20), 5u | (1u << 20)};
                d_poison.Include(reinterpret_cast<const uint8_t*>(h_poison), sizeof(h_poison));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 2u, &d_poison,
                                               /*is_maxwell_gob=*/false);
                o2_flush_cb(&o2_up);
                const bool p1_poison_ok =
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_amp) != nullptr) &&
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_mw) == nullptr) &&
                    (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_amp) != nullptr) &&
                    (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_mw) == nullptr);

                gpu::BindlessDemand d_flip{};
                d_flip.Begin();
                const uint32_t h42 = 42u | (1u << 20);
                d_flip.Include(reinterpret_cast<const uint8_t*>(&h42), sizeof(h42));
                rec.TestSyncBindlessTicTscHeap(kO2TicPool, kO2TscPool, fastmem, translate_span, translate_va,
                                               nullptr, o2_ensure_cb, o2_flush_cb, &o2_up, 3u, &d_flip,
                                               /*is_maxwell_gob=*/true);
                o2_flush_cb(&o2_up);
                const bool p1_flip_ok =
                    rec.TestBindlessTicActive(42u) &&
                    (rec.TestTexCache().Find(kO2BlTex2, kO2TexW, kO2TexH, vkey_mw) != nullptr);

                vk.DestroyFence(vk.device, o2_up.fence, nullptr);
                vk.DestroyCommandPool(vk.device, o2_up.pool, nullptr);

                // Part 2: Parallel RunWorkerResolveTextures (n = 64 draws, used_parallel_tex = true)
                // with dr.is_maxwell_sass = true, tic[2] bit 24 = 0, and poisoned bit 52 = 0 entry in tex_cache_.
                constexpr uint32_t kO2Draws = 64u;
                constexpr uint32_t kO2OutW  = kO2Draws;
                constexpr uint32_t kO2OutH  = 16u;
                std::vector<gpu::DrawRenderState> o2_states(kO2Draws);
                std::vector<OFsUboBlock> o2_ubos(kO2Draws);
                for (uint32_t di = 0u; di < kO2Draws; ++di) {
                    o2_states[di] = make_o_state(di, 0u, 1u, kO2OutH);
                    const uint64_t uva = kO2UboPool + static_cast<uint64_t>(di) * 256ull;
                    OUboData ud{{5.5f / static_cast<float>(kO2TexW), 0.5f / static_cast<float>(kO2TexH), 0.0f, 0.0f},
                                {(1u << 20) | 5u, 0u, 0u, 0u}};
                    std::memcpy(fastmem + uva, &ud, sizeof(ud));
                    o2_ubos[di].Init(uva, di);
                }

                bool p2_ok = true;
                uint32_t p2_f2_serial = UINT32_MAX;
                uint32_t p2_bad_px = 0u;
                uint8_t p2_sample_r = 0u, p2_sample_g = 0u, p2_sample_b = 0u;
                {
                    std::memset(fastmem + kO2RbVa, 0xCC, kO2OutW * kO2OutH * 4u);
                    rec.BeginFrameSlot(0u);
                    std::vector<gpu::PassBatch> passes(1);
                    passes[0].pass_index = 0u;
                    passes[0].rt_va = kO2OutVa;
                    passes[0].rt_vas[0] = kO2OutVa;
                    passes[0].rt_count = 1u;
                    passes[0].width = kO2OutW;
                    passes[0].height = kO2OutH;
                    passes[0].rt0_fmt = 0xD5u;
                    passes[0].rt_fmts[0] = 0xD5u;
                    passes[0].clear_on_load = true;
                    passes[0].rt_clear_mask = 1u;
                    passes[0].first_draw = 0u;
                    passes[0].draw_count = kO2Draws;

                    std::vector<gpu::DrawPacket> draws(kO2Draws);
                    std::vector<gpu::DrawResources> dres(kO2Draws);
                    std::memset(static_cast<void*>(dres.data()), 0, dres.size() * sizeof(gpu::DrawResources));
                    for (uint32_t di = 0u; di < kO2Draws; ++di) {
                        draws[di].pass_index = 0u;
                        draws[di].pipeline_id = o1_sample_pid;
                        draws[di].vertex_count = 3u;
                        draws[di].instance_count = 1u;
                        draws[di].topology = 4u;
                        draws[di].vs_gpu_va = kO1VsSample;
                        draws[di].fs_gpu_va = kO1FsSample;
                        dres[di].state = &o2_states[di];
                        dres[di].cbufs = reinterpret_cast<gpu::DrawCbufBlock*>(o2_ubos[di].mem);
                        dres[di].tic_pool_va = kO2TicPool;
                        dres[di].tsc_pool_va = kO2TscPool;
                        dres[di].is_maxwell_sass = true;
                    }

                    std::vector<gpu::GpuCopyPacket> copies(1);
                    copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
                    copies[0].before_pass_index = 1u;
                    copies[0].dst_linear = 1u;
                    copies[0].src_rt_fmt = 0xD5u;
                    copies[0].src_va = kO2OutVa;
                    copies[0].dst_va = kO2RbVa;
                    copies[0].src_w = kO2OutW; copies[0].src_h = kO2OutH;
                    copies[0].dst_w = kO2OutW; copies[0].dst_h = kO2OutH;
                    copies[0].sx1 = static_cast<int32_t>(kO2OutW); copies[0].sy1 = static_cast<int32_t>(kO2OutH);
                    copies[0].dx1 = static_cast<int32_t>(kO2OutW); copies[0].dy1 = static_cast<int32_t>(kO2OutH);
                    copies[0].dst_pitch = kO2OutW * 4u;
                    copies[0].bpp = 4u;

                    // Resolve #1: only poisoned bit 52 = 0 exists -> parallel worker MUST miss it
                    // and fall back to serial, which uploads Maxwell GOB bit 52 = 1 at cur_tex_f.
                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    const bool uploaded_mw =
                        (rec.TestTexCache().Find(kO2ParTex, kO2TexW, kO2TexH, vkey_mw) != nullptr);
                    // Resolve #2 (same gpu_submit_seq_ -> created_frame == cur_tex_f): BOTH bit 52 = 0
                    // (poisoned RED) and bit 52 = 1 (Maxwell GREEN) live in tex_cache_; parallel worker
                    // MUST hit bit 52 = 1 directly with serial_draws == 0 and render GREEN on all 64 draws!
                    rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                            nullptr, translate_span, translate_span_ts, nullptr, &copies);
                    p2_f2_serial = rec.LastResolveTiming().serial_draws;
                    const auto ft = rec.RenderFrameParallel(passes, draws, 4u, nullptr, false,
                                                            &dres, nullptr, &copies, nullptr, nullptr);
                    rec.CompleteSlotFence(0u);
                    rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                           translate_span_ts, false, 0.0, 0ull, false);
                    uint32_t bad_cnt = 0u;
                    for (uint32_t x = 0u; x < kO2Draws; ++x) {
                        uint32_t px = 0u;
                        std::memcpy(&px, fastmem + kO2RbVa + (8u * kO2OutW + x) * 4u, 4u);
                        const uint8_t r = static_cast<uint8_t>(px & 0xFFu);
                        const uint8_t g = static_cast<uint8_t>((px >> 8) & 0xFFu);
                        const uint8_t b = static_cast<uint8_t>((px >> 16) & 0xFFu);
                        if (x == 0u) { p2_sample_r = r; p2_sample_g = g; p2_sample_b = b; }
                        if (r > 4u || std::abs(static_cast<int>(g) - 240) > 4 || b > 4u) ++bad_cnt;
                    }
                    if (!ft.ok || !uploaded_mw || bad_cnt != 0u || p2_f2_serial != 0u) {
                        p2_ok = false;
                        p2_bad_px = bad_cnt;
                    }
                }
                const bool o2_ok = p1_act41 && p1_hit_mw && p1_miss_amp && p1_poison_ok && p1_flip_ok && p2_ok;
                if (!o2_ok) {
                    std::fprintf(stderr,
                                 "vk-self-test FAIL: Frame O2 p1=(act=%d hit_mw=%d miss_amp=%d poison=%d flip=%d) "
                                 "p2=(ok=%d bad_px=%u f2_serial=%u px0=%u,%u,%u)\n",
                                 p1_act41 ? 1 : 0, p1_hit_mw ? 1 : 0, p1_miss_amp ? 1 : 0,
                                 p1_poison_ok ? 1 : 0, p1_flip_ok ? 1 : 0,
                                 p2_ok ? 1 : 0, p2_bad_px, p2_f2_serial,
                                 p2_sample_r, p2_sample_g, p2_sample_b);
                    ++errs;
                } else {
                    std::printf("vk-self-test: Frame O2: Maxwell SM53 GOB bindless + mode-flip + "
                                "64-draw parallel resolve (f2_serial=%u px=%u,%u,%u) PASS\n",
                                p2_f2_serial, p2_sample_r, p2_sample_g, p2_sample_b);
                }
            }
    // - Frame O3: Switch 2 native-order R8 texture with hinted TIC (tic[2] bit 24 == 1)
    //   samples exact bytes when marked via MarkNativeOrderRanges, and a Maxwell-GOB-swizzled
    //   texture at the same VA samples exact bytes after ClearNativeOrderRanges.
    if (o1_sample_pid != 0u) {
        constexpr uint64_t kO3TexVa  = 0x20B0000ull;
        constexpr uint64_t kO3TicVa  = 0x20B8000ull;
        constexpr uint64_t kO3TscVa  = 0x20B9000ull;
        constexpr uint64_t kO3UboVa  = 0x20BA000ull;
        constexpr uint64_t kO3OutVa  = 0x20BC000ull;
        constexpr uint64_t kO3RbVa   = 0x20C0000ull;
        constexpr uint32_t kO3W = 64u, kO3H = 8u;
        constexpr uint32_t kO3Bytes = kO3W * kO3H; // 512 bytes (1 GOB, bh=1)

        std::vector<uint8_t> lin_o3(kO3Bytes, 0u);
        for (uint32_t y = 0u; y < kO3H; ++y) {
            for (uint32_t x = 0u; x < kO3W; ++x) {
                lin_o3[y * kO3W + x] = static_cast<uint8_t>((x * 3u + y * 29u + 17u) & 0xFFu);
            }
        }
        std::vector<uint8_t> swiz_sw2(kO3Bytes, 0u);
        std::vector<uint8_t> swiz_mw(kO3Bytes, 0u);
        gpu::SwizzleBlockLinear(swiz_sw2.data(), lin_o3.data(), kO3W, kO3H, 1u, 1u, /*maxwell_gob=*/false);
        gpu::SwizzleBlockLinear(swiz_mw.data(),  lin_o3.data(), kO3W, kO3H, 1u, 1u, /*maxwell_gob=*/true);

        // Write hinted R8 2D TIC (tic_fmt=0x1D R8, comp_type=2 UNORM, swizzle R=2,G=2,B=2,A=1, bit 24 = 1).
        uint32_t tic_o3[8]{};
        tic_o3[0] = 0x1Du | (2u << 7) | (2u << 10) | (2u << 13) | (2u << 16) |
                    (2u << 19) | (2u << 22) | (2u << 25) | (1u << 28);
        tic_o3[1] = static_cast<uint32_t>(kO3TexVa & 0xFFFFFFFFull);
        tic_o3[2] = static_cast<uint32_t>((kO3TexVa >> 32) & 0xFFFFu) | (3u << 21) | (1u << 24);
        tic_o3[3] = 0u; // bh_log2 = 0 -> bh = 1
        tic_o3[4] = (kO3W - 1u) | (1u << 23);
        tic_o3[5] = (kO3H - 1u);
        std::memset(fastmem + kO3TicVa, 0, 256u);
        std::memcpy(fastmem + kO3TicVa + 7u * 32u, tic_o3, sizeof(tic_o3));

        uint32_t tsc_o3[8]{};
        tsc_o3[0] = (2u << 0) | (2u << 3) | (2u << 6);
        tsc_o3[1] = (1u << 0) | (1u << 4);
        std::memset(fastmem + kO3TscVa, 0, 256u);
        std::memcpy(fastmem + kO3TscVa + 1u * 32u, tsc_o3, sizeof(tsc_o3));

        auto sample_o3_px = [&](uint32_t px_x, uint32_t px_y, uint8_t* out_r) -> bool {
            struct O3Ubo { float uv[4]; uint32_t h[4]; } ud{
                {(static_cast<float>(px_x) + 0.5f) / static_cast<float>(kO3W),
                 (static_cast<float>(px_y) + 0.5f) / static_cast<float>(kO3H), 0.0f, 0.0f},
                {(1u << 20) | 7u, 0u, 0u, 0u}
            };
            std::memcpy(fastmem + kO3UboVa, &ud, sizeof(ud));
            OFsUboBlock ublk{};
            ublk.Init(kO3UboVa, 0u);
            gpu::DrawRenderState st = make_o_state(0u, 0u, 16u, 16u);
            std::memset(fastmem + kO3RbVa, 0, 16u * 16u * 4u);
            rec.BeginFrameSlot(0u);
            std::vector<gpu::PassBatch> passes(1);
            passes[0].pass_index = 0u;
            passes[0].rt_va = kO3OutVa;
            passes[0].rt_vas[0] = kO3OutVa;
            passes[0].rt_count = 1u;
            passes[0].width = 16u;
            passes[0].height = 16u;
            passes[0].rt0_fmt = 0xD5u;
            passes[0].rt_fmts[0] = 0xD5u;
            passes[0].clear_on_load = true;
            passes[0].rt_clear_mask = 1u;
            passes[0].first_draw = 0u;
            passes[0].draw_count = 1u;
            std::vector<gpu::DrawPacket> draws(1);
            draws[0].pass_index = 0u;
            draws[0].pipeline_id = o1_sample_pid;
            draws[0].vertex_count = 3u;
            draws[0].instance_count = 1u;
            draws[0].topology = 4u;
            draws[0].vs_gpu_va = kO1VsSample;
            draws[0].fs_gpu_va = kO1FsSample;
            std::vector<gpu::DrawResources> dres(1);
            std::memset(static_cast<void*>(dres.data()), 0, sizeof(gpu::DrawResources));
            dres[0].state = &st;
            dres[0].cbufs = reinterpret_cast<gpu::DrawCbufBlock*>(ublk.mem);
            dres[0].tic_pool_va = kO3TicVa;
            dres[0].tsc_pool_va = kO3TscVa;
            dres[0].is_maxwell_sass = false;
            std::vector<gpu::GpuCopyPacket> copies(1);
            copies[0].kind = gpu::GpuCopyKind::DmaImageToBuffer;
            copies[0].before_pass_index = 1u;
            copies[0].dst_linear = 1u;
            copies[0].src_rt_fmt = 0xD5u;
            copies[0].src_va = kO3OutVa;
            copies[0].dst_va = kO3RbVa;
            copies[0].src_w = 16u; copies[0].src_h = 16u;
            copies[0].dst_w = 16u; copies[0].dst_h = 16u;
            copies[0].sx1 = 16; copies[0].sy1 = 16;
            copies[0].dx1 = 16; copies[0].dy1 = 16;
            copies[0].dst_pitch = 16u * 4u;
            copies[0].bpp = 4u;
            rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr,
                                    nullptr, translate_span, translate_span_ts, nullptr, &copies);
            const auto ft = rec.RenderFrameParallel(passes, draws, 1u, nullptr, false,
                                                    &dres, nullptr, &copies, nullptr, nullptr);
            rec.CompleteSlotFence(0u);
            rec.DrainCompletedSsboReadbacksForSlot(0u, fastmem, translate_va, nullptr,
                                                   translate_span_ts, false, 0.0, 0ull, false);
            if (!ft.ok) return false;
            *out_r = fastmem[kO3RbVa + (8u * 16u + 8u) * 4u];
            return true;
        };

        // Pick a coordinate whose intra-GOB offset differs between Maxwell and Switch 2 (bits 5 != 6).
        // For x=16, y=0: Maxwell off = (16<<1)=32 (0x20, bit5=1,bit6=0); Switch 2 off = 64 (0x40).
        constexpr uint32_t kTestX = 16u, kTestY = 0u;
        const uint8_t exp_val = lin_o3[kTestY * kO3W + kTestX];
        const std::pair<uint64_t, uint64_t> o3_range[1] = {{kO3TexVa, kO3Bytes}};
        uint8_t got_sw2 = 0u, got_mw = 0u;

        // Pass 1: Switch 2 native-order bytes + hinted TIC (bit 24 = 1) + MarkNativeOrderRanges.
        std::memcpy(fastmem + kO3TexVa, swiz_sw2.data(), kO3Bytes);
        rec.InvalidateTextureRanges(o3_range, 1u);
        rec.MarkNativeOrderRanges(o3_range, 1u);
        const bool o3_p1 = sample_o3_px(kTestX, kTestY, &got_sw2);

        // Pass 2: InvalidateTextureRanges clears native-order -> Maxwell-GOB bytes + hinted TIC.
        std::memcpy(fastmem + kO3TexVa, swiz_mw.data(), kO3Bytes);
        rec.InvalidateTextureRanges(o3_range, 1u);
        const bool o3_p2 = sample_o3_px(kTestX, kTestY, &got_mw);

        const bool o3_ok = o3_p1 && o3_p2 &&
                           std::abs(static_cast<int>(got_sw2) - static_cast<int>(exp_val)) <= 2 &&
                           std::abs(static_cast<int>(got_mw)  - static_cast<int>(exp_val)) <= 2;
        if (!o3_ok) {
            std::fprintf(stderr,
                         "vk-self-test FAIL: Frame O3 hinted-TIC native-order R8 "
                         "(p1=%d p2=%d exp=%u got_sw2=%u got_mw=%u)\n",
                         o3_p1 ? 1 : 0, o3_p2 ? 1 : 0, exp_val, got_sw2, got_mw);
            ++errs;
        } else {
            std::printf("vk-self-test: Frame O3: hinted-TIC (bit24=1) native-order R8 + "
                        "Maxwell-GOB fallback (exp=%u sw2=%u mw=%u) PASS\n",
                        exp_val, got_sw2, got_mw);
        }
    }

        }
    }

    // Sub-test 10: Incompatible-format RT alias prior-submit grace + multi-frame replay CPU SSBO patches.
    {
        // 10a: Incompatible-format RT slot rendered on submit N must survive cache hit on submit N+1
        // and be unlinked on submit N+2.
        constexpr uint64_t kAliasVa = 0x8199000000ull;
        auto run_rt_pass = [&](uint32_t slot_idx, uint32_t w, uint32_t h, uint8_t rt_fmt) {
            rec.BeginFrameSlot(slot_idx);
            gpu::PassBatch p{};
            p.rt_va = kAliasVa;
            p.rt_vas[0] = kAliasVa;
            p.width = w;
            p.height = h;
            p.rt_count = 1u;
            p.rt_depth = 1u;
            p.rt0_fmt = rt_fmt;
            p.rt_fmts[0] = rt_fmt;
            p.clear_on_load = true;
            p.rt_clear_mask = 1u;
            std::vector<gpu::PassBatch> passes{p};
            std::vector<gpu::DrawPacket> draws{};
            std::vector<gpu::DrawResources> dres{};
            rec.ResolveDrawTextures(fastmem, passes, draws, dres, translate_va, nullptr, nullptr, translate_span);
            rec.RenderFrameParallel(passes, draws, 0u, nullptr, false, &dres, nullptr, nullptr, nullptr, nullptr);
        };
        run_rt_pass(0u, 480u, 270u, 0xE0u); // creates B10G11R11_UFLOAT slot A
        run_rt_pass(1u, 960u, 540u, 0xF3u); // creates R8_UNORM slot B (last_render_frame = submit N)
        const uint32_t cnt_after_create = rec.TestCountLiveRtSlotsForVa(kAliasVa);
        run_rt_pass(0u, 480u, 270u, 0xE0u); // submit N+1: cache hit on slot A -> slot B MUST survive
        const uint32_t cnt_prev_submit = rec.TestCountLiveRtSlotsForVa(kAliasVa);
        run_rt_pass(1u, 480u, 270u, 0xE0u); // submit N+2: cache hit on slot A -> slot B MUST unlink
        const uint32_t cnt_after_grace = rec.TestCountLiveRtSlotsForVa(kAliasVa);

        // 10b: Multi-frame kStorageCpuPatch reset updates both ssbo_pool_ and shadow/gpu/flags.
        constexpr uint64_t kPatchVa = 0x3500000ull;
        constexpr uint32_t kPatchSz = 256u;
        const uint64_t patch_hva = rec.TestEnsureGwSsbo(fastmem, kPatchVa, kPatchSz,
                                                        translate_va, nullptr, translate_span);
        bool patch_ok = false;
        if (patch_hva != 0ull) {
            rec.TestSeedGwSsboGpuWord(kPatchVa, 4u, 0x3F800000u);
            rec.TestSeedGwSsboGpuWord(kPatchVa, 5u, 0x40000000u);
            gpu::MframeData pmf{};
            auto add_zero_patch = [&](uint64_t gva, uint64_t info_off) {
                gpu::MframeData::SsboPatch sp{};
                sp.gpu_va = gva;
                sp.info.offset = info_off;
                sp.flags = gpu::kStorageCpuPatch;
                sp.data.assign(4u, 0u);
                pmf.ssbo_patches.push_back(std::move(sp));
            };
            // Word 4 uses VA fallback (info.offset = 0); word 5 uses explicit offset match.
            const size_t patch_off = rec.TestGetSsboHostOff(kPatchVa);
            add_zero_patch(kPatchVa + 16u, 0ull);
            add_zero_patch(kPatchVa + 20u, (patch_off != SIZE_MAX) ? (patch_off + 20u) : 0ull);
            const uint32_t applied = rec.ApplyReplayCpuSsboPatches(pmf);
            uint32_t sh4 = 1u, gw4 = 1u, sh5 = 1u, gw5 = 1u;
            uint8_t fl4 = 0xFFu, fl5 = 0xFFu;
            const bool got4 = rec.TestGetSsboWordShadow(kPatchVa, 4u, &sh4, &gw4, &fl4);
            const bool got5 = rec.TestGetSsboWordShadow(kPatchVa, 5u, &sh5, &gw5, &fl5);
            patch_ok = (applied == 2u) && got4 && got5 &&
                       rec.TestReadSsboPoolU32(patch_hva + 16u) == 0u &&
                       rec.TestReadSsboPoolU32(patch_hva + 20u) == 0u &&
                       sh4 == 0u && gw4 == 0u && fl4 == 0u &&
                       sh5 == 0u && gw5 == 0u && fl5 == 0u;
        }
        // 10c: Large (>512 KiB, UsesLargeShadow()) gpu_written SSBO Page 0 created during
        // PreSync/SyncGpuWrittenEntry and Page 1 materialized on frame F then pre-synced on F+1
        // must record created_frame, mark live GPU words kSsboWordGpuWrote, and MUST NOT
        // zero-clobber GPU-written words when guest RAM is zero and dirty-page tracking is unavailable.
        constexpr uint64_t kLargePage0Va = 0x3600000ull;
        constexpr uint32_t kLargePage0Sz = 600u * 1024u;
        constexpr uint32_t kSeedWord = 16u;
        constexpr uint32_t kSeedPage1Word = 1024u + 16u;
        constexpr uint32_t kSeedVal = 0x12345678u;
        std::memset(fastmem + kLargePage0Va, 0, kLargePage0Sz);
        const uint64_t large_p0_hva = rec.TestEnsureGwSsbo(fastmem, kLargePage0Va, kLargePage0Sz,
                                                           translate_va, nullptr, translate_span, true);
        bool large_p0_ok = false;
        bool large_p1_cross_ok = false;
        if (large_p0_hva != 0ull) {
            rec.TestSeedGwSsboGpuWord(kLargePage0Va, kSeedWord, kSeedVal);
            rec.TestSeedGwSsboGpuWord(kLargePage0Va, kSeedPage1Word, kSeedVal ^ 0x55AAu);
            uint32_t pool_par = 0u, cf_par = 0u, pool_ser = 0u, cf_ser = 0u;
            bool zpatch_par = true, zpatch_ser = true;
            const bool ran_par = rec.TestPreSyncGuardedLargePage0(
                kLargePage0Va, kSeedWord, fastmem, translate_va, nullptr, translate_span,
                translate_span_ts, &pool_par, &zpatch_par, &cf_par);
            const bool ran_ser = rec.TestPreSyncGuardedLargePage0(
                kLargePage0Va, kSeedWord, fastmem, translate_va, nullptr, translate_span,
                nullptr, &pool_ser, &zpatch_ser, &cf_ser);
            large_p0_ok = ran_par && ran_ser &&
                          cf_par != 0u && cf_ser != 0u &&
                          !zpatch_par && !zpatch_ser &&
                          pool_par == kSeedVal && pool_ser == kSeedVal;
            uint32_t pool_p1 = 0u;
            bool zpatch_p1 = true;
            uint8_t sflag_p1 = 0u;
            const bool ran_p1 = rec.TestPreSyncGuardedLargeCrossFramePage(
                kLargePage0Va, kSeedPage1Word, fastmem, translate_va, nullptr, translate_span,
                translate_span_ts, &pool_p1, &zpatch_p1, &sflag_p1);
            large_p1_cross_ok = ran_p1 && !zpatch_p1 &&
                                pool_p1 == (kSeedVal ^ 0x55AAu) &&
                                (sflag_p1 & 1u) != 0u;
        }
        const bool alias_ok = (cnt_after_create == 2u) && (cnt_prev_submit == 2u) && (cnt_after_grace == 1u);
        if (!alias_ok || !patch_ok || !large_p0_ok || !large_p1_cross_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: rt_alias(%u,%u,%u) ok=%d patch_ok=%d large_p0_ok=%d large_p1_cross_ok=%d\n",
                         cnt_after_create, cnt_prev_submit, cnt_after_grace,
                         alias_ok ? 1 : 0, patch_ok ? 1 : 0, large_p0_ok ? 1 : 0, large_p1_cross_ok ? 1 : 0);
            ++errs;
        } else {
            std::printf("vk-self-test: RT alias prior-submit grace + replay CPU SSBO patch reset + large Page0/Page1 cross-frame guard PASS\n");
        }
    }

    // Sub-test 11: gpu_only_ sparse DeviceBumpBuffer fragmented-DM radv_reserve guard & ResidentPrefixBytes.
    {
        gpu::DeviceBumpBuffer mesh_test_arena;
        const bool init_ok = mesh_test_arena.Init(
            &vk, 32ull << 20,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            /*demand_sparse=*/true, /*gpu_only=*/true);
        if (!init_ok) {
            std::fprintf(stderr, "vk-self-test FAIL: mesh_test_arena.Init failed\n");
            ++errs;
        } else if (mesh_test_arena.IsSparse()) {
            uint64_t old_free = 0, old_largest = 0;
            const bool had_old = platform::GetCachedDmStats(&old_free, &old_largest);
            // Case A: fragmented DM (largest = 10 MiB < 16 MiB) with ample free (445 MiB) MUST allow commit.
            platform::UpdateCachedDmStats(13120ull << 20, 445ull << 20, 10ull << 20);
            const bool frag_ok = mesh_test_arena.EnsureRangeCommitted(0u, 8ull << 20) &&
                                 mesh_test_arena.ResidentPrefixBytes() >= (8ull << 20);
            // Case B: free below 224 MiB reserve floor MUST roll back and preserve resident prefix.
            platform::UpdateCachedDmStats(13120ull << 20, 180ull << 20, 64ull << 20);
            const bool low_free_blocked = !mesh_test_arena.EnsureRangeCommitted(8ull << 20, 4ull << 20) &&
                                          mesh_test_arena.ResidentPrefixBytes() == (8ull << 20);
            // Case C: contiguous free below 4 MiB critical floor MUST roll back.
            platform::UpdateCachedDmStats(13120ull << 20, 445ull << 20, 2ull << 20);
            const bool crit_frag_blocked = !mesh_test_arena.EnsureRangeCommitted(8ull << 20, 4ull << 20) &&
                                           mesh_test_arena.ResidentPrefixBytes() == (8ull << 20);
            if (had_old) {
                platform::UpdateCachedDmStats(13120ull << 20, old_free, old_largest);
            } else {
                platform::UpdateCachedDmStats(12ull << 30, 12ull << 30, 12ull << 30);
            }
            if (!frag_ok || !low_free_blocked || !crit_frag_blocked) {
                std::fprintf(stderr, "vk-self-test FAIL: sparse mesh radv_reserve frag=%d low_free=%d crit_frag=%d\n",
                             frag_ok ? 1 : 0, low_free_blocked ? 1 : 0, crit_frag_blocked ? 1 : 0);
                ++errs;
            } else {
                std::printf("vk-self-test: gpu_only sparse fragmented-DM reserve guard + ResidentPrefixBytes PASS\n");
            }
        } else {
            std::printf("vk-self-test: gpu_only sparse test skipped (non-sparse device)\n");
        }
        mesh_test_arena.Shutdown();
    }

    // Sub-test 12: GPU-written SSBO capture/restore (small, >512 KiB large, cpu_no_access)
    // preserves live GPU exposure/history buffers across 6 consecutive frames without
    // clobbering from non-zero guest CPU RAM, while still syncing genuine CPU writes.
    {
        constexpr uint64_t kSmallVa = 0x3800000ull;
        constexpr uint32_t kSmallSz = 4096u;
        constexpr uint64_t kLargeVa = 0x3900000ull;
        constexpr uint32_t kLargeSz = 600u * 1024u;
        constexpr uint64_t kNoAccVa = 0x3B00000ull;
        constexpr uint32_t kNoAccSz = 4096u;
        constexpr uint32_t kSmallCpuInit = 0x3F800000u; // 1.0f
        constexpr uint32_t kSmallGpuVal = 0x3E4CCCCDu;  // 0.2f exposure
        constexpr uint32_t kSmallCpuNew = 0x3F000000u;  // 0.5f
        constexpr uint32_t kLargeCpuInit = 0xDEAD0001u;
        constexpr uint32_t kLargeGpuVal0 = 0xCAFEBABEu;
        constexpr uint32_t kLargeGpuVal1 = 0xCAFE1234u;
        constexpr uint32_t kLargeCpuNew = 0xBEEF0002u;
        constexpr uint32_t kNoAccCpuInit = 0x11112222u;
        constexpr uint32_t kNoAccGpuVal = 0x13579BDFu;
        constexpr uint32_t kNoAccCpuNew = 0x99998888u;
        auto fill_u32 = [&](uint64_t gva, uint32_t bytes, uint32_t val) {
            for (uint32_t o = 0u; o < bytes; o += 4u) std::memcpy(fastmem + gva + o, &val, 4u);
        };
        fill_u32(kSmallVa, kSmallSz, kSmallCpuInit);
        fill_u32(kLargeVa, kLargeSz, kLargeCpuInit);
        fill_u32(kNoAccVa, kNoAccSz, kNoAccCpuInit);

        rec.ResetReplayState(fastmem, translate_va, nullptr);
        const uint64_t s_hva = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz, translate_va, nullptr, translate_span, true);
        const uint64_t l_hva = rec.TestEnsureGwSsbo(fastmem, kLargeVa, kLargeSz, translate_va, nullptr, translate_span, true);
        const uint64_t n_hva = rec.TestEnsureGwSsbo(fastmem, kNoAccVa, kNoAccSz, translate_va, nullptr, translate_span, true);
        bool ok12 = (s_hva != 0ull && l_hva != 0ull && n_hva != 0ull);
        if (ok12) {
            rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, kSmallGpuVal);
            rec.TestSeedGwSsboGpuWord(kLargeVa, 0u, kLargeGpuVal0);
            rec.TestSeedGwSsboGpuWord(kLargeVa, 1024u + 4u, kLargeGpuVal1);
            rec.TestSeedGwSsboGpuWord(kNoAccVa, 0u, kNoAccGpuVal);
            rec.TestSetSsboCpuNoAccess(kNoAccVa, true);

            std::vector<gpu::PassBatch> empty_passes;
            std::vector<gpu::DrawPacket> empty_draws;
            std::vector<gpu::DrawResources> empty_dres;
            gpu::MframeCaptureInput cap_in{};
            cap_in.extended = true;
            cap_in.had_midframe_flush = true;
            cap_in.frame_num = 42u;
            cap_in.fastmem_base = fastmem;
            cap_in.passes = &empty_passes;
            cap_in.draws = &empty_draws;
            cap_in.draw_res = &empty_dres;
            cap_in.translate_span = translate_span;
            cap_in.translate_user = nullptr;
            rec.CollectCaptureInputs(cap_in);

            gpu::MframeStream stream;
            ok12 = stream.Begin(cap_in) && stream.SaveCore(cap_in) && stream.Finish();
            gpu::MframeData loaded{};
            if (ok12) {
                std::vector<uint8_t> blob;
                for (const auto& ch : stream.TakeChunks()) blob.insert(blob.end(), ch.begin(), ch.end());
                ok12 = gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &loaded) &&
                       loaded.had_midframe_flush && loaded.hdr.flags == 0u;
            }
            if (ok12) {
                rec.ResetReplayState(fastmem, translate_va, nullptr);
                ok12 = rec.RestoreStorage(loaded, fastmem, translate_span_ts, nullptr) &&
                       rec.TestIsSsboCpuNoAccess(kNoAccVa);
            }
            const size_t s_off = rec.TestGetSsboHostOff(kSmallVa);
            const size_t l_off = rec.TestGetSsboHostOff(kLargeVa);
            const size_t n_off = rec.TestGetSsboHostOff(kNoAccVa);
            ok12 = ok12 && (s_off != SIZE_MAX) && (l_off != SIZE_MAX) && (n_off != SIZE_MAX);
            if (ok12) {
                const uint64_t pool_base = rec.TestReadSsboPoolU32(s_hva) == kSmallGpuVal ? (s_hva - s_off) : 0ull;
                const uint64_t r_s_hva = pool_base + s_off;
                const uint64_t r_l_hva = pool_base + l_off;
                const uint64_t r_n_hva = pool_base + n_off;
                ok12 = (pool_base != 0ull) &&
                       rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                       rec.TestReadSsboPoolU32(r_l_hva) == kLargeGpuVal0 &&
                       rec.TestReadSsboPoolU32(r_l_hva + (1024u + 4u) * 4u) == kLargeGpuVal1 &&
                       rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal;
                std::vector<gpu::ParallelRecorder::TestPreSyncPatch> patches;
                for (uint32_t fi = 0u; fi < 6u && ok12; ++fi) {
                    if (fi == 3u) {
                        std::memcpy(fastmem + kSmallVa + 8u, &kSmallCpuNew, 4u);
                        std::memcpy(fastmem + kLargeVa + 8u, &kLargeCpuNew, 4u);
                        std::memcpy(fastmem + kNoAccVa + 8u, &kNoAccCpuNew, 4u);
                    }
                    rec.TestRunPreSyncFrame(fastmem, translate_va, nullptr, translate_span, translate_span_ts, &patches);
                    if (fi == 3u) {
                        bool got_s = false, got_l = false, bad = false;
                        for (const auto& pt : patches) {
                            if (pt.guest_va == kSmallVa && pt.word_idx == 2u && pt.value == kSmallCpuNew) got_s = true;
                            else if (pt.guest_va == kLargeVa && pt.word_idx == 2u && pt.value == kLargeCpuNew) got_l = true;
                            else bad = true;
                        }
                        ok12 = got_s && got_l && !bad;
                    } else {
                        ok12 = patches.empty();
                    }
                    ok12 = ok12 &&
                           rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                           rec.TestReadSsboPoolU32(r_l_hva) == kLargeGpuVal0 &&
                           rec.TestReadSsboPoolU32(r_l_hva + (1024u + 4u) * 4u) == kLargeGpuVal1 &&
                           rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal &&
                           rec.TestReadSsboPoolU32(r_n_hva + 8u) == kNoAccCpuInit;
                }

                // The final frame of an arbitrary capture is not the predecessor of
                // its first frame. Only the wrap should import that initial input.
                const uint32_t tail = 0x12345678u;
                rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                rec.TestSeedGwSsboGpuWord(kLargeVa, 1028u, tail);
                rec.TestSeedGwSsboGpuWord(kNoAccVa, 0u, tail);
                rec.TestSetSsboDrainCount(kSmallVa, 7u);
                ApplySequenceInputs(rec, loaded, 1u, fastmem, translate_span_ts, nullptr);
                ok12 = ok12 && rec.TestReadSsboPoolU32(r_s_hva) == tail;
                ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                uint32_t cpu_word = 0u, gpu_word = 0u;
                uint8_t flags = 0u;
                const bool loop_ok = rec.TestGetSsboWordShadow(kSmallVa, 0u, &cpu_word, &gpu_word, &flags) &&
                    cpu_word == kSmallCpuInit && gpu_word == kSmallGpuVal && flags != 0u &&
                    rec.TestReadSsboPoolU32(r_s_hva) == kSmallGpuVal &&
                    rec.TestReadSsboPoolU32(r_l_hva + 1028u * 4u) == kLargeGpuVal1 &&
                    rec.TestReadSsboPoolU32(r_n_hva) == kNoAccGpuVal &&
                    rec.TestGetSsboDrainCount(kSmallVa) == 7u && rec.TestGetSsboHostOff(kSmallVa) == s_off;
                if (!loop_ok) {
                    std::fprintf(stderr, "vk-self-test FAIL: sequence wrap CPU=%x GPU=%x pool=%x\n",
                                 cpu_word, gpu_word, rec.TestReadSsboPoolU32(r_s_hva));
                    ok12 = false;
                }
                // Growth can relocate an allocation. The recorded prefix must
                // follow the live owner without clobbering its new tail.
                const uint64_t larger = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz * 2u,
                                                             translate_va, nullptr, translate_span, true);
                if (larger) {
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, kSmallSz / 4u, tail);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    ok12 = ok12 && rec.TestReadSsboPoolU32(larger) == kSmallGpuVal &&
                           rec.TestReadSsboPoolU32(larger + kSmallSz) == tail;
                    // Shrunk capacity still names the same owner, up to its new end.
                    constexpr uint32_t limit = kSmallSz / 2u;
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, limit / 4u, tail);
                    const bool shrink = rec.TestShrinkReplaySsbo(kSmallVa, limit);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    if (!shrink || rec.TestReadSsboPoolU32(larger) != kSmallGpuVal ||
                        rec.TestReadSsboPoolU32(larger + limit) != tail) {
                        std::fprintf(stderr, "vk-self-test FAIL: sequence wrap lost a resized input or crossed its end\n");
                        ok12 = false;
                    }
                    // A fresh allocation at the same address must keep its own bytes.
                    rec.ResetReplayState(fastmem, translate_va, nullptr);
                    const uint64_t other = rec.TestEnsureGwSsbo(fastmem, kSmallVa, kSmallSz * 2u,
                                                                translate_va, nullptr, translate_span, true);
                    rec.TestSeedGwSsboGpuWord(kSmallVa, 0u, tail);
                    ApplySequenceInputs(rec, loaded, 0u, fastmem, translate_span_ts, nullptr);
                    if (!other || rec.TestReadSsboPoolU32(other) != tail) {
                        std::fprintf(stderr, "vk-self-test FAIL: sequence wrap overwrote a replacement\n");
                        ok12 = false;
                    }
                } else ok12 = false;
            }
        }
        if (!ok12) {
            std::fprintf(stderr, "vk-self-test FAIL: GPU-written SSBO mseq capture/restore shadow isolation\n");
            ++errs;
        } else {
            std::printf("vk-self-test: GPU-written SSBO capture/restore + 6-frame shadow isolation + midframe flag PASS\n");
        }
    }

    // Sub-test 13: Parallel compute pre-resolve (par_cs_run) w_ssbo cache hit + same-dispatch GW creation
    // + ephemeral copied_sz coherency (guards against ubo_ring_ vs ssbo_pool_ split-brain).
    {
        constexpr uint64_t kParCsVa  = 0x3800000ull;
        constexpr uint64_t kWarmRo   = 0x3810000ull;
        constexpr uint64_t kWarmWr   = 0x3820000ull;
        constexpr uint64_t kTarget1  = 0x3840000ull;
        constexpr uint64_t kTarget2  = 0x3860000ull;
        constexpr uint64_t kSmallGva = 0x3880000ull;
        constexpr uint64_t kCbBase   = 0x38A0000ull;
        // SM86 compute shader:
        //   LDC.64 R8,  c[0][0x160]  (RO SSBO descriptor {gva, sz})
        //   LDC.64 R10, c[0][0x170]  (WR SSBO descriptor {gva, sz})
        //   LDG.E  R4,  [R8]
        //   STG.E  [R10+4], R4
        //   EXIT
        const uint32_t cs_code[5][4] = {
            {0xb82u | (7u << 12) | (8u  << 16) | (255u << 24), (0x160u << 6), (5u << 9), 0u},
            {0xb82u | (7u << 12) | (10u << 16) | (255u << 24), (0x170u << 6), (5u << 9), 0u},
            {0x981u | (7u << 12) | (4u  << 16) | (8u   << 24), 0u, (1u << 8) | (4u << 9) | (5u << 13), 0u},
            {0x986u | (7u << 12) | (0u  << 16) | (10u  << 24), (4u << 0) | (4u << 8), (1u << 8) | (4u << 9) | (5u << 13), 0u},
            {0x0000794du, 0u, (7u << 23), 0u},
        };
        std::memcpy(fastmem + kParCsVa, cs_code, sizeof(cs_code));
        std::memset(fastmem + kWarmRo,  0x11, 65536u);
        std::memset(fastmem + kWarmWr,  0x22, 65536u);
        std::memset(fastmem + kTarget1, 0xFF, 65536u);
        std::memset(fastmem + kTarget2, 0xEE, 65536u);
        std::memset(fastmem + kSmallGva, 0xA5, 4096u);

        auto make_pkt = [&](uint32_t slot_idx, uint64_t ro_gva, uint32_t ro_sz,
                            uint64_t wr_gva, uint32_t wr_sz) -> gpu::ComputeDispatchPacket {
            const uint64_t cb_gva = kCbBase + static_cast<uint64_t>(slot_idx) * 512ull;
            std::memset(fastmem + cb_gva, 0, 512u);
            uint64_t desc[4] = {ro_gva, static_cast<uint64_t>(ro_sz), wr_gva, static_cast<uint64_t>(wr_sz)};
            std::memcpy(fastmem + cb_gva + 0x160u, desc, sizeof(desc));
            gpu::ComputeDispatchPacket c{};
            c.code_va = kParCsVa;
            c.grid[0] = 1u; c.grid[1] = 1u; c.grid[2] = 1u;
            c.block[0] = 64u; c.block[1] = 1u; c.block[2] = 1u;
            c.cbuf_mask = 1u;
            c.guest_cbuf_va[0] = cb_gva;
            c.cbuf_size[0] = 512u;
            c.qmd_major = 3u;
            return c;
        };

        bool cb_open13 = false;
        // Frame 0: warm sw2_compute_pipe_hash_ so par_cs_run activates on frames 1..3.
        std::vector<gpu::ComputeDispatchPacket> warm_cs{make_pkt(0u, kWarmRo, 65536u, kWarmWr, 65536u)};
        rec.ResolveComputeDispatches(fastmem, warm_cs, translate_va, nullptr, &cb_open13,
                                     translate_span, /*defer_gw_sync=*/true, translate_span_ts);
        // Locate exact RO and WR binding indices from the warmed packet.
        int ro_bi = -1, wr_bi = -1;
        for (int bi = 0; bi < 8; ++bi) {
            if (warm_cs[0].bound_ssbo_va[bi] != 0ull) {
                if (ro_bi < 0) ro_bi = bi;
                else if (wr_bi < 0) wr_bi = bi;
            }
        }
        bool ok13 = (warm_cs[0].pipeline_id != 0u && ro_bi >= 0 && wr_bi >= 0);
        if (ok13) {
            // The serial worker cutoff is 16. Measure warm disjoint readers
            // and writers below it, with packet preparation outside the timer.
            // A timing budget is opt-in and calibrated on the same host.
            if (serial_ns_limit) {
                bool valid = true;
                for (const uint32_t width : {1u, 4u, 8u, 15u}) {
                    std::vector<gpu::ComputeDispatchPacket> source;
                    for (uint32_t i = 0; i < width; ++i)
                        source.push_back(make_pkt(i, kWarmRo, 256u, kWarmWr, 256u));
                    auto trial = source;
                    constexpr uint32_t samples = 31, loops = 64;
                    double elapsed[samples]{};
                    for (uint32_t group = 0; group < samples + 3; ++group) {
                        uint64_t total = 0;
                        for (uint32_t n = 0; n < loops; ++n) {
                            trial = source;
                            const uint64_t start = platform::NowNs();
                            rec.ResolveComputeDispatches(fastmem, trial, translate_va, nullptr, &cb_open13,
                                                         translate_span, true, translate_span_ts);
                            total += platform::NowNs() - start;
                            for (const auto& p : trial) {
                                if (!p.pipeline_id || !p.bound_ssbo_va[ro_bi] || !p.bound_ssbo_va[wr_bi] ||
                                    p.bound_ssbo_va[ro_bi] == p.bound_ssbo_va[wr_bi] ||
                                    p.bound_ssbo_sz[ro_bi] < 256u || p.bound_ssbo_sz[wr_bi] < 256u) valid = false;
                            }
                        }
                        if (group >= 3) elapsed[group - 3] = double(total) / (loops * width);
                    }
                    std::sort(elapsed, elapsed + samples);
                    const double median = elapsed[samples / 2];
                    std::printf("vk-self-test: serial width=%u median_ns=%.4f\n", width, median);
                    if (width == 15 && median > serial_ns_limit) {
                        std::fprintf(stderr, "vk-self-test FAIL: serial median %.4f ns exceeded %u ns\n",
                                     median, serial_ns_limit);
                        ++errs;
                    }
                }
                if (!valid) {
                    std::fprintf(stderr, "vk-self-test FAIL: disjoint serial bindings lost\n");
                    ++errs;
                }
            }
            // Confirm which binding corresponds to kWarmWr (in ssbo_pool_).
            const size_t warm_wr_off = rec.TestGetSsboHostOff(kWarmWr);
            const size_t warm_ro_off = rec.TestGetSsboHostOff(kWarmRo);
            if (warm_wr_off != SIZE_MAX && warm_ro_off == SIZE_MAX) {
                // Warm RO went to ubo_ring_ (lower VA) or ssbo_pool_; determine WR binding unambiguously
                // by testing which binding changes when we swap ro_gva vs wr_gva in Frame 1.
                std::vector<gpu::ComputeDispatchPacket> probe_cs{make_pkt(0u, kWarmRo, 65536u, kWarmWr, 65536u)};
                // Ensure both kWarmRo and kWarmWr were resolved; determine wr_bi via distinct sizes.
                probe_cs[0] = make_pkt(0u, kWarmRo, 4096u, kWarmWr, 65536u);
                rec.ResolveComputeDispatches(fastmem, probe_cs, translate_va, nullptr, &cb_open13,
                                             translate_span, /*defer_gw_sync=*/true, translate_span_ts);
                if (probe_cs[0].bound_ssbo_sz[ro_bi] == 65536u && probe_cs[0].bound_ssbo_sz[wr_bi] == 4096u) {
                    std::swap(ro_bi, wr_bi);
                }
            }

            // Frame 1 (24 dispatches -> par_cs_run = true):
            //   Worker 3 owns [18..24):
            //     ci=18 reads kTarget1 (65536) -> w_alloc_ephem + caches in w_ssbo
            //     ci=19 writes kTarget1 (65536) -> serial creates new GW entry (first_serial_gw_add_ci = 19)
            //     ci=20 reads kTarget1 (65536) -> hits w_ssbo from ci=18; MUST be re-bound to ci=19's GW VA!
            std::vector<gpu::ComputeDispatchPacket> f1;
            f1.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 18u)      f1.push_back(make_pkt(i, kTarget1, 65536u, kWarmWr,  65536u));
                else if (i == 19u) f1.push_back(make_pkt(i, kWarmRo,  65536u, kTarget1, 65536u));
                else if (i == 20u) f1.push_back(make_pkt(i, kTarget1, 65536u, kWarmWr,  65536u));
                else               f1.push_back(make_pkt(i, kWarmRo,  65536u, kWarmWr,  65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f1, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c1_ok = (f1[19].bound_ssbo_va[wr_bi] != 0ull) &&
                               (f1[20].bound_ssbo_va[ro_bi] == f1[19].bound_ssbo_va[wr_bi]);

            // Frame 2 (24 dispatches -> par_cs_run = true):
            //   ci=20 reads AND writes brand-new kTarget2 (ec.ci == first_serial_gw_add_ci).
            //   Both bindings MUST resolve to the same ssbo_pool_ GW VA.
            std::vector<gpu::ComputeDispatchPacket> f2;
            f2.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 20u) f2.push_back(make_pkt(i, kTarget2, 65536u, kTarget2, 65536u));
                else          f2.push_back(make_pkt(i, kWarmRo,  65536u, kWarmWr,  65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f2, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c2_ok = (f2[20].bound_ssbo_va[wr_bi] != 0ull) &&
                               (f2[20].bound_ssbo_va[ro_bi] == f2[20].bound_ssbo_va[wr_bi]);

            // Frame 3 (24 dispatches -> par_cs_run = true):
            //   ci=18 reads kSmallGva with explicit_sz=16 (alloc_sz=256, zero-padded [16..256)),
            //   ci=19 reads kSmallGva with explicit_sz=128 -> MUST NOT alias ci=18's 16-byte copy!
            std::vector<gpu::ComputeDispatchPacket> f3;
            f3.reserve(24u);
            for (uint32_t i = 0u; i < 24u; ++i) {
                if (i == 18u)      f3.push_back(make_pkt(i, kSmallGva, 16u,  kWarmWr, 65536u));
                else if (i == 19u) f3.push_back(make_pkt(i, kSmallGva, 128u, kWarmWr, 65536u));
                else               f3.push_back(make_pkt(i, kWarmRo,   65536u, kWarmWr, 65536u));
            }
            rec.ResolveComputeDispatches(fastmem, f3, translate_va, nullptr, &cb_open13,
                                         translate_span, /*defer_gw_sync=*/true, translate_span_ts);
            const bool c3_ok = (f3[18].bound_ssbo_va[ro_bi] != 0ull) &&
                               (f3[19].bound_ssbo_va[ro_bi] != 0ull) &&
                               (f3[19].bound_ssbo_va[ro_bi] != f3[18].bound_ssbo_va[ro_bi]);

            // One invocation reads a guard through the RO descriptor, writes a marker through
            // WR, executes MEMBAR and reads RO again. Only intersecting views see the marker.
            constexpr uint32_t kMarker = 0x13579BDFu;
            constexpr uint32_t kBefore = 0x7B7B7B7Bu;
            struct AliasCase {
                uint32_t read_base, write_base, read_offset, write_offset, size;
                bool pooled = false;
            };
            constexpr AliasCase cases[] = {
                {0, 0, 0, 0, 16}, {0, 0, 0, 0, 256},
                {32, 0, 0, 32, 256}, {0, 32, 32, 0, 256},
                {0, 256, 0, 0, 256},
                // A writer inside the view or immediately past its end.
                {0, 32, 32, 0, 256, true}, {0, 256, 0, 0, 256, true},
            };
            constexpr uint64_t kParent = 0x1800000ull;
            constexpr uint32_t kParentSize = 4u << 20;
            bool seeded_parent = false;
            gpu::CaptureReads reads;
            uint32_t runs = 0, failures = 0;
            for (const auto& tc : cases) {
                const uint64_t code = kParCsVa + 0x1000u + tc.read_offset * 256u + tc.write_offset * 16u;
                const uint32_t ld = tc.read_offset << 8;
                const uint32_t st = tc.write_offset << 8;
                const uint32_t shader[][4] = {
                    {0xff087b82u, 0x160u << 6, 5u << 9, 0u}, // LDC.64 R8, c[0][0x160]
                    {0xff0a7b82u, 0x170u << 6, 5u << 9, 0u}, // LDC.64 R10, c[0][0x170]
                    {0x08047981u, ld, 0xa900u, 0u},          // LDG R4, [R8+ld]
                    {0x0a007986u, st + 0x804u, 0xa900u, 0u}, // STG [R10+st+8], R4
                    {0x00047802u, kMarker, 0xf00u, 0u},      // MOV R4, marker
                    {0x0a007986u, st + 4u, 0xa900u, 0u},     // STG [R10+st], R4
                    {0x00007992u, 0u, 0u, 0u},               // MEMBAR
                    {0x08047981u, ld, 0xa900u, 0u},          // LDG R4, [R8+ld]
                    {0x0a007986u, st + 0x404u, 0xa900u, 0u}, // STG [R10+st+4], R4
                    {0x0000794du, 0u, 7u << 23, 0u},         // EXIT
                };
                std::memcpy(fastmem + code, shader, sizeof(shader));
                for (const bool capture : {false, true}) {
                    for (const bool workers : {true, false}) {
                        for (const uint32_t count : {1u, 2u, 3u, 15u, 16u, 24u, 33u, 34u, 4u, 36u}) {
                            const bool widen = count == 4u || count == 36u;
                            if (widen && !tc.pooled) continue;
                            const bool separate_output = count == 3u;
                            const bool prior_writer = separate_output || count == 34u;
                            const uint32_t slot = runs & 1u;
                            const bool reuse = count == 2u; // previous frame's writer remains live
                            const uint64_t base = (tc.pooled ? kParent : 0x38B0000ull) +
                                                  (runs - (reuse ? 1u : 0u)) * 0x800u;
                            ++runs;
                            if (!reuse) std::memset(fastmem + base, 0x7B, separate_output ? 1536u : 512u);
                            const uint64_t ro = base + tc.read_base, wr = base + tc.write_base;
                            const bool alias = ro + tc.read_offset == wr + tc.write_offset;
                            rec.BeginFrameSlot(slot);
                            // Seed once. Rebinding the entire parent after the first write
                            // would absorb that writer and hide the subview fallback.
                            if (tc.pooled && !seeded_parent) {
                                std::memset(fastmem + kParent, 0x7B, kParentSize);
                                seeded_parent = rec.TestEnsureRoSsbo(fastmem, kParent, kParentSize,
                                                                     translate_va, nullptr, translate_span, true) != 0;
                                if (!seeded_parent) ++failures;
                            }
                            // The narrow read misses a resident writer. A wider read from
                            // the same address must recheck it without an epoch change.
                            if (widen && !rec.TestEnsureGwSsbo(fastmem, wr, tc.size, translate_va, nullptr,
                                                                translate_span, true)) ++failures;
                            const uint32_t warm_size = widen ? 16u : tc.size;
                            if ((count == 24u || prior_writer || (tc.pooled && !reuse)) &&
                                !rec.TestEnsureRoSsbo(fastmem, ro, warm_size, translate_va, nullptr, translate_span, true)) {
                                ++failures;
                            }
                            std::vector<gpu::ComputeDispatchPacket> batch;
                            for (uint32_t i = 0; i < count; ++i) {
                                // The penultimate dispatch either warms the RO binding or
                                // writes the marker through a new alias of the cached RO.
                                const bool prev = i + 2u == count, last = i + 1u == count;
                                const auto dest = last && separate_output ? base + 1024u :
                                                  (last || (prev && prior_writer)) ? wr : kWarmWr;
                                auto packet = make_pkt(i, last || (prev && !prior_writer) ? ro : kWarmRo,
                                                       prev ? warm_size : tc.size, dest, tc.size);
                                packet.code_va = prev && widen ? kParCsVa : code;
                                packet.block[0] = 1u;
                                batch.push_back(packet);
                            }
                            std::vector<gpu::PassBatch> passes;
                            std::vector<gpu::DrawResources> resources;
                            rec.SetCaptureReads(capture ? &reads : nullptr);
                            rec.ResolveDrawTextures(fastmem, passes, {}, resources, translate_va, nullptr,
                                                    &batch, translate_span, workers ? +translate_span_ts : nullptr);
                            rec.SetCaptureReads(nullptr);
                            const auto& last = batch.back();
                            uint64_t rd = 0, dst = 0;
                            if (const auto* pipe = rec.FindPipelineById(last.pipeline_id)) {
                                for (const uint8_t bi : pipe->resolve_binding_indices) {
                                    const auto& binding = pipe->bindings[bi];
                                    if (binding.type != 1u) continue;
                                    if (binding.is_written) dst = last.bound_ssbo_va[bi] + tc.write_offset;
                                    else rd = last.bound_ssbo_va[bi] + tc.read_offset;
                                }
                            }
                            rec.RenderFrameParallel(passes, {}, 4u, nullptr, false, &resources, &batch);
                            rec.CompleteSlotFence(slot);
                            const uint32_t written = rec.TestReadSsboPoolU32(dst);
                            const uint32_t seen = rec.TestReadSsboPoolU32(dst + 4u);
                            const uint32_t before = rec.TestReadSsboPoolU32(dst + 8u);
                            const bool expect_marker = alias && (reuse || prior_writer);
                            if (!rd || !dst || (rd == dst) != (alias && !separate_output) ||
                                (tc.pooled && !alias && rec.TestCountGwSsbosCovering(ro) != 0u) ||
                                before != (expect_marker ? kMarker : kBefore) ||
                                written != kMarker ||
                                seen != (alias ? kMarker : kBefore) || rec.TestReadSsboPoolU32(dst + 12u) != kBefore) {
                                std::fprintf(stderr, "vk-self-test FAIL: SSBO alias count=%u capture=%d workers=%d "
                                             "ro=%u wr=%u size=%u pooled=%d same=%d before=%08x written=%08x seen=%08x\n",
                                             count, capture, workers, tc.read_base, tc.write_base, tc.size, tc.pooled,
                                             rd == dst, before, written, seen);
                                ++failures;
                            }
                        }
                    }
                }
            }
            if (failures) ++errs;
            else std::printf("vk-self-test: compute SSBO alias and disjoint GPU reads (%u cases) PASS\n", runs);

            // A real 64 KiB descriptor must keep its last word when only its head
            // aliases a writer. An unsized probe with the same default may stop there.
            constexpr uint64_t kTailCode = kParCsVa + 0x4000u;
            constexpr uint32_t kReadBytes = 65536u, kTail = kReadBytes - 4u;
            uint32_t tail_code[5][4];
            std::memcpy(tail_code, cs_code, sizeof(tail_code));
            tail_code[2][1] = kTail << 8; // LDG R4, [R8 + 65532]
            std::memcpy(fastmem + kTailCode, tail_code, sizeof(tail_code));
            for (uint32_t mode = 0; mode < 4u; ++mode) {
                const bool workers = mode & 1u, resident = mode & 2u;
                const uint64_t wr = 0x3D00000ull + mode * 0x20000u, ro = wr + 32u;
                const uint32_t sentinel = kMarker + mode;
                std::memset(fastmem + wr, 0, kReadBytes + 32u);
                std::memcpy(fastmem + ro + kTail, &sentinel, 4u);
                rec.BeginFrameSlot(mode & 1u);
                if (resident) {
                    const auto owner = rec.TestEnsureGwSsbo(fastmem, wr, 512u, translate_va, nullptr, translate_span, true);
                    const auto probe = rec.TestEnsureRoSsbo(fastmem, ro, kReadBytes, translate_va, nullptr, translate_span);
                    if (!owner || probe != owner + 32u || rec.TestCountGwSsbosCovering(wr + 512u)) {
                        std::fprintf(stderr, "vk-self-test FAIL: unsized SSBO probe grew its owner\n");
                        ++errs;
                    }
                }
                std::vector<gpu::ComputeDispatchPacket> batch;
                const uint32_t count = workers ? 33u : 1u;
                for (uint32_t i = 0; i < count; ++i) {
                    const bool last = i + 1u == count;
                    auto packet = make_pkt(i, last ? ro : kWarmRo, kReadBytes, last ? wr : kWarmWr, 512u);
                    packet.code_va = kTailCode;
                    packet.block[0] = 1u;
                    batch.push_back(packet);
                }
                std::vector<gpu::PassBatch> passes;
                std::vector<gpu::DrawResources> resources;
                rec.ResolveDrawTextures(fastmem, passes, {}, resources, translate_va, nullptr, &batch,
                                        translate_span, workers ? +translate_span_ts : nullptr);
                const auto& last = batch.back();
                const uint64_t dst = last.bound_ssbo_va[wr_bi];
                const uint32_t bytes = last.bound_ssbo_sz[ro_bi];
                rec.RenderFrameParallel(passes, {}, 4u, nullptr, false, &resources, &batch);
                rec.CompleteSlotFence(mode & 1u);
                const uint32_t value = rec.TestReadSsboPoolU32(dst + 4u);
                if (!dst || last.bound_ssbo_va[ro_bi] != dst + 32u || bytes < kReadBytes || value != sentinel) {
                    std::fprintf(stderr, "vk-self-test FAIL: explicit SSBO tail workers=%d resident=%d bytes=%u value=%08x\n",
                                 workers, resident, bytes, value);
                    ++errs;
                }
            }

            // The two descriptors may straddle a virtual page boundary. The
            // following CPU page has plausible but unrelated bytes. Check both
            // a disjoint mapping and a hole, including a missing size word.
            constexpr uint64_t kEdge = 0x4401000ull;
            constexpr uint64_t kPageRo = 0x4800000ull;
            constexpr uint64_t kPageWr = 0x4820000ull;
            std::memset(fastmem + kPageRo, 0x11, 65536u);
            std::memset(fastmem + kPageWr, 0x22, 65536u);
            struct Pages {
                bool mapped;
                static uint64_t span(uint64_t va, uint64_t* n, void* user) {
                    if (n) *n = 0u;
                    if (va < kGuestLo || va >= kGuestLo + kGuestSize) return 0u;
                    const bool second = va >= kEdge && va < kEdge + 4096u;
                    if (second && !static_cast<const Pages*>(user)->mapped) return 0u;
                    if (n) *n = 4096u - (va & 4095u);
                    return second ? va + 8192u : va;
                }
                static uint64_t addr(uint64_t va, void* u) { return span(va, nullptr, u); }
                static uint64_t worker(uint64_t va, uint64_t* n, uint32_t, void* u) { return span(va, n, u); }
            };
            uint32_t splits = 0, bad_splits = 0;
            const auto check_pages = [&](uint32_t n, bool capture, uint32_t path, uint32_t prefix, bool mapped) {
                Pages pages{mapped};
                auto pkt = make_pkt(1u, kPageRo, 4096u, kPageWr, 65536u);
                const uint8_t* desc = fastmem + pkt.guest_cbuf_va[0] + 0x160u;
                std::memcpy(fastmem + kEdge - prefix, desc, 32u);
                std::memcpy(fastmem + kEdge + 8192u, desc + prefix, 32u - prefix);
                if (prefix == 4u) fastmem[kEdge] = 1u; // poison address high word
                if (prefix == 8u) fastmem[kEdge + 1u] = 0x20u; // plausible wrong length
                pkt.guest_cbuf_va[0] = kEdge - prefix - 0x160u;
                std::vector<gpu::ComputeDispatchPacket> batch(n, pkt);
                rec.SetCaptureReads(capture ? &reads : nullptr);
                rec.ResolveComputeDispatches(fastmem, batch, Pages::addr, &pages,
                                             &cb_open13, path ? Pages::span : nullptr, true,
                                             path == 2u ? Pages::worker : nullptr);
                rec.SetCaptureReads(nullptr);
                const bool want_ro = mapped || prefix >= 16u;
                const bool want_wr = mapped || prefix >= 32u;
                for (const auto& p : batch) {
                    ++splits;
                    if (!p.pipeline_id || (p.bound_ssbo_va[ro_bi] != 0u) != want_ro ||
                        (p.bound_ssbo_va[wr_bi] != 0u) != want_wr ||
                        (want_ro && p.bound_ssbo_sz[ro_bi] != 4096u)) {
                        if (++bad_splits < 6u)
                            std::fprintf(stderr, "vk-self-test FAIL: descriptor n=%u capture=%d path=%u prefix=%u mapped=%d ro=%u wr=%u\n",
                                         n, capture, path, prefix, mapped, p.bound_ssbo_sz[ro_bi], p.bound_ssbo_sz[wr_bi]);
                    }
                }
            };
            for (const uint32_t n : {1u, 4u, 15u, 16u, 24u})
                for (const bool capture : {false, true})
                    for (const uint32_t path : {0u, 1u, 2u})
                        for (const uint32_t prefix : {4u, 8u, 12u, 16u, 32u})
                            for (const bool mapped : {false, true})
                                check_pages(n, capture, path, prefix, mapped);
            if (bad_splits) ++errs;
            std::fprintf(stderr, "vk-self-test: split descriptors %u/%u correct\n", splits - bad_splits, splits);

            ok13 = c1_ok && c2_ok && c3_ok;
            if (!ok13) {
                std::fprintf(stderr,
                             "vk-self-test FAIL: par_cs_run SSBO coherency c1=%d(wr=0x%llx ro=0x%llx) c2=%d(wr=0x%llx ro=0x%llx) c3=%d(s16=0x%llx s128=0x%llx) ro_bi=%d wr_bi=%d\n",
                             c1_ok ? 1 : 0,
                             static_cast<unsigned long long>(f1[19].bound_ssbo_va[wr_bi]),
                             static_cast<unsigned long long>(f1[20].bound_ssbo_va[ro_bi]),
                             c2_ok ? 1 : 0,
                             static_cast<unsigned long long>(f2[20].bound_ssbo_va[wr_bi]),
                             static_cast<unsigned long long>(f2[20].bound_ssbo_va[ro_bi]),
                             c3_ok ? 1 : 0,
                             static_cast<unsigned long long>(f3[18].bound_ssbo_va[ro_bi]),
                             static_cast<unsigned long long>(f3[19].bound_ssbo_va[ro_bi]),
                             ro_bi, wr_bi);
                ++errs;
            } else {
                std::printf("vk-self-test: par_cs_run w_ssbo GW coherency + same-dispatch GW + ephemeral copied_sz PASS\n");
            }
        } else {
            std::fprintf(stderr, "vk-self-test FAIL: par_cs_run warm-up shader compile failed (pid=%u ro_bi=%d wr_bi=%d)\n",
                         warm_cs[0].pipeline_id, ro_bi, wr_bi);
            ++errs;
        }
    }

    rec.Shutdown();
    vk.Shutdown();
    munmap(raw_mem, kGuestSize);

    const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
    if (errs == 0) {
        std::printf("vk-self-test PASS: 3-frame slot cycling, partial-scissor clear, readback & depth-tested occlusion OK in %.1f ms\n", ms);
        return 0;
    }
    std::fprintf(stderr, "vk-self-test FAIL (%d errors) in %.1f ms\n", errs, ms);
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    // Match the console sparse SSBO address space unless explicitly overridden.
    if (!std::getenv("MARIACHII_SSBO_POOL_MIB")) {
        setenv("MARIACHII_SSBO_POOL_MIB", "1024", 0);
    }
    const char* mframe_path = nullptr;
    uint64_t gpu_dm_mib = 0;
    const char* out_png = "/tmp/mariachii_replay.png";
    bool pass_dump = false;
    bool sw_llvmpipe = false;
    bool subgroup_hmma = false;

    bool expect_nonblack = false;
    bool expect_stable = false;
    bool compare_targets = false;
    bool mesh_reserve = false;
    gpu::ParallelRecorder::DepthWindow depth_window;
    bool expect_complete = false;
    bool expect_reference = false, coverage = false, compare_passes = false, restored = false, profile = false;
    const char* ref_out = nullptr;
    const char* diff_out = nullptr;
    const char* manifest = nullptr;
    const char* dump_pass_dir = nullptr;
    int repeat = 1;
    int repeat_live = 0;
    double repeat_live_max_mae = 2.5;
    bool repeat_live_mae_set = false;
    bool torture_aliasing = false;
    bool from_stage1 = false;
    bool no_history = false;
    bool inspect_history = false;
    bool verify_resources = false;
    bool force_seq = false;
    int32_t pass_draws_idx = -1;
    int32_t inspect_pass_idx = -1;
    int32_t inspect_cs_idx = -1;
    uint64_t inspect_fs_va = 0;
    bool inspect_frame = false;
    std::vector<uint64_t> reject_vas;
    uint32_t serial_ns_limit = 0;
    bool vk_self_test = false, history_self_test = false, cpu_dirty_tex_self_test = false, cubemap_copy_self_test = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) {
            return RunStage1SelfTest();
        } else if (std::strcmp(argv[i], "--vk-self-test") == 0) {
            vk_self_test = true;
        } else if (std::strcmp(argv[i], "--serial-resolve-limit-ns") == 0 && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, serial_ns_limit);
            if (result.ec != std::errc{} || result.ptr != end || !serial_ns_limit) return 2;
        } else if (std::strcmp(argv[i], "--history-self-test") == 0) {
            history_self_test = true;
        } else if (std::strcmp(argv[i], "--cpu-dirty-tex-self-test") == 0) {
            cpu_dirty_tex_self_test = true;
        } else if (std::strcmp(argv[i], "--cubemap-copy-self-test") == 0) {
            cubemap_copy_self_test = true;
        } else if (std::strcmp(argv[i], "--fence-self-test") == 0) {
            return TestFenceResults();
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_png = argv[++i];
        } else if (std::strcmp(argv[i], "--pass-dump") == 0) {
            pass_dump = true;
        } else if (std::strcmp(argv[i], "--pass-draws") == 0 && i + 1 < argc) {
            pass_draws_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect") == 0) {
            inspect_frame = true;
        } else if (std::strcmp(argv[i], "--inspect-pass") == 0 && i + 1 < argc) {
            inspect_pass_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect-cs") == 0 && i + 1 < argc) {
            inspect_cs_idx = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--inspect-fs") == 0 && i + 1 < argc) {
            inspect_fs_va = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strcmp(argv[i], "--reject") == 0 && i + 1 < argc) {
            reject_vas.push_back(std::strtoull(argv[++i], nullptr, 16));
        } else if (std::strcmp(argv[i], "--profile") == 0) {
            profile = true;
        } else if (std::strcmp(argv[i], "--subgroup-hmma") == 0) {
            subgroup_hmma = true;
        } else if (std::strcmp(argv[i], "--sw") == 0) {
            sw_llvmpipe = true;
        } else if (std::strcmp(argv[i], "--expect-nonblack") == 0) {
            expect_nonblack = true;
        } else if (std::strcmp(argv[i], "--expect-stable") == 0) {
            expect_stable = true;
        } else if (std::strcmp(argv[i], "--compare-targets") == 0) {
            compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--gpu-dm-mib") == 0 && i + 1 < argc) {
            char* end = nullptr;
            gpu_dm_mib = std::strtoull(argv[++i], &end, 10);
            if (!end || *end || gpu_dm_mib < 256 || gpu_dm_mib > 16384) {
                std::fprintf(stderr, "replay: --gpu-dm-mib expects 256..16384 MiB\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--mesh-reserve") == 0) {
            mesh_reserve = compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--depth-window") == 0 || std::strcmp(argv[i], "--color-window") == 0) {
            if (depth_window.count) return 1;
            depth_window.color = std::strcmp(argv[i], "--color-window") == 0;
            for (auto* field : {&depth_window.pass, &depth_window.first, &depth_window.step, &depth_window.count}) {
                if (++i >= argc) return 1;
                const char* end = argv[i] + std::strlen(argv[i]);
                const auto parsed = std::from_chars(argv[i], end, *field);
                if (parsed.ec != std::errc{} || parsed.ptr != end) return 1;
            }
            if (!depth_window.first || !depth_window.step || !depth_window.count || depth_window.count > 32) return 1;
            compare_targets = expect_stable = true;
        } else if (std::strcmp(argv[i], "--expect-complete") == 0) {
            expect_complete = true;
        } else if (std::strcmp(argv[i], "--coverage") == 0) {
            coverage = true;
        } else if (std::strcmp(argv[i], "--restored") == 0) {
            restored = true;
        } else if (std::strcmp(argv[i], "--expect-reference") == 0) {
            expect_reference = true;
        } else if (std::strcmp(argv[i], "--pass-compare") == 0) {
            compare_passes = true;
        } else if (std::strcmp(argv[i], "--reference-out") == 0 && i + 1 < argc) {
            ref_out = argv[++i];
        } else if (std::strcmp(argv[i], "--diff-out") == 0 && i + 1 < argc) {
            diff_out = argv[++i];
        } else if (std::strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) {
            manifest = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-pass-dir") == 0 && i + 1 < argc) {
            dump_pass_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long n = std::strtol(argv[++i], &end, 10);
            if (*end || n < 1 || n > 1000) return 2;
            repeat = static_cast<int>(n);
        } else if (std::strcmp(argv[i], "--repeat-live") == 0 && i + 1 < argc) {
            char* end = nullptr;
            const long n = std::strtol(argv[++i], &end, 10);
            if (*end || n < 2 || n > 100) return 2;
            repeat_live = static_cast<int>(n);
        } else if (std::strcmp(argv[i], "--repeat-live-max-mae") == 0 && i + 1 < argc) {
            char* end = nullptr;
            repeat_live_max_mae = std::strtod(argv[++i], &end);
            if (*end || repeat_live_max_mae < 0.0) return 2;
            repeat_live_mae_set = true;
        } else if (std::strcmp(argv[i], "--torture-aliasing") == 0) {
            torture_aliasing = true;
        } else if (std::strcmp(argv[i], "--from-stage1") == 0) {
            from_stage1 = true;
        } else if (std::strcmp(argv[i], "--no-history") == 0) {
            no_history = true;
        } else if (std::strcmp(argv[i], "--inspect-history") == 0) {
            inspect_history = true;
        } else if (std::strcmp(argv[i], "--verify-state-resources") == 0) {
            verify_resources = true;
        } else if (std::strcmp(argv[i], "--seq") == 0) {
            force_seq = true;
        } else if (argv[i][0] != '-' && !mframe_path) {
            mframe_path = argv[i];
        } else {
            std::fprintf(stderr, "replay: invalid argument %s\n", argv[i]);
            return 2;
        }
    }
    if (serial_ns_limit && (!vk_self_test || cpu_dirty_tex_self_test || history_self_test)) return 2;
    if (cpu_dirty_tex_self_test) return replay::RunCpuDirtyTexSelfTest(sw_llvmpipe);
    if (cubemap_copy_self_test) return replay::RunCubemapCopySelfTest(sw_llvmpipe);
    if (history_self_test) return replay::RunHistorySelfTest(sw_llvmpipe, ApplySequenceInputs);
    if (vk_self_test) {
        return RunVkMultiFrameSelfTest(sw_llvmpipe, serial_ns_limit);
    }
    restored |= expect_stable || expect_reference;
    if (repeat_live >= 2) {
        repeat = std::max(repeat, repeat_live);
        restored = false;
    }
    if (!mframe_path || (expect_stable && repeat < 2) ||
        (coverage && (expect_stable || expect_reference || expect_nonblack || compare_passes || diff_out))) {
        std::fprintf(stderr, "Usage: %s <capture.mframe|capture.mseq> [--out out.png] [--repeat N] [--repeat-live N] [--torture-aliasing] [--from-stage1] [--seq] [--expect-stable] [--compare-targets] [--depth-window pass first step count] [--mesh-reserve] [--gpu-dm-mib MiB] [--expect-complete] [--expect-nonblack] [--coverage] [--manifest file] [--restored] [--expect-reference] [--reference-out file] [--diff-out file] [--pass-compare] [--pass-dump] [--profile] [--subgroup-hmma] [--sw] | --self-test | --vk-self-test [--sw] [--serial-resolve-limit-ns N]\n", argv[0]);
        return 2;
    }
    if (sw_llvmpipe) {
        setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    }
    if (force_seq || gpu::IsMseqFile(mframe_path)) {
        if (torture_aliasing || (repeat > 1 && repeat != repeat_live)) {
            std::fprintf(stderr, "replay: sequence supports --repeat-live, not --repeat or --torture-aliasing\n");
            return 2;
        }
        const double limit = expect_stable ? 0.05 : (repeat_live_mae_set ? repeat_live_max_mae : -1.0);
        return RunMseqReplay(mframe_path, out_png, pass_dump, expect_nonblack,
                             expect_reference, from_stage1, subgroup_hmma, profile, reject_vas, verify_resources,
                             static_cast<size_t>(std::max(1, repeat_live)), limit);
    }

    const uint64_t t0 = platform::NowNs();
    gpu::MframeData mf;
    if (!gpu::LoadMframeFromFile(mframe_path, &mf)) {
        std::fprintf(stderr, "replay: failed to load %s\n", mframe_path);
        return 1;
    }
    std::printf("replay: loaded %s | f%llu passes=%u draws=%u comps=%u copies=%u gmmu=%u pages=%u ubo=%zu KiB\n",
                mframe_path, static_cast<unsigned long long>(mf.hdr.frame_num),
                mf.hdr.pass_count, mf.hdr.draw_count, mf.hdr.comp_count, mf.hdr.copy_count,
                mf.hdr.gmmu_count, mf.hdr.page_count, mf.ubo_slice.size() >> 10);
    if (!mf.stage1.Empty()) {
        size_t s1_words = 0u;
        for (const auto& pb : mf.stage1.pushbufs) s1_words += pb.words.size();
        std::printf("replay: stage1=yes channels=%zu pushbufs=%zu words=%zu\n",
                    mf.stage1.snapshot.channels.size(), mf.stage1.pushbufs.size(), s1_words);
    }
    if (from_stage1 && mf.stage1.Empty()) {
        std::fprintf(stderr, "replay: --from-stage1 requires Stage1 pushbuffer section in capture\n");
        return 1;
    }

    std::printf("replay: v%u flags=0x%x buffers=%zu inline=%zu spans=%zu queries=%zu\n",
                mf.hdr.version, mf.hdr.flags, mf.ssbo_patches.size(), mf.inline_data.size(), mf.spans.size(), mf.queries.size());
    if (mf.hdr.flags & gpu::kMframeSnapshotReadFailed) {
        std::fprintf(stderr, "replay: incomplete capture, guest snapshot read failed\n");
        return 1;
    }
    if (mf.hdr.version == 1 || mf.hdr.flags) {
        std::fprintf(stderr, "replay: incomplete capture, missing or capped input ranges\n");
    }
    const bool direct = mf.hdr.version == 4;
    if (compare_targets && !direct) {
        std::fprintf(stderr, "replay: --compare-targets requires a v4 capture\n");
        return 1;
    }
    if (depth_window.count && (depth_window.pass >= mf.passes.size() ||
        depth_window.first + uint64_t(depth_window.step) * (depth_window.count - 1) >=
            mf.passes[depth_window.pass].draw_count)) {
        std::fprintf(stderr, "replay: draw checkpoints must fall inside a single pass\n");
        return 1;
    }
    const uint64_t loaded_ns = platform::NowNs();
    std::printf("replay: capture=%.2f load=%.2f decompress+parse=%.2f ms\n", mf.capture_ns / 1e6,
                (loaded_ns - t0) / 1e6, mf.decompress_ms);
    if ((ref_out || diff_out || expect_reference || compare_passes) && mf.reference.empty()) {
        std::fprintf(stderr, "replay: no same-frame reference in this capture\n");
        return 1;
    }
    if (ref_out && !WritePng(ref_out, mf.reference.data(), 1920, 1080, mf.reference_format)) return 1;
    if (manifest && !replay::Manifest(manifest, mf)) return 1;
    const size_t uncovered = direct ? replay::Coverage(mf) : 0;
    // Sparse 256 GiB virtual fastmem arena (only populated pages consume physical RAM!)
    constexpr size_t kArenaSize = 0x4000000000ull;
    void* fm_raw = mmap(nullptr, kArenaSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (fm_raw == MAP_FAILED) {
        std::fprintf(stderr, "replay: mmap sparse fastmem failed\n");
        return 1;
    }
    auto* fastmem = static_cast<uint8_t*>(fm_raw);
    gpu::GmmuTable gmmu;
    for (const auto& m : mf.gmmu_maps) gmmu.AddMap(m, false);
    gmmu.BumpTlbEpoch();
    auto restore_pages = [&] {
        if (direct) {
            SeedReadOnlySsboPagesIntoFastmem(fastmem, kArenaSize, gmmu, mf.ssbo_patches);
        }
        for (const auto& pg : mf.pages) {
            if (pg.cpu_va >= 0x100000ull && pg.cpu_va <= kArenaSize - sizeof(pg.data)) {
                std::memcpy(fastmem + pg.cpu_va, pg.data, sizeof(pg.data));
            }
        }
        // A v4 GPU-written buffer view is independent of its guest CPU alias. A newer GPU
        // value must not replace a captured guest page containing different data.
        if (direct) {
            SeedCpuPatchSsboPagesIntoFastmem(fastmem, kArenaSize, gmmu, mf.ssbo_patches);
            return size_t{0};
        }
        // Persistent SSBOs can be newer than guest RAM. Split on every GMMU boundary.
        size_t missing = 0;
        for (const auto& b : mf.ssbo_patches) {
            for (size_t off = 0; off < b.data.size();) {
                uint64_t span = 0;
                const uint64_t cpu = gmmu.TranslateSpan(b.gpu_va + off, &span);
                size_t n = std::min<size_t>(span, b.data.size() - off);
                if (!n || cpu < 0x100000ull || cpu > kArenaSize - n) {
                    n = std::min<size_t>(4096 - ((b.gpu_va + off) & 4095), b.data.size() - off);
                    missing += n;
                } else {
                    std::memcpy(fastmem + cpu, b.data.data() + off, n);
                }
                off += n;
            }
        }
        return missing;
    };
    const size_t missing_bytes = restore_pages();
    if (missing_bytes) std::fprintf(stderr, "replay: %zu unmapped buffer bytes\n", missing_bytes);
    if (expect_complete && (mf.hdr.version == 1 || mf.hdr.flags || missing_bytes || uncovered)) {
        std::fprintf(stderr, "replay: input coverage check failed before rendering\n");
        munmap(fm_raw, kArenaSize);
        return 1;
    }

    if (coverage) {
        munmap(fm_raw, kArenaSize);
        return 0;
    }
    if (inspect_history) {
        auto dec_f11 = [](uint32_t v) -> float {
            uint32_t e = (v >> 6) & 0x1fu, m = v & 0x3fu;
            return (e == 0u) ? (m / 64.0f) * (1.0f / 16384.0f) : (1.0f + m / 64.0f) * std::ldexp(1.0f, int(e) - 15);
        };
        auto dec_f10 = [](uint32_t v) -> float {
            uint32_t e = (v >> 5) & 0x1fu, m = v & 0x1fu;
            return (e == 0u) ? (m / 32.0f) * (1.0f / 16384.0f) : (1.0f + m / 32.0f) * std::ldexp(1.0f, int(e) - 15);
        };
        std::printf("HISTORY records=%zu\n", mf.history.size());
        for (size_t hi = 0; hi < mf.history.size(); ++hi) {
            const auto& r = mf.history[hi];
            const auto& h = r.header;
            double mn = 1e30, mx = -1e30, sum = 0.0;
            size_t cnt = 0, nz = 0;
            if (h.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && r.data.size() >= 4u) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(r.data.data());
                const size_t n = r.data.size() / 4u;
                for (size_t k = 0; k < n; ++k) {
                    if (p[k] != 0u) ++nz;
                    float rgb[3] = {dec_f11(p[k] & 0x7ffu), dec_f11((p[k] >> 11) & 0x7ffu), dec_f10((p[k] >> 22) & 0x3ffu)};
                    for (float v : rgb) { if (v < mn) mn = v; if (v > mx) mx = v; sum += v; ++cnt; }
                }
            } else if (h.format == VK_FORMAT_R8G8B8A8_UNORM || h.format == VK_FORMAT_B8G8R8A8_UNORM || h.format == VK_FORMAT_R8_UNORM) {
                for (uint8_t b : r.data) {
                    if (b != 0u) ++nz;
                    double v = b / 255.0;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum += v;
                    ++cnt;
                }
            } else if (h.format == VK_FORMAT_R32_SFLOAT && r.data.size() >= 4u) {
                const float* p = reinterpret_cast<const float*>(r.data.data());
                const size_t n = r.data.size() / 4u;
                for (size_t k = 0; k < n; ++k) {
                    if (p[k] != 0.0f) ++nz;
                    if (std::isfinite(p[k])) {
                        if (p[k] < mn) mn = p[k];
                        if (p[k] > mx) mx = p[k];
                        sum += p[k];
                        ++cnt;
                    }
                }
            } else if (h.format == VK_FORMAT_R16G16B16A16_SFLOAT && r.data.size() >= 2u) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(r.data.data());
                const size_t n = r.data.size() / 2u;
                for (size_t k = 0; k < n; ++k) {
                    if (p[k] != 0u) ++nz;
                    uint32_t s = (p[k] >> 15) & 1u, e = (p[k] >> 10) & 0x1fu, m = p[k] & 0x3ffu;
                    float v = (e == 0u) ? (m / 1024.0f) * (1.0f / 16384.0f)
                            : (e == 31u) ? 0.0f : (1.0f + m / 1024.0f) * std::ldexp(1.0f, int(e) - 15);
                    if (s) v = -v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum += v;
                    ++cnt;
                }
            }
            if (h.mip <= 2u || mx > 50.0) {
                std::printf("  H[%zu] va=0x%llx kind=%u fmt=%u %ux%ux%u L=%u/%u mip=%u/%u tt=%u bytes=%zu nz=%zu min=%.4g max=%.4g avg=%.4g\n",
                            hi, (unsigned long long)h.gpu_va, h.kind, h.format, h.width, h.height, h.depth,
                            h.layer, h.layers, h.mip, h.mips, h.tex_type, r.data.size(), nz,
                            cnt ? mn : 0.0, cnt ? mx : 0.0, cnt ? (sum / double(cnt)) : 0.0);
            }
        }
        // Also inspect Cube TIC entries in tic_pool if present
        uint64_t tp = 0ull;
        for (const auto& dr : mf.draw_res) if (dr.tic_pool_va >= 0x100000ull) { tp = dr.tic_pool_va; break; }
        if (tp >= 0x100000ull) {
            std::printf("CUBE_TICS tic_pool=0x%llx\n", (unsigned long long)tp);
            for (uint32_t idx = 0; idx < 65536u; ++idx) {
                uint64_t span = 0;
                uint64_t cpu = gmmu.TranslateSpan(tp + uint64_t(idx) * 32ull, &span);
                if (cpu < 0x100000ull || cpu + 32ull > kArenaSize || span < 32ull) continue;
                uint32_t t[8];
                std::memcpy(t, fastmem + cpu, 32u);
                uint32_t hv = (t[2] >> 21) & 7u;
                uint32_t tt = (t[4] >> 23) & 0xfu;
                if (hv != 0u && (tt == 3u || tt == 8u || idx == 0x240u || idx == 0x36e3u)) {
                    uint64_t gva = (uint64_t(t[2] & 0xffffu) << 32) | t[1];
                    uint32_t w = (t[4] & 0xffffu) + 1u, h = (t[5] & 0xffffu) + 1u, d = ((t[5] >> 16) & 0x3fffu) + 1u;
                    uint32_t fmt = t[0] & 0x7fu, ct = (t[0] >> 7) & 7u, srgb = (t[4] >> 22) & 1u;
                    uint32_t mips = ((t[3] >> 28) & 0xfu) + 1u, minm = t[7] & 0xfu, maxm = (t[7] >> 4) & 0xfu;
                    std::printf("  TIC[0x%04x] gva=0x%llx tt=%u %ux%ux%u fmt=0x%02x ct=%u srgb=%u mips=%u(%u..%u) swiz=0x%03x\n",
                                idx, (unsigned long long)gva, tt, w, h, d, fmt, ct, srgb, mips, minm, maxm, (t[0] >> 19) & 0xfffu);
                }
            }
        }
        munmap(fm_raw, kArenaSize);
        return 0;
    }
    const uint64_t init_ns = platform::NowNs();
    if (inspect_pass_idx >= 0 && static_cast<size_t>(inspect_pass_idx) < mf.passes.size()) {
        const auto& pb = mf.passes[inspect_pass_idx];
        std::printf("INSPECT P[%d] rt=0x%llx(%ux%u,cnt=%u,fmt=0x%x) rts=[0x%llx,0x%llx,0x%llx,0x%llx] z=0x%llx dr=%u\n",
                    inspect_pass_idx, (unsigned long long)pb.rt_va, pb.width, pb.height,
                    pb.rt_count, pb.rt0_fmt,
                    (unsigned long long)pb.rt_vas[0], (unsigned long long)pb.rt_vas[1],
                    (unsigned long long)pb.rt_vas[2], (unsigned long long)pb.rt_vas[3],
                    (unsigned long long)pb.zeta_va, pb.draw_count);
        std::vector<uint32_t> js = {0u};
        if (pb.draw_count > 1u) {
            uint32_t prev_cm = UINT32_MAX;
            for (uint32_t k = 0; k < pb.draw_count; ++k) {
                const uint32_t cdi = pb.first_draw + k;
                const uint32_t cm = mf.draw_res[cdi].State().color_mask_packed;
                if (cm != prev_cm) {
                    std::printf("  CMASK_CHANGE d[%u] vs=0x%llx fs=0x%llx cmask=0x%08x df=0x%x st=0x%x\n",
                                k, (unsigned long long)mf.draws[cdi].vs_gpu_va,
                                (unsigned long long)mf.draws[cdi].fs_gpu_va, cm,
                                mf.draws[cdi].draw_flags, mf.draw_res[cdi].State().stencil_state);
                    prev_cm = cm;
                }
            }
            js.push_back(pb.draw_count - 1u);
        }
        if (inspect_fs_va != 0) {
            js.clear();
            for (uint32_t k = 0; k < pb.draw_count; ++k) {
                const uint32_t cdi = pb.first_draw + k;
                if (cdi < mf.draws.size() && (inspect_fs_va == 1ull || mf.draws[cdi].fs_gpu_va == inspect_fs_va)) {
                    js.push_back(k);
                }
            }
        }
        for (uint32_t j : js) {
            const uint32_t di = pb.first_draw + j;
            if (di >= mf.draws.size() || di >= mf.draw_res.size()) break;
            const auto& d = mf.draws[di];
            const auto& dr = mf.draw_res[di];
            const auto& st = dr.State();
            std::printf("  d[%u] di=%u vs=0x%llx fs=0x%llx topo=%u vc=%u ic=%u fv=%u idx=%u(fmt=0x%x,first=%u,va=0x%llx) ind=0x%llx(ssbo=%u,cnt=0x%llx,max=%u) bv=%d bias=%d df=0x%x\n",
                        j, di, (unsigned long long)d.vs_gpu_va, (unsigned long long)d.fs_gpu_va,
                        d.topology, d.vertex_count, d.instance_count, d.first_vertex,
                        dr.indexed ? 1u : 0u, dr.ib_format, dr.ib_first, (unsigned long long)dr.ib_gpu_va,
                        (unsigned long long)dr.indirect_gpu_va, dr.indirect_in_ssbo ? 1u : 0u,
                        (unsigned long long)dr.indirect_count_gpu_va, dr.indirect_max_draws,
                        dr.base_vertex, dr.vb_vertex_bias, d.draw_flags);
            if (dr.indirect_gpu_va >= 0x100000ull) {
                uint64_t ispan = 0;
                const uint64_t ic = gmmu.TranslateSpan(dr.indirect_gpu_va, &ispan);
                if (ic >= 0x100000ull && ic + 20ull < kArenaSize) {
                    uint32_t iw[5]{};
                    std::memcpy(iw, fastmem + ic, 20);
                    std::printf("    ind_ram=[%u,%u,%u,%d,%u]\n", iw[0], iw[1], iw[2], static_cast<int32_t>(iw[3]), iw[4]);
                }
            }
            std::printf("    vp=(%.1f,%.1f,%.1f,%.1f z=%.2f..%.2f) sc=(%d,%d,%u,%u) cmask=0x%08x st=0x%x bl0=0x%x\n",
                        st.vp_x, st.vp_y, st.vp_w, st.vp_h, st.vp_min_z, st.vp_max_z,
                        st.sc_x, st.sc_y, st.sc_w, st.sc_h, st.color_mask_packed, st.stencil_state, st.rt_blend[0]);
            std::printf("    attribs:");
            for (uint32_t a = 0; a < gpu::kMaxVtxAttribs; ++a) if (st.vtx_attrib_regs[a]) std::printf(" a%u=0x%08x", a, st.vtx_attrib_regs[a]);
            std::printf(" | vb_mask=0x%x inst=0x%x vb_ssbo=0x%x ib_ssbo=%u", dr.vb_valid_mask,
                        st.vb_instanced_mask, dr.vb_in_ssbo_mask, dr.ib_in_ssbo ? 1u : 0u);
            for (uint32_t s = 0; s < gpu::kMaxVbStreams; ++s) {
                if (dr.vb_gpu_va[s] != 0 || st.vb_stride[s] != 0) {
                    std::printf(" vb%u=0x%llx(str=%u,lim=%u)", s, (unsigned long long)dr.vb_gpu_va[s],
                                st.vb_stride[s], dr.vb_limit_bytes[s]);
                }
            }
            std::printf("\n");
            if (dr.vb_gpu_va[1] >= 0x100000ull) {
                uint64_t s1 = 0;
                const uint64_t c1 = gmmu.TranslateSpan(dr.vb_gpu_va[1], &s1);
                uint32_t v1_ram = 0xDEADBEEFu, v1_sl = 0xDEADBEEFu;
                if (c1 >= 0x100000ull && c1 + 4ull < kArenaSize) std::memcpy(&v1_ram, fastmem + c1, 4);
                for (const auto& sl : mf.vertex_slices) {
                    if (dr.host_vb_off[1] != UINT64_MAX && dr.host_vb_off[1] >= sl.gpu_va &&
                        dr.host_vb_off[1] - sl.gpu_va + 4ull <= sl.data.size()) {
                        std::memcpy(&v1_sl, sl.data.data() + (dr.host_vb_off[1] - sl.gpu_va), 4);
                        break;
                    }
                }
                std::printf("    vb1_val: gva=0x%llx ram=0x%08x(%u) vslice=0x%08x(%u) host_off=0x%llx\n",
                            (unsigned long long)dr.vb_gpu_va[1], v1_ram, v1_ram, v1_sl, v1_sl,
                            (unsigned long long)dr.host_vb_off[1]);
            }
            if (dr.vb_gpu_va[0] >= 0x100000ull && st.vb_stride[0] > 0u) {
                uint64_t vspan = 0;
                const uint64_t vcpu = gmmu.TranslateSpan(dr.vb_gpu_va[0], &vspan);
                if (vcpu >= 0x100000ull && vcpu + 256ull < kArenaSize) {
                    const uint32_t nv = std::min(d.vertex_count, 8u);
                    for (uint32_t v = 0; v < nv; ++v) {
                        const uint8_t* vp = fastmem + vcpu + v * st.vb_stride[0];
                        std::printf("    vb0[%u]:", v);
                        for (uint32_t k = 0; k + 4 <= st.vb_stride[0] && k < 32u; k += 4u) {
                            float f = 0.f; std::memcpy(&f, vp + k, 4);
                            uint32_t u = 0; std::memcpy(&u, vp + k, 4);
                            std::printf(" %.4f(0x%08x)", f, u);
                        }
                        std::printf("\n");
                    }
                }
            }
            if (dr.indexed && dr.ib_gpu_va >= 0x100000ull) {
                const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u || dr.ib_format == gpu::kIbWidenedFromU8) ? 1u : 2u);
                uint64_t ispan = 0;
                const uint64_t icpu = gmmu.TranslateSpan(dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz, &ispan);
                if (icpu >= 0x100000ull && icpu + 64ull < kArenaSize) {
                    std::printf("    ib(isz=%u):", isz);
                    for (uint32_t k = 0; k < std::min(d.vertex_count, 16u); ++k) {
                        uint32_t iv = 0;
                        if (isz == 1u) iv = fastmem[icpu + k];
                        else if (isz == 2u) { uint16_t t; std::memcpy(&t, fastmem + icpu + k * 2u, 2); iv = t; }
                        else std::memcpy(&iv, fastmem + icpu + k * 4u, 4);
                        std::printf(" %u", iv);
                    }
                    std::printf("\n");
                }
            }
            // Also inspect captured vertex_slices if host_vb_off/host_ib_off exist
            uint32_t ib_imx = 0u;
            for (const auto& sl : mf.vertex_slices) {
                if (dr.indexed && dr.host_ib_off != UINT64_MAX && dr.host_ib_off >= sl.gpu_va &&
                    dr.host_ib_off - sl.gpu_va + 8ull <= sl.data.size()) {
                    const size_t rel = static_cast<size_t>(dr.host_ib_off - sl.gpu_va);
                    const size_t avail = sl.data.size() - rel;
                    const uint8_t* ip = sl.data.data() + rel;
                    uint32_t imn = UINT32_MAX, imx = 0;
                    const uint32_t isz_v = (dr.ib_format == 2u) ? 4u : 2u;
                    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(d.vertex_count, avail / isz_v));
                    for (uint32_t k = 0; k < cnt; ++k) {
                        uint32_t iv = 0;
                        if (isz_v == 2u) { uint16_t t; std::memcpy(&t, ip + k * 2u, 2); iv = t; }
                        else std::memcpy(&iv, ip + k * 4u, 4);
                        if (iv < imn) imn = iv;
                        if (iv > imx) imx = iv;
                    }
                    ib_imx = imx;
                    std::printf("    vslice ib(off=0x%llx,fmt=0x%x,avail=%zu,cnt=%u/%u): min=%u max=%u (need_vb=%uB)\n",
                                (unsigned long long)dr.host_ib_off, dr.ib_format, avail, cnt, d.vertex_count,
                                imn, imx, (imx + 1u) * st.vb_stride[0]);
                    for (const auto& sp : mf.ssbo_patches) {
                        if (dr.ib_gpu_va >= sp.gpu_va && dr.ib_gpu_va + 8u <= sp.gpu_va + sp.data.size()) {
                            const size_t srel = static_cast<size_t>(dr.ib_gpu_va - sp.gpu_va);
                            const size_t savail = sp.data.size() - srel;
                            const uint8_t* sip = sp.data.data() + srel;
                            uint32_t smn = UINT32_MAX, smx = 0, sdiff = 0;
                            const uint32_t scnt = static_cast<uint32_t>(std::min<size_t>(cnt, savail / isz_v));
                            for (uint32_t k = 0; k < scnt; ++k) {
                                uint32_t siv = 0, viv = 0;
                                if (isz_v == 2u) {
                                    uint16_t t1, t2;
                                    std::memcpy(&t1, sip + k * 2u, 2); siv = t1;
                                    std::memcpy(&t2, ip + k * 2u, 2); viv = t2;
                                } else {
                                    std::memcpy(&siv, sip + k * 4u, 4);
                                    std::memcpy(&viv, ip + k * 4u, 4);
                                }
                                if (siv < smn) smn = siv;
                                if (siv > smx) smx = siv;
                                if (siv != viv) ++sdiff;
                            }
                            std::printf("      !!! IB OVERLAPPED BY SSBO PATCH gva=0x%llx+0x%zx sz=%zu fl=0x%x: min=%u max=%u DIFF=%u/%u !!!\n",
                                        (unsigned long long)sp.gpu_va, srel, sp.data.size(), sp.flags, smn, smx, sdiff, scnt);
                        }
                    }
                }
            }
            for (const auto& sl : mf.vertex_slices) {
                if (dr.host_vb_off[0] != UINT64_MAX && dr.host_vb_off[0] >= sl.gpu_va &&
                    dr.host_vb_off[0] - sl.gpu_va + 48ull <= sl.data.size()) {
                    const size_t rel = static_cast<size_t>(dr.host_vb_off[0] - sl.gpu_va);
                    const size_t avail = sl.data.size() - rel;
                    const uint8_t* vp = sl.data.data() + rel;
                    std::printf("    vslice vb0(off=0x%llx,avail=%zu,sl_sz=%zu):",
                                (unsigned long long)dr.host_vb_off[0], avail, sl.data.size());
                    for (uint32_t k = 0; k < 12u; ++k) {
                        float f = 0.f; std::memcpy(&f, vp + k * 4u, 4);
                        std::printf(" %.3f", f);
                    }
                    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
                    uint32_t nchk = static_cast<uint32_t>(std::min<size_t>(avail / 12u, ib_imx ? (ib_imx + 1u) : 20000u));
                    uint32_t bad_v = UINT32_MAX, bad_cnt = 0;
                    for (uint32_t v = 0; v < nchk; ++v) {
                        float p[3]; std::memcpy(p, vp + v * 12u, 12);
                        if (!(std::fabs(p[0]) < 1e6f && std::fabs(p[1]) < 1e6f && std::fabs(p[2]) < 1e6f)) {
                            if (bad_v == UINT32_MAX) bad_v = v;
                            ++bad_cnt;
                        }
                        for (int c = 0; c < 3; ++c) { if (p[c] < mn[c]) mn[c] = p[c]; if (p[c] > mx[c]) mx[c] = p[c]; }
                    }
                    std::printf(" | bbox(n=%u)=[%.1f..%.1f, %.1f..%.1f, %.1f..%.1f] bad=%u(first=%u@+0x%x)\n",
                                nchk, mn[0], mx[0], mn[1], mx[1], mn[2], mx[2], bad_cnt, bad_v, bad_v == UINT32_MAX ? 0u : bad_v * 12u);
                    // Print GMMU spans across vb0!
                    uint64_t off_g = 0;
                    uint32_t nsp = 0;
                    while (off_g < static_cast<uint64_t>(nchk) * 12ull && nsp < 8u) {
                        uint64_t sp = 0;
                        const uint64_t scpu = gmmu.TranslateSpan(dr.vb_gpu_va[0] + off_g, &sp);
                        std::printf("      gmmu_vb0[+0x%llx]: gva=0x%llx -> cpu=0x%llx span=0x%llx\n",
                                    (unsigned long long)off_g, (unsigned long long)(dr.vb_gpu_va[0] + off_g),
                                    (unsigned long long)scpu, (unsigned long long)sp);
                        if (sp == 0) break;
                        off_g += sp;
                        ++nsp;
                    }
                }
            }
            if (dr.host_vb_off[0] == UINT64_MAX && dr.vb_gpu_va[0] >= 0x100000ull) {
                std::printf("    NOTE: host_vb_off[0] == UINT64_MAX!\n");
            }
            // Dump VS cb[2] and cb[3] raw hex + SSBO descriptors!
            if (dr.cbufs) {
                const uint64_t ubo_sb = mf.hdr.orig_ubo_base + mf.hdr.ubo_slot_start;
                for (uint32_t cbs : {2u, 3u}) {
                    if ((dr.cbufs->present_mask[0] & (1u << cbs)) == 0u) continue;
                    const auto& ce3 = dr.cbufs->Entry(0, cbs);
                    const uint8_t* u3 = nullptr;
                    size_t u3_sz = 0;
                    if ((dr.cbufs->valid_mask[0] & (1u << cbs)) && ce3.host_va >= ubo_sb &&
                        ce3.host_va - ubo_sb < mf.ubo_slice.size()) {
                        u3 = mf.ubo_slice.data() + (ce3.host_va - ubo_sb);
                        u3_sz = mf.ubo_slice.size() - (ce3.host_va - ubo_sb);
                    } else if ((dr.cbufs->guest_mask[0] & (1u << cbs)) && ce3.guest_va >= 0x100000ull) {
                        uint64_t usp = 0;
                        const uint64_t ucpu = gmmu.TranslateSpan(ce3.guest_va, &usp);
                        if (ucpu >= 0x100000ull && usp >= 0x50u) { u3 = fastmem + ucpu; u3_sz = usp; }
                    }
                    if (!u3 || u3_sz < 0x50u) continue;
                    std::printf("    vs_cb%u_hex(gva=0x%llx):", cbs, (unsigned long long)ce3.guest_va);
                    for (uint32_t k = 0; k < 20u; ++k) {
                        uint32_t w; std::memcpy(&w, u3 + k * 4u, 4);
                        std::printf(" %08x", w);
                    }
                    std::printf("\n");
                    for (uint32_t off : {0x10u, 0x18u, 0x20u, 0x28u, 0x30u, 0x38u}) {
                        uint64_t sgva = 0; uint32_t ssz = 0;
                        std::memcpy(&sgva, u3 + off, 8); std::memcpy(&ssz, u3 + off + 8, 4);
                        if (sgva < 0x100000ull || sgva >= 0x10000000000ull) continue;
                        int p_idx = -1;
                        for (size_t pi = 0; pi < mf.ssbo_patches.size(); ++pi) {
                            const auto& sp = mf.ssbo_patches[pi];
                            if (sp.flags & gpu::kStorageCpuPatch) continue;
                            if (sgva >= sp.gpu_va && sgva < sp.gpu_va + sp.data.size()) { p_idx = (int)pi; break; }
                        }
                        uint32_t nz_p = 0, nz_r = 0;
                        uint32_t w0[4]{}, w_mid[4]{};
                        if (p_idx >= 0) {
                            const auto& sp = mf.ssbo_patches[p_idx];
                            const size_t rel = (size_t)(sgva - sp.gpu_va);
                            for (size_t k = rel; k + 4 <= sp.data.size() && k < rel + 65536; k += 4) {
                                uint32_t v; std::memcpy(&v, sp.data.data() + k, 4); if (v) ++nz_p;
                            }
                            if (rel + 16 <= sp.data.size()) std::memcpy(w0, sp.data.data() + rel, 16);
                            if (rel + 533 * 4 + 16 <= sp.data.size()) std::memcpy(w_mid, sp.data.data() + rel + 533 * 4, 16);
                        }
                        uint64_t rspan = 0; uint64_t rcpu = gmmu.TranslateSpan(sgva, &rspan);
                        if (rcpu >= 0x100000ull && rcpu + 65536 < kArenaSize) {
                            for (size_t k = 0; k < 65536 && k < rspan; k += 4) {
                                uint32_t v; std::memcpy(&v, fastmem + rcpu + k, 4); if (v) ++nz_r;
                            }
                        }
                        std::printf("    vs_cb%u+0x%02x: gva=0x%llx sz=%u patch=%d(fl=0x%x,psz=%zu,nz64k=%u) ram_nz64k=%u w0=[%08x %08x %08x %08x] w533=[%08x %08x %08x %08x]\n",
                                    cbs, off, (unsigned long long)sgva, ssz, p_idx,
                                    p_idx >= 0 ? mf.ssbo_patches[p_idx].flags : 0u,
                                    p_idx >= 0 ? mf.ssbo_patches[p_idx].data.size() : size_t{0},
                                    nz_p, nz_r, w0[0], w0[1], w0[2], w0[3], w_mid[0], w_mid[1], w_mid[2], w_mid[3]);
                        if (off == 0x20u && p_idx >= 0 && (dr.cbufs->present_mask[0] & (1u << 5u))) {
                            const auto& ce5 = dr.cbufs->Entry(0, 5);
                            const uint8_t* u5 = nullptr; size_t u5_sz = 0;
                            if ((dr.cbufs->valid_mask[0] & (1u << 5u)) && ce5.host_va >= ubo_sb && ce5.host_va - ubo_sb < mf.ubo_slice.size()) {
                                u5 = mf.ubo_slice.data() + (ce5.host_va - ubo_sb); u5_sz = mf.ubo_slice.size() - (ce5.host_va - ubo_sb);
                            } else if ((dr.cbufs->guest_mask[0] & (1u << 5u)) && ce5.guest_va >= 0x100000ull) {
                                uint64_t sp5 = 0; const uint64_t c5p = gmmu.TranslateSpan(ce5.guest_va, &sp5);
                                if (c5p >= 0x100000ull && sp5 >= 64u) { u5 = fastmem + c5p; u5_sz = sp5; }
                            }
                            std::printf("      [CB5] gva=0x%llx sz=%u valid=%u guest=%u host_va=0x%llx hex:",
                                        (unsigned long long)ce5.guest_va, ce5.size,
                                        (dr.cbufs->valid_mask[0] >> 5) & 1u, (dr.cbufs->guest_mask[0] >> 5) & 1u,
                                        (unsigned long long)ce5.host_va);
                            if (u5 && u5_sz >= 64u) {
                                for (uint32_t k = 0; k < 16u; ++k) {
                                    uint32_t w; std::memcpy(&w, u5 + k * 4u, 4);
                                    std::printf(" %08x", w);
                                }
                            }
                            std::printf("\n");
                            for (size_t pi = 0; pi < mf.ssbo_patches.size(); ++pi) {
                                const auto& sp5 = mf.ssbo_patches[pi];
                                if (sp5.flags & gpu::kStorageCpuPatch) continue;
                                if (ce5.guest_va >= sp5.gpu_va && ce5.guest_va < sp5.gpu_va + sp5.data.size()) {
                                    std::printf("      [CB5 SSBO HIT] pi=%zu gva=0x%llx sz=%zu fl=0x%x\n",
                                                pi, (unsigned long long)sp5.gpu_va, sp5.data.size(), sp5.flags);
                                }
                            }
                            uint32_t soa_stride = 0;
                            if (u5 && u5_sz >= 48u) std::memcpy(&soa_stride, u5 + 40u, 4);
                            const auto& sp = mf.ssbo_patches[p_idx];
                            const size_t rel = (size_t)(sgva - sp.gpu_va);
                            std::printf("      [SOA] c5[10]=%u sp_sz=%zu rel=%zu\n", soa_stride, sp.data.size(), rel);
                            if (soa_stride == 0u) soa_stride = 1024u;
                            for (uint32_t iid : {0u, 264u, 279u}) {
                                for (uint32_t pl = 0; pl < 4u; ++pl) {
                                    const size_t bo = rel + static_cast<size_t>(iid + pl * soa_stride) * 16u;
                                    if (bo + 16u <= sp.data.size()) {
                                        uint32_t rw[4]; float rf[4];
                                        std::memcpy(rw, sp.data.data() + bo, 16);
                                        std::memcpy(rf, sp.data.data() + bo, 16);
                                        std::printf("      [SOA iid=%u pl=%u @+0x%zx] hex=[%08x %08x %08x %08x] flt=[%.3f %.3f %.3f %.3f]\n",
                                                    iid, pl, bo, rw[0], rw[1], rw[2], rw[3], rf[0], rf[1], rf[2], rf[3]);
                                    }
                                }
                            }
                        }
                        if (off == 0x30u && p_idx >= 0) {
                            const auto& sp2 = mf.ssbo_patches[p_idx];
                            const size_t rel2 = (size_t)(sgva - sp2.gpu_va);
                            // Also find ssbo0 and ssbo1 patches + c4 view matrix + c0[401] + vb1
                            uint64_t g0 = 0, g1 = 0;
                            std::memcpy(&g0, u3 + 0x10u, 8); std::memcpy(&g1, u3 + 0x20u, 8);
                            const gpu::MframeData::SsboPatch* p0 = nullptr; const gpu::MframeData::SsboPatch* p1 = nullptr;
                            for (const auto& sp : mf.ssbo_patches) {
                                if (sp.flags & gpu::kStorageCpuPatch) continue;
                                if (!p0 && g0 >= sp.gpu_va && g0 < sp.gpu_va + sp.data.size()) p0 = &sp;
                                if (!p1 && g1 >= sp.gpu_va && g1 < sp.gpu_va + sp.data.size()) p1 = &sp;
                            }
                            auto get_cb = [&](uint32_t slot, const uint8_t** out_p, size_t* out_sz) {
                                *out_p = nullptr; *out_sz = 0;
                                if ((dr.cbufs->present_mask[0] & (1u << slot)) == 0u) return;
                                const auto& ce = dr.cbufs->Entry(0, slot);
                                if ((dr.cbufs->valid_mask[0] & (1u << slot)) && ce.host_va >= ubo_sb && ce.host_va - ubo_sb < mf.ubo_slice.size()) {
                                    *out_p = mf.ubo_slice.data() + (ce.host_va - ubo_sb); *out_sz = mf.ubo_slice.size() - (ce.host_va - ubo_sb);
                                } else if ((dr.cbufs->guest_mask[0] & (1u << slot)) && ce.guest_va >= 0x100000ull) {
                                    uint64_t usp = 0; const uint64_t uc = gmmu.TranslateSpan(ce.guest_va, &usp);
                                    if (uc >= 0x100000ull) { *out_p = fastmem + uc; *out_sz = usp; }
                                }
                            };
                            const uint8_t *u0 = nullptr, *u4 = nullptr, *u5 = nullptr;
                            size_t s0 = 0, s4 = 0, s5 = 0;
                            get_cb(0, &u0, &s0); get_cb(4, &u4, &s4); get_cb(5, &u5, &s5);
                            uint32_t c0_401 = 0, soa_str = 1024u, vb1_v = 0;
                            if (u0 && s0 >= 402u * 4u) std::memcpy(&c0_401, u0 + 401u * 4u, 4);
                            if (u5 && s5 >= 44u) std::memcpy(&soa_str, u5 + 40u, 4);
                            for (const auto& sl : mf.vertex_slices) {
                                if (dr.host_vb_off[1] != UINT64_MAX && dr.host_vb_off[1] >= sl.gpu_va &&
                                    dr.host_vb_off[1] - sl.gpu_va + 4ull <= sl.data.size()) {
                                    std::memcpy(&vb1_v, sl.data.data() + (dr.host_vb_off[1] - sl.gpu_va), 4); break;
                                }
                            }
                            float pvt_hi[3]{}, pvt_lo[3]{}, vp_m[16]{};
                            if (u4 && s4 >= 296u * 4u) {
                                std::memcpy(vp_m, u4, 64);
                                std::memcpy(pvt_hi, u4 + 288u * 4u, 12);
                                std::memcpy(pvt_lo, u4 + 292u * 4u, 12);
                            }
                            std::printf("      [XFORM] vb1=%u c0[401]=%u soa=%u pvt_hi=(%.1f,%.1f,%.1f) pvt_lo=(%.1f,%.1f,%.1f)\n",
                                        vb1_v, c0_401, soa_str, pvt_hi[0], pvt_hi[1], pvt_hi[2], pvt_lo[0], pvt_lo[1], pvt_lo[2]);
                            if (j == 1u) {
                                std::printf("      [PRIM_MAP sz=%zu]:\n", sp2.data.size());
                                uint32_t np = static_cast<uint32_t>(sp2.data.size() / 672u);
                                for (uint32_t pid = 0; pid < np; ++pid) {
                                    const size_t bo = rel2 + static_cast<size_t>(pid) * 672u;
                                    if (bo + 672u > sp2.data.size()) break;
                                    uint32_t nz = 0;
                                    for (size_t k = 0; k < 672u; k += 4u) {
                                        uint32_t v; std::memcpy(&v, sp2.data.data() + bo + k, 4);
                                        if (v) ++nz;
                                    }
                                    if (nz == 0u) {
                                        std::printf("        ZERO pid=0x%x (off=0x%zx..0x%zx)\n", pid, bo, bo + 672u);
                                    }
                                }
                                std::printf("      [PRIM_PAGES]:");
                                for (size_t pg = 0; pg * 4096u < sp2.data.size(); ++pg) {
                                    uint32_t nz = 0;
                                    for (size_t k = pg * 4096u; k < std::min(sp2.data.size(), (pg + 1) * 4096u); k += 4u) {
                                        uint32_t v; std::memcpy(&v, sp2.data.data() + k, 4);
                                        if (v) ++nz;
                                    }
                                    if (nz == 0u) std::printf(" P%zu(0x%zx)=0", pg, pg * 4096u);
                                }
                                std::printf("\n");
                            }
                            for (uint32_t inst = 0; inst < d.instance_count && inst < 8u && p0 && p1; ++inst) {
                                const uint32_t idx0 = vb1_v + c0_401 + inst;
                                const size_t o0 = (size_t)(g0 - p0->gpu_va) + static_cast<size_t>(idx0) * 4u;
                                if (o0 + 4u > p0->data.size()) continue;
                                uint32_t raw_iid = 0; std::memcpy(&raw_iid, p0->data.data() + o0, 4);
                                const uint32_t iid = raw_iid & 0xFFFFFFu;
                                const size_t o1 = (size_t)(g1 - p1->gpu_va) + static_cast<size_t>(iid) * 16u;
                                if (o1 + 16u > p1->data.size()) continue;
                                uint32_t hdr0 = 0; std::memcpy(&hdr0, p1->data.data() + o1, 4);
                                const uint32_t pid = hdr0 & 0xFFFFFu;
                                float r0[4]{}, r1[4]{}, r2[4]{}, ppos[4]{};
                                auto rd4 = [&](size_t pl, float out[4]) {
                                    const size_t bo = (size_t)(g1 - p1->gpu_va) + static_cast<size_t>(iid + pl * soa_str) * 16u;
                                    if (bo + 16u <= p1->data.size()) std::memcpy(out, p1->data.data() + bo, 16);
                                };
                                rd4(1, r0); rd4(2, r1); rd4(3, r2);
                                const size_t po = rel2 + static_cast<size_t>(pid) * 672u + 16u;
                                if (po + 16u <= sp2.data.size()) std::memcpy(ppos, sp2.data.data() + po, 16);
                                const float tw[3] = {ppos[0] + pvt_hi[0] + pvt_lo[0] + r0[3],
                                                     ppos[1] + pvt_hi[1] + pvt_lo[1] + r1[3],
                                                     ppos[2] + pvt_hi[2] + pvt_lo[2] + r2[3]};
                                float cp[4]{};
                                for (int k = 0; k < 4; ++k)
                                    cp[k] = tw[0] * vp_m[k] + tw[1] * vp_m[4 + k] + tw[2] * vp_m[8 + k] + vp_m[12 + k];
                                std::printf("      [INST %u] idx0=%u raw=0x%08x iid=%u hdr=0x%08x pid=0x%x ppos=(%.1f,%.1f,%.1f) tw=(%.1f,%.1f,%.1f) ndc=(%.2f,%.2f,%.3f w=%.1f)\n",
                                            inst, idx0, raw_iid, iid, hdr0, pid, ppos[0], ppos[1], ppos[2],
                                            tw[0], tw[1], tw[2], cp[3] ? cp[0]/cp[3] : 0.f, cp[3] ? cp[1]/cp[3] : 0.f, cp[3] ? cp[2]/cp[3] : 0.f, cp[3]);
                            }
                        }
                    }
                }
            }
            for (const auto& b : mf.bindings) {
                if (b.compute == 0u && b.index == di) {
                    std::printf("    MFRAME_BINDING: b=%u type=%u gva=0x%llx key=0x%llx sz=%u fb=%u src=0x%llx\n",
                                b.binding, b.type, (unsigned long long)b.gpu_va, (unsigned long long)b.key,
                                b.size, b.fallback, (unsigned long long)b.source);
                }
            }
            // Dump TICs referenced in FS tex_cb_slot (slot 2)
            const uint32_t tslot = 2u;
            uint64_t tic_span = 0;
            const uint64_t tic_cpu = gmmu.TranslateSpan(dr.tic_pool_va, &tic_span);
            const uint64_t ubo_slice_base = mf.hdr.orig_ubo_base + mf.hdr.ubo_slot_start;
            if (dr.cbufs) {
                for (uint32_t st = 0; st < 2u; ++st) {
                for (uint32_t cbi = 0; cbi < 8u; ++cbi) {
                    if ((dr.cbufs->present_mask[st] & (1u << cbi)) == 0u) continue;
                    const auto& ce = dr.cbufs->Entry(st, cbi);
                    const uint8_t* vp = nullptr;
                    size_t vsz = 0;
                    if ((dr.cbufs->valid_mask[st] & (1u << cbi)) != 0u &&
                        ce.host_va >= ubo_slice_base && ce.host_va - ubo_slice_base < mf.ubo_slice.size()) {
                        vp = mf.ubo_slice.data() + (ce.host_va - ubo_slice_base);
                        vsz = mf.ubo_slice.size() - (ce.host_va - ubo_slice_base);
                    } else if ((dr.cbufs->guest_mask[st] & (1u << cbi)) != 0u && ce.guest_va >= 0x100000ull) {
                        uint64_t vsp = 0;
                        const uint64_t vcpu = gmmu.TranslateSpan(ce.guest_va, &vsp);
                        if (vcpu >= 0x100000ull && vsp >= 16u) { vp = fastmem + vcpu; vsz = vsp; }
                    }
                    if (vp && vsz >= 16u) {
                        if (st == 1 && cbi == 4 && vsz >= 1200u * 4u) {
                            const uint32_t idxs[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,122,123,264,265,266,267,268,269,270,271,276,277,278,556,557,574,609,640,946,1021,1031,1182,1197,1199};
                            std::printf("    fs_cb[4] all40:");
                            for (uint32_t idx : idxs) {
                                float f = 0.f; uint32_t u = 0;
                                std::memcpy(&f, vp + idx * 4u, 4); std::memcpy(&u, vp + idx * 4u, 4);
                                std::printf(" [%u]=%.4g(0x%x)", idx, f, u);
                            }
                            std::printf("\n");
                        }
                        const uint32_t nwords = (st == 1 && cbi == 5) ? 32u : 8u;
                        std::printf("    %s_cb[%u]:", st == 0 ? "vs" : "fs", cbi);
                        for (uint32_t k = 0; k < nwords && (k + 1u) * 4u <= vsz; ++k) {
                            float f = 0.f; uint32_t u = 0; std::memcpy(&f, vp + k * 4u, 4); std::memcpy(&u, vp + k * 4u, 4);
                            if (st == 1 && cbi == 5) std::printf(" %.3f(0x%x)", f, u);
                            else std::printf(" %.4f", f);
                        }
                        std::printf("\n");
                    }
                }
                }
            }
            std::printf("    tic_pool=0x%llx(cpu=0x%llx) tslot=%u pm1=0x%x vm1=0x%x gm1=0x%x\n",
                        (unsigned long long)dr.tic_pool_va, (unsigned long long)tic_cpu, tslot,
                        dr.cbufs ? dr.cbufs->present_mask[1] : 0u,
                        dr.cbufs ? dr.cbufs->valid_mask[1] : 0u,
                        dr.cbufs ? dr.cbufs->guest_mask[1] : 0u);
            const uint32_t tslot_eff = (dr.cbufs && (dr.cbufs->present_mask[1] & (1u << tslot)) == 0u &&
                                        (dr.cbufs->present_mask[1] & (1u << 3u)) != 0u) ? 3u : tslot;
            for (uint32_t st_i = 0u; st_i < 2u; ++st_i) {
            if (dr.cbufs && (dr.cbufs->present_mask[st_i] & (1u << tslot_eff)) != 0u && tic_cpu >= 0x100000ull) {
                const auto& ce = dr.cbufs->Entry(st_i, tslot_eff);
                const uint8_t* cptr = nullptr;
                size_t csz = 0;
                if ((dr.cbufs->valid_mask[st_i] & (1u << tslot_eff)) != 0u &&
                    ce.host_va >= ubo_slice_base &&
                    ce.host_va - ubo_slice_base < mf.ubo_slice.size()) {
                    cptr = mf.ubo_slice.data() + (ce.host_va - ubo_slice_base);
                    csz = mf.ubo_slice.size() - (ce.host_va - ubo_slice_base);
                } else if ((dr.cbufs->guest_mask[st_i] & (1u << tslot_eff)) != 0u && ce.guest_va >= 0x100000ull) {
                    uint64_t csp = 0;
                    const uint64_t ccpu = gmmu.TranslateSpan(ce.guest_va, &csp);
                    if (ccpu >= 0x100000ull && csp >= 64u) { cptr = fastmem + ccpu; csz = csp; }
                }
                if (cptr) {
                    const uint32_t w_start = (tslot_eff == 3u) ? 0u : 8u;
                    const uint32_t w_end = (st_i == 0u) ? 16u : 32u;
                    for (uint32_t w = w_start; w < w_end && (w + 1u) * 4u <= csz; w += 2u) {
                        uint32_t h = 0; std::memcpy(&h, cptr + w * 4u, 4);
                        const uint32_t tidx = h & 0xFFFFFu;
                        if (tidx == 0u || tidx >= 1048576u) continue;
                        uint32_t tic[8]{};
                        uint64_t te_span = 0;
                        const uint64_t te_cpu = gmmu.TranslateSpan(dr.tic_pool_va + static_cast<uint64_t>(tidx) * 32ull, &te_span);
                        if (te_cpu >= 0x100000ull && te_cpu < kArenaSize - 32u) {
                            std::memcpy(tic, fastmem + te_cpu, 32);
                        }
                        const uint64_t tgva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                        const uint32_t tw = (tic[4] & 0xFFFFu) + 1u;
                        const uint32_t th = (tic[5] & 0xFFFFu) + 1u;
                        const uint32_t td = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                        const uint32_t tt = (tic[4] >> 23) & 0xFu;
                        const uint32_t tf = tic[0] & 0x7Fu;
                        const uint32_t hv = (tic[2] >> 21) & 7u;
                        const uint32_t sw = (tic[0] >> 19) & 0xFFFu;
                        const uint32_t ct = (tic[0] >> 7) & 7u;
                        const uint32_t srgb = (tic[4] >> 22) & 1u;
                        const uint32_t bh = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t pitch = (tic[3] & 0xFFFFu) << 5;
                        const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
                        uint32_t nz = 0;
                        uint64_t tspan = 0;
                        const uint64_t tcpu = gmmu.TranslateSpan(tgva, &tspan);
                        if (tcpu >= 0x100000ull && tspan > 0u) {
                            const size_t chk = std::min<size_t>(tspan, 65536u);
                            for (size_t k = 0; k < chk; ++k) if (fastmem[tcpu + k] != 0) ++nz;
                        }
                        int hist_match = -1;
                        size_t hist_bytes = 0, hist_nz = 0;
                        uint32_t hist_vtype = 99u;
                        for (size_t hi = 0; hi < mf.textures.size(); ++hi) {
                            if (mf.textures[hi].descriptor.image.gpu_va == tgva) {
                                hist_match = static_cast<int>(hi);
                                hist_vtype = mf.textures[hi].descriptor.view_type;
                                for (const auto& s : mf.textures[hi].stripes) {
                                    hist_bytes += s.data.size();
                                    for (uint8_t b : s.data) if (b != 0) ++hist_nz;
                                }
                                break;
                            }
                        }
                        int rt_hist = -1;
                        uint32_t rt_kind = 0, rt_fmt = 0, rt_w = 0, rt_h = 0, rt_slot = 0;
                        uint64_t rt_f = 0, rt_luf = 0, rt_lrf = 0;
                        size_t rt_bytes = 0, rt_nz = 0;
                        for (size_t hi = 0; hi < mf.history.size(); ++hi) {
                            if (mf.history[hi].header.gpu_va == tgva) {
                                if (rt_hist < 0) {
                                    rt_hist = static_cast<int>(hi);
                                    const auto& hh = mf.history[hi].header;
                                    rt_kind = hh.kind; rt_fmt = hh.format; rt_w = hh.width; rt_h = hh.height;
                                    rt_slot = hh.slot; rt_f = hh.frame; rt_luf = hh.last_used_frame; rt_lrf = hh.last_render_frame;
                                }
                                rt_bytes += mf.history[hi].data.size();
                                for (uint8_t b : mf.history[hi].data) if (b != 0) ++rt_nz;
                            }
                        }
                        const uint32_t norm = (tic[5] >> 31) & 1u;
                        std::printf("    cb[%u][%u]+0x%02x h=0x%08x tic=0x%x gva=0x%llx %ux%ux%u tt=%u norm=%u fmt=0x%02x ct=%u srgb=%u hv=%u bh=%u pitch=%u mips=%u swiz=0x%03x nz64k=%u hist=%d(vt=%u,%zuB,nz=%zu) rt=%d(k=%u,sl=%u,%ux%u,vkf=%u,f=%llu,luf=%llu,lrf=%llu,%zuB,nz=%zu)\n",
                                    st_i, tslot, w * 4u, h, tidx, (unsigned long long)tgva, tw, th, td, tt, norm, tf, ct, srgb, hv, bh, pitch, max_mip, sw, nz, hist_match, hist_vtype, hist_bytes, hist_nz, rt_hist, rt_kind, rt_slot, rt_w, rt_h, rt_fmt, (unsigned long long)rt_f, (unsigned long long)rt_luf, (unsigned long long)rt_lrf, rt_bytes, rt_nz);
                        if (hist_match >= 0 && hist_bytes <= 16 && static_cast<size_t>(hist_match) < mf.textures.size() &&
                            !mf.textures[hist_match].stripes.empty() && mf.textures[hist_match].stripes[0].data.size() >= 4) {
                            const auto& td4 = mf.textures[hist_match].stripes[0].data;
                            std::printf("      tex_bytes[0..3]=%02x %02x %02x %02x\n", td4[0], td4[1], td4[2], td4[3]);
                        }
                    }
                }
            }
            }
        }
        return 0;
    }
    if (inspect_cs_idx >= 0 && static_cast<size_t>(inspect_cs_idx) < mf.computes.size()) {
        const auto& cp = mf.computes[inspect_cs_idx];
        const uint64_t ubo_slice_base = mf.hdr.orig_ubo_base + mf.hdr.ubo_slot_start;
        std::printf("CS[%d] bp=%u code=0x%llx grid=(%u,%u,%u) blk=(%u,%u,%u) smem=%u ind=0x%llx cbuf_mask=0x%x\n",
                    inspect_cs_idx, cp.before_pass_index, (unsigned long long)cp.code_va,
                    cp.grid[0], cp.grid[1], cp.grid[2], cp.block[0], cp.block[1], cp.block[2],
                    cp.shared_mem, (unsigned long long)cp.indirect_gpu_va, cp.cbuf_mask);
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((cp.cbuf_mask & (1u << s)) == 0u) continue;
            std::printf("  c[%u] gva=0x%llx hva=0x%llx sz=%u:", s, (unsigned long long)cp.guest_cbuf_va[s],
                        (unsigned long long)cp.cbuf_gpu_va[s], cp.cbuf_size[s]);
            const uint8_t* ptr = nullptr;
            size_t avail = 0;
            if (cp.cbuf_gpu_va[s] >= ubo_slice_base && cp.cbuf_gpu_va[s] - ubo_slice_base < mf.ubo_slice.size()) {
                ptr = mf.ubo_slice.data() + (cp.cbuf_gpu_va[s] - ubo_slice_base);
                avail = mf.ubo_slice.size() - (cp.cbuf_gpu_va[s] - ubo_slice_base);
            } else if (cp.guest_cbuf_va[s] >= 0x100000ull) {
                uint64_t sp = 0;
                const uint64_t cva = gmmu.TranslateSpan(cp.guest_cbuf_va[s], &sp);
                if (cva >= 0x100000ull && sp >= 4u) { ptr = fastmem + cva; avail = sp; }
            }
            if (ptr) {
                const uint32_t max_w = (cp.cbuf_size[s] > 0u) ? std::min<uint32_t>(cp.cbuf_size[s] / 4u, 256u) : 64u;
                const uint32_t nw = static_cast<uint32_t>(std::min<size_t>(avail / 4u, max_w));
                for (uint32_t k = 0; k < nw; ++k) {
                    if ((k & 7u) == 0u) std::printf("\n    +%03x:", k * 4u);
                    uint32_t v = 0; std::memcpy(&v, ptr + k * 4u, 4);
                    std::printf(" %08x", v);
                }
            }
            std::printf("\n");
            if (s == 3u && ptr && avail >= 8u && cp.tic_pool_va >= 0x100000ull) {
                for (uint32_t off = 0; off + 8u <= std::min<size_t>(avail, 128u); off += 8u) {
                    uint32_t h = 0; std::memcpy(&h, ptr + off, 4);
                    const uint32_t tidx = h & 0xFFFFFu;
                    if (tidx == 0u || tidx >= 1048576u) continue;
                    uint64_t tsp = 0;
                    const uint64_t tcpu = gmmu.TranslateSpan(cp.tic_pool_va + static_cast<uint64_t>(tidx) * 32ull, &tsp);
                    if (tcpu < 0x100000ull || tcpu + 32u > kArenaSize) continue;
                    uint32_t tic[8]{}; std::memcpy(tic, fastmem + tcpu, 32);
                    const uint64_t tgva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                    const uint32_t hv = (tic[2] >> 21) & 7u;
                    const uint32_t tf = tic[0] & 0x7Fu;
                    const uint32_t ct = (tic[0] >> 7) & 7u;
                    const uint32_t tt = (tic[4] >> 23) & 0xFu;
                    const uint32_t elems_1d = (hv == 0u) ? (((tic[3] & 0xFFFFu) << 16) | (tic[4] & 0xFFFFu)) + 1u
                                                         : (tic[4] & 0xFFFFu) + 1u;
                    std::printf("    TIC c[3]+0x%02x h=0x%08x tidx=0x%x gva=0x%llx hv=%u tt=%u fmt=0x%02x ct=%u elems=%u raw=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
                                off, h, tidx, (unsigned long long)tgva, hv, tt, tf, ct, elems_1d,
                                tic[0], tic[1], tic[2], tic[3], tic[4], tic[5], tic[6], tic[7]);
                    if (hv == 0u && tgva >= 0x100000ull) {
                        uint64_t bsp = 0;
                        const uint64_t bcpu = gmmu.TranslateSpan(tgva, &bsp);
                        if (bcpu >= 0x100000ull && bsp >= 32u) {
                            std::printf("      fastmem[0..7]:");
                            for (uint32_t k = 0; k < 8u; ++k) {
                                uint32_t u = 0; float f = 0.f;
                                std::memcpy(&u, fastmem + bcpu + k * 4u, 4);
                                std::memcpy(&f, fastmem + bcpu + k * 4u, 4);
                                std::printf(" %08x(%.2f)", u, f);
                            }
                            std::printf("\n");
                        }
                        for (const auto& sp : mf.ssbo_patches) {
                            if (tgva >= sp.gpu_va && tgva + 32u <= sp.gpu_va + sp.data.size()) {
                                const size_t rel = static_cast<size_t>(tgva - sp.gpu_va);
                                std::printf("      patch(0x%llx+0x%zx sz=%zu fl=0x%x)[0..7]:",
                                            (unsigned long long)sp.gpu_va, rel, sp.data.size(), sp.flags);
                                for (uint32_t k = 0; k < 8u; ++k) {
                                    uint32_t u = 0; float f = 0.f;
                                    std::memcpy(&u, sp.data.data() + rel + k * 4u, 4);
                                    std::memcpy(&f, sp.data.data() + rel + k * 4u, 4);
                                    std::printf(" %08x(%.2f)", u, f);
                                }
                                std::printf("\n");
                                if (off == 0x08u || off == 0x28u) {
                                    uint32_t v0 = 0;
                                    if (cp.cbuf_gpu_va[4] >= ubo_slice_base && cp.cbuf_gpu_va[4] - ubo_slice_base + 4u <= mf.ubo_slice.size())
                                        std::memcpy(&v0, mf.ubo_slice.data() + (cp.cbuf_gpu_va[4] - ubo_slice_base), 4);
                                    const size_t vo = rel + static_cast<size_t>(v0) * 12u;
                                    if (vo + 48u <= sp.data.size()) {
                                        std::printf("      patch[v=%u..%u]:", v0, v0 + 3u);
                                        for (uint32_t k = 0; k < 12u; ++k) {
                                            float f = 0.f; std::memcpy(&f, sp.data.data() + vo + k * 4u, 4);
                                            std::printf(" %.2f", f);
                                        }
                                        std::printf("\n");
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
        for (const auto& sp : mf.ssbo_patches) {
            for (uint32_t off_c = 0x10; off_c <= 0xc0; off_c += 0x10) {
                uint64_t gva_c = 0; uint32_t sz_c = 0;
                const uint8_t* ptr0 = nullptr;
                if (cp.cbuf_gpu_va[0] >= ubo_slice_base && cp.cbuf_gpu_va[0] - ubo_slice_base + off_c + 12u <= mf.ubo_slice.size()) {
                    ptr0 = mf.ubo_slice.data() + (cp.cbuf_gpu_va[0] - ubo_slice_base);
                }
                if (!ptr0) continue;
                std::memcpy(&gva_c, ptr0 + off_c, 8);
                std::memcpy(&sz_c, ptr0 + off_c + 8, 4);
                if (gva_c >= sp.gpu_va && gva_c + 64u <= sp.gpu_va + sp.data.size()) {
                    const size_t rel = static_cast<size_t>(gva_c - sp.gpu_va);
                    std::printf("  c0[+0x%02x]=0x%llx (sz=0x%x) in patch 0x%llx+0x%zx (flags=0x%x):",
                                off_c, (unsigned long long)gva_c, sz_c, (unsigned long long)sp.gpu_va, rel, sp.flags);
                    for (uint32_t k = 0; k < 20u && rel + (k + 1u) * 4u <= sp.data.size(); ++k) {
                        uint32_t v = 0; std::memcpy(&v, sp.data.data() + rel + k * 4u, 4);
                        std::printf(" %08x", v);
                    }
                    std::printf("\n");
                }
            }
        }
        if (cp.cbuf_gpu_va[3] >= ubo_slice_base && cp.cbuf_gpu_va[3] - ubo_slice_base + 0x60u <= mf.ubo_slice.size()) {
            const uint8_t* ptr3 = mf.ubo_slice.data() + (cp.cbuf_gpu_va[3] - ubo_slice_base);
            for (uint32_t off3 = 0x0u; off3 <= 0x58u; off3 += 0x8u) {
                uint64_t gva3 = 0;
                std::memcpy(&gva3, ptr3 + off3, 8);
                if (gva3 < 0x100000ull || gva3 >= 0x10000000000ull) continue;
                for (const auto& sp : mf.ssbo_patches) {
                    if (sp.flags & gpu::kStorageCpuPatch) continue;
                    if (gva3 >= sp.gpu_va && gva3 + 32u <= sp.gpu_va + sp.data.size()) {
                        const size_t rel = static_cast<size_t>(gva3 - sp.gpu_va);
                        uint64_t q0 = 0, q1 = 0, q2 = 0, q200 = 0, q400 = 0;
                        std::memcpy(&q0, sp.data.data() + rel, 8);
                        std::memcpy(&q1, sp.data.data() + rel + 8, 8);
                        std::memcpy(&q2, sp.data.data() + rel + 16, 8);
                        if (rel + 0x208u <= sp.data.size()) std::memcpy(&q200, sp.data.data() + rel + 0x200u, 8);
                        if (rel + 0x408u <= sp.data.size()) std::memcpy(&q400, sp.data.data() + rel + 0x400u, 8);
                        uint64_t fq0 = 0, fq1 = 0, fq200 = 0;
                        uint64_t fsp = 0;
                        const uint64_t fc = gmmu.TranslateSpan(gva3, &fsp);
                        if (fc >= 0x100000ull && fsp >= 16u) {
                            std::memcpy(&fq0, fastmem + fc, 8);
                            std::memcpy(&fq1, fastmem + fc + 8, 8);
                            if (fsp >= 0x208u) std::memcpy(&fq200, fastmem + fc + 0x200u, 8);
                        }
                        std::printf("  c3[+0x%02x]=0x%llx in patch 0x%llx+0x%zx (sz=%zu fl=0x%x) pool=[%llx %llx %llx +200:%llx +400:%llx] fm=[%llx %llx +200:%llx]\n",
                                    off3, (unsigned long long)gva3, (unsigned long long)sp.gpu_va, rel,
                                    sp.data.size(), sp.flags, (unsigned long long)q0, (unsigned long long)q1,
                                    (unsigned long long)q2, (unsigned long long)q200, (unsigned long long)q400,
                                    (unsigned long long)fq0, (unsigned long long)fq1, (unsigned long long)fq200);
                        break;
                    }
                }
            }
        }
        return 0;
    }
    if (inspect_frame) {
        for (size_t ci = 0; ci < mf.computes.size(); ++ci) {
            const auto& cp = mf.computes[ci];
            std::printf("CS[%zu] bp=%u code=0x%llx grid=(%u,%u,%u) blk=(%u,%u,%u) smem=%u tic=0x%llx\n",
                        ci, cp.before_pass_index, (unsigned long long)cp.code_va,
                        cp.grid[0], cp.grid[1], cp.grid[2], cp.block[0], cp.block[1], cp.block[2],
                        cp.shared_mem, (unsigned long long)cp.tic_pool_va);
            for (const auto& b : mf.bindings) {
                if (b.compute && b.index == ci) {
                    std::printf("  b[%u] t=%u gva=0x%llx key=0x%llx sz=%u fb=%u\n",
                                b.binding, b.type, (unsigned long long)b.gpu_va, (unsigned long long)b.key,
                                b.size, b.fallback);
                }
            }
        }
        for (size_t ci = 0; ci < mf.gpu_copies.size(); ++ci) {
            const auto& cp = mf.gpu_copies[ci];
            std::printf("COPY[%zu] bp=%u bc=%u kind=%u src=0x%llx(%ux%u l=%u fmt=0x%x) dst=0x%llx(%ux%u l=%u fmt=0x%x lin=%u) s=(%d,%d..%d,%d) d=(%d,%d..%d,%d) bytes=%u bpp=%u\n",
                        ci, cp.before_pass_index, cp.before_compute_index, static_cast<unsigned>(cp.kind),
                        (unsigned long long)cp.src_va, cp.src_w, cp.src_h, cp.src_layer, cp.src_rt_fmt,
                        (unsigned long long)cp.dst_va, cp.dst_w, cp.dst_h, cp.dst_layer, cp.dst_rt_fmt, cp.dst_linear,
                        cp.sx0, cp.sy0, cp.sx1, cp.sy1, cp.dx0, cp.dy0, cp.dx1, cp.dy1, cp.copy_bytes, cp.bpp);
        }
        for (size_t pi = 0; pi < mf.passes.size(); ++pi) {
            const auto& pb = mf.passes[pi];
            std::printf("P[%zu] rt=0x%llx(%ux%u,cnt=%u,fmt=0x%x,lin=0x%x) z=0x%llx(%u/%u) clr=%u dclr=%u dr=%u\n",
                        pi, (unsigned long long)pb.rt_va, pb.width, pb.height, pb.rt_count, pb.rt0_fmt,
                        pb.rt_linear_mask, (unsigned long long)pb.zeta_va, pb.zeta_layer, pb.zeta_layers,
                        pb.clear_on_load ? 1u : 0u, pb.clear_depth_on_load ? 1u : 0u, pb.draw_count);
            for (uint32_t j = 0; j < pb.draw_count; ++j) {
                const uint32_t di = pb.first_draw + j;
                if (di >= mf.draws.size()) break;
                const auto& d = mf.draws[di];
                const auto* dr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
                if (j >= 4u) {
                    bool dup = false;
                    for (uint32_t p = 0; p < j; ++p) {
                        const auto& pd = mf.draws[pb.first_draw + p];
                        if (pd.vs_gpu_va == d.vs_gpu_va && pd.fs_gpu_va == d.fs_gpu_va &&
                            pd.draw_flags == d.draw_flags && pd.topology == d.topology) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                }
                std::printf("  d[%u] topo=%u vc=%u ic=%u fv=%u idx=%u(fmt=%u) df=0x%x vs=0x%llx gs=0x%llx fs=0x%llx",
                            j, d.topology, d.vertex_count, d.instance_count, d.first_vertex,
                            dr ? (dr->indexed ? 1u : 0u) : 0u, dr ? dr->ib_format : 0u,
                            d.draw_flags,
                            (unsigned long long)d.vs_gpu_va,
                            (unsigned long long)(dr ? dr->gs_gpu_va : 0ull),
                            (unsigned long long)d.fs_gpu_va);
                if (dr) {
                    if (dr->tess != nullptr) {
                        std::printf(" tcs=0x%llx tes=0x%llx pv=%u tp=0x%x",
                                    (unsigned long long)dr->tess->tcs_gpu_va,
                                    (unsigned long long)dr->tess->tes_gpu_va,
                                    dr->tess->patch_vertices, dr->tess->tess_params);
                    }
                    const auto& st = dr->State();
                    std::printf(" vp=(%.0f,%.0f,%.0f,%.0f) st=0x%x bl0=0x%x",
                                st.vp_x, st.vp_y, st.vp_w, st.vp_h, st.stencil_state, st.rt_blend[0]);
                }
                std::printf("\n");
            }
        }
        return 0;
    }

    gpu::VkContext vk;
    if (gpu_dm_mib) {
        // Charge only actual Vulkan allocations to the host's DM simulator.
        // A capture does not contain a running guest, JIT or console driver.
        mariachii_host_set_dm_pool_bytes(gpu_dm_mib << 20);
        vk.shared_dm = true;
    }
    if (!vk.Init(/*enable_wsi_swapchain=*/false)) {
        std::fprintf(stderr, "replay: VkContext::Init failed\n");
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    const bool is_radv = (std::strstr(vk.props.deviceName, "AMD") != nullptr ||
                          std::strstr(vk.props.deviceName, "Radeon") != nullptr);
    // Exercise the console's subgroup lowering on hosts with matrix hardware.
    if (subgroup_hmma) {
        vk.has_cooperative_hmma_16x8x16 = false;
        vk.has_cooperative_hmma_16x16x16 = false;
        std::puts("replay: using subgroup HMMA");
    }
    const uint32_t sg = is_radv ? 64u : (std::strstr(vk.props.deviceName, "llvmpipe") ? 8u : 32u);
    shader::SetHostShaderProfile(sg, is_radv);
    std::printf("replay: Vulkan device = %s (subgroup=%u radv=%d)\n", vk.props.deviceName, sg, is_radv ? 1 : 0);

    {
        uint64_t need_ssbo_bytes = 0ull;
        for (const auto& sp : mf.ssbo_patches) {
            if (sp.flags & gpu::kStorageCpuPatch) continue;
            const uint64_t sz_al = (static_cast<uint64_t>(sp.data.size()) + 255ull) & ~255ull;
            const uint64_t end = sp.info.offset + sz_al;
            if (end > need_ssbo_bytes) need_ssbo_bytes = end;
        }
        const char* cur_env = std::getenv("MARIACHII_SSBO_POOL_MIB");
        uint64_t cur_ssbo_bytes = (cur_env && *cur_env)
            ? (static_cast<uint64_t>(std::strtoull(cur_env, nullptr, 10)) << 20)
            : (1024ull << 20);
        if (cur_ssbo_bytes < (64ull << 20)) cur_ssbo_bytes = (1024ull << 20);
        if (need_ssbo_bytes > cur_ssbo_bytes) {
            const uint64_t need_mib = std::min<uint64_t>(
                1536ull,
                std::max<uint64_t>(1024ull, ((need_ssbo_bytes + (64ull << 20) - 1ull) >> 20) & ~63ull));
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(need_mib));
            setenv("MARIACHII_SSBO_POOL_MIB", buf, 1);
            std::printf("replay: auto-sized ssbo_pool_ to %s MiB (max_patch_end=%llu MiB)\n",
                        buf, static_cast<unsigned long long>(need_ssbo_bytes >> 20));
        }
    }
    auto rec_owner = std::make_unique<gpu::ParallelRecorder>();
    auto& rec = *rec_owner;
    // A single cold frame must upload resources that a live session streamed over many frames.
    rec.replay_staging_bytes = std::min<size_t>(768ull << 20, mf.pages.size() * 12288ull);
    rec.replay_compare_targets = compare_targets;
    rec.replay_mesh_reserve = mesh_reserve;
    rec.replay_depth = depth_window;
    if (!rec.Init(&vk)) {
        std::fprintf(stderr, "replay: ParallelRecorder::Init failed\n");
        vk.Shutdown();
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    rec.SetOpenSourceDriver(mf.open_source_driver);
    rec.SetPresentSurface(mf.hdr.present_rt_va, mf.hdr.shown_w, mf.hdr.shown_h, mf.hdr.flip_v != 0);
    rec.SetForceReadback(true);
    rec.SetForcePassDump(pass_dump);
    rec.BeginFrameSlot(0u);

    std::printf("replay: device startup=%.2f ms\n", (platform::NowNs() - init_ns) / 1e6);

    // Restore Stage 1 UBO ring slice and rebase host cbuf_gpu_va offsets to this device's ubo_ring_.GpuBase()
    auto& ubo_ring = rec.UboRing();
    const uint64_t new_ubo_base = ubo_ring.GpuBase();
    const uint64_t orig_ubo_base = mf.hdr.orig_ubo_base;
    const size_t half = rec.UboSliceSize();
    const size_t old_ubo_span = std::max<size_t>(half, 128ull << 20);
    if (mf.hdr.ubo_slot_start > ubo_ring.Capacity() || mf.ubo_slice.size() > half ||
        mf.ubo_slice.size() > ubo_ring.Capacity() - mf.hdr.ubo_slot_start) {
        std::fprintf(stderr, "replay: invalid UBO range\n");
        rec.Shutdown();
        vk.Shutdown();
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    if (!mf.ubo_slice.empty()) {
        std::memcpy(ubo_ring.MappedBase(), mf.ubo_slice.data(), mf.ubo_slice.size());
        ubo_ring.ResetRange(mf.ubo_slice.size(), half);
        ubo_ring.FlushWritten();
    }
    auto rebase_ubo = [&](uint64_t& va) {
        const uint64_t slot = orig_ubo_base + mf.hdr.ubo_slot_start;
        if (va >= slot && va - slot < old_ubo_span) {
            va = new_ubo_base + (va - slot);
        }
    };
    for (auto& d : mf.draws) rebase_ubo(d.ubo_gpu_va);
    for (auto* blk : mf.arenas.cbuf_blocks) {
        auto* entries = blk->Entries();
        for (uint32_t i = 0; i < blk->count; ++i) {
            if ((blk->valid_mask[entries[i].stage] & (1u << entries[i].slot)) != 0u) {
                rebase_ubo(entries[i].host_va);
            }
        }
    }
    for (auto& dr : mf.draw_res) {
        if (dr.tess != nullptr) {
            for (uint32_t ts = 0u; ts < 2u; ++ts) {
                uint32_t vm = dr.tess->cb_valid_mask[ts];
                while (vm != 0u) {
                    const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    if (cb < 18u) rebase_ubo(dr.tess->cb_host_va[ts][cb]);
                }
            }
        }
    }
    for (auto& c : mf.computes) {
        for (uint32_t cb = 0; cb < 8u; ++cb) rebase_ubo(c.cbuf_gpu_va[cb]);
    }

    auto translate_va = [](uint64_t gva, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateMapped(gva);
    };
    if (getenv("DUMP_P15_GS") && mf.passes.size() > 15u) {
        const auto& p = mf.passes[15];
        for (uint32_t i = 0; i < p.draw_count && p.first_draw + i < mf.draws.size(); ++i) {
            const auto& dd = mf.draws[p.first_draw + i];
            const auto& ddr = mf.draw_res[p.first_draw + i];
            if (ddr.gs_gpu_va == 0) continue;
            std::printf("P15_GS[%u]: vs=0x%llx gs=0x%llx fs=0x%llx vcnt=%u ib=0x%llx(fmt=%u,f=%u) vb0=0x%llx(st=%u) flg=0x%x\n",
                        i, static_cast<unsigned long long>(dd.vs_gpu_va),
                        static_cast<unsigned long long>(ddr.gs_gpu_va),
                        static_cast<unsigned long long>(dd.fs_gpu_va),
                        dd.vertex_count, static_cast<unsigned long long>(ddr.ib_gpu_va),
                        ddr.ib_format, ddr.ib_first,
                        static_cast<unsigned long long>(ddr.vb_gpu_va[0]), ddr.State().vb_stride[0], dd.draw_flags);
            shader::ShaderEnvContext ectx{};
            ectx.fastmem_base = fastmem;
            ectx.translate_va = translate_va;
            ectx.translate_user = &gmmu;
            ectx.depth_zero_to_one = ((dd.draw_flags >> 10) & 1u) != 0;
            ectx.f2i_nan_indefinite = ddr.f2i_nan_indefinite;
            ectx.y_negate = ((dd.draw_flags >> 31) & 1u) != 0;
            auto res = shader::CompileSwitch2GraphicsPairToSpirv(
                fastmem, gmmu.TranslateMapped(dd.vs_gpu_va), dd.vs_gpu_va,
                gmmu.TranslateMapped(dd.fs_gpu_va), dd.fs_gpu_va, &ectx,
                gmmu.TranslateMapped(ddr.gs_gpu_va), ddr.gs_gpu_va);
            std::printf("P15_GS_COMPILE: ok=%d vs_w=%zu gs_w=%zu fs_w=%zu bindings=%zu\n",
                        res.ok ? 1 : 0, res.vs_spirv.size(), res.gs_spirv.size(), res.fs_spirv.size(), res.bindings.size());
            if (!res.gs_spirv.empty()) {
                FILE* fp = std::fopen("/tmp/debug_gs.spv", "wb");
                if (fp) { std::fwrite(res.gs_spirv.data(), 4, res.gs_spirv.size(), fp); std::fclose(fp); }
            }
            return 0;
        }
    }
    auto translate_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateSpan(gva, out_c);
    };
    auto translate_span_ts = [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateSpanTS(gva, out_c, wid);
    };

    // Pipeline keys depend on the restored render targets, including sublayers
    // of D16 arrays. Record and compile against the same attachment formats.
    if (direct && !no_history && !rec.RestoreImageHistory(mf.history)) {
        std::fprintf(stderr, "replay: restore failed for image history\n");
        rec.Shutdown();
        vk.Shutdown();
        munmap(fm_raw, kArenaSize);
        return 1;
    }
    if (from_stage1) {
        if (direct && !rec.RestoreStorage(mf, fastmem, translate_span_ts, &gmmu)) {
            std::fprintf(stderr, "replay: restore failed for storage before --from-stage1\n");
            rec.Shutdown();
            vk.Shutdown();
            munmap(fm_raw, kArenaSize);
            return 1;
        }
        ubo_ring.ResetRange(0u, half);
        auto fe = std::make_unique<gpu::Stage1FrontEnd>();
        fe->Init(&ubo_ring, rec.DescriptorStride());
        if (!ReplayFromStage1(mf.stage1, gmmu, fastmem, kArenaSize, rec, 0u, mf, fe.get(), true, profile)) {
            std::fprintf(stderr, "replay: --from-stage1 parse failed\n");
            rec.Shutdown();
            vk.Shutdown();
            munmap(fm_raw, kArenaSize);
            return 1;
        }
    }

    // Resolve pipelines & upload dynamic vertex/index buffers into vtx_ring_
    auto& vtx_ring = rec.VtxRing();
    vtx_ring.Reset();
    uint8_t zbuf[256]{};
    uint64_t zva = 0;
    vtx_ring.PushCopy(zbuf, sizeof(zbuf), 16, &zva);
    const uint64_t vtx_base = vtx_ring.GpuBase();
    if (!mf.vertex_slices.empty()) {
        size_t high = vtx_ring.UsedBytes(), total = 0;
        for (const auto& slice : mf.vertex_slices) {
            const uint64_t end = slice.gpu_va + slice.data.size();
            if (end > vtx_ring.Capacity()) {
                std::fprintf(stderr, "replay: invalid vertex slice\n");
                rec.Shutdown();
                vk.Shutdown();
                munmap(fm_raw, kArenaSize);
                return 1;
            }
            std::memcpy(vtx_ring.MappedBase() + slice.gpu_va, slice.data.data(), slice.data.size());
            high = std::max<size_t>(high, end);
            total += slice.data.size();
        }
        vtx_ring.ResetTo(high);
        std::printf("replay: restored %zu vertex slices (%zu KiB)\n", mf.vertex_slices.size(), total >> 10);
    }
    rec.ClearPendingVtxCopies();

    uint64_t swap_rt_va = mf.hdr.present_rt_va;
    if (swap_rt_va == 0) {
        for (size_t pi = mf.passes.size(); pi > 0; --pi) {
            if (mf.passes[pi - 1].rt_va != 0 && mf.passes[pi - 1].draw_count > 0) {
                swap_rt_va = mf.passes[pi - 1].rt_va;
                break;
            }
        }
    }

    // Dedup guest buffer slices into vtx_ring_ so 6000+ draws fit cleanly without overflowing 512 MiB
    struct Slice {
        uint64_t va, size;
        bool operator==(const Slice& other) const { return va == other.va && size == other.size; }
    };
    struct SliceHash {
        size_t operator()(Slice k) const { return k.va ^ (k.size * 0x9e3779b97f4a7c15ull); }
    };
    std::unordered_map<Slice, uint64_t, SliceHash> buf_dedup;
    buf_dedup.reserve(8192);
    auto upload_guest_slice = [&](uint64_t gva, uint64_t bytes) -> uint64_t {
        if (gva == 0 || bytes == 0) return UINT64_MAX;
        const Slice key{gva, bytes};
        if (auto it = buf_dedup.find(key); it != buf_dedup.end()) return it->second;
        void* dcpu = nullptr;
        uint64_t hva = 0;
        if (!vtx_ring.Allocate(static_cast<size_t>(bytes), 16, &dcpu, &hva)) return UINT64_MAX;
        auto* dst = static_cast<uint8_t*>(dcpu);
        uint64_t done = 0;
        while (done < bytes) {
            uint64_t span = 0;
            const uint64_t scpu = gmmu.TranslateSpan(gva + done, &span);
            if (scpu < 0x100000ull || scpu >= kArenaSize || span == 0) {
                std::memset(dst + done, 0, static_cast<size_t>(bytes - done));
                break;
            }
            const uint64_t take = (bytes - done < span) ? (bytes - done) : span;
            std::memcpy(dst + done, fastmem + scpu, static_cast<size_t>(take));
            done += take;
        }
        const uint64_t off = hva - vtx_base;
        buf_dedup.emplace(key, off);
        return off;
    };

    for (size_t di = 0; di < mf.draws.size(); ++di) {
        auto& d = mf.draws[di];
        auto* dr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
        const bool have_p = (d.pass_index < mf.passes.size());
        const bool is_depth_only =
            have_p && (!mf.passes[d.pass_index].HasAnyColorRt() &&
                       mf.passes[d.pass_index].zeta_va != 0);
        d.pipeline_id = 0;
        if ((d.vs_gpu_va != 0 || (dr && dr->is_mesh_draw && dr->Mesh().mesh_gpu_va)) &&
            (d.fs_gpu_va != 0 || !(dr && dr->is_mesh_draw) || is_depth_only)) {
            VkFormat att[8]{};
            uint32_t rt_cnt = 1u;
            VkFormat dfmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
            bool is_swap = false;
            if (have_p) {
                const auto& fp = mf.passes[d.pass_index];
                is_swap = (fp.rt_va == swap_rt_va);
                rt_cnt = is_depth_only ? 0u : (fp.rt_count >= 1u && fp.rt_count <= 8u ? fp.rt_count : 1u);
                for (uint32_t r = 0; r < rt_cnt && r < 8u; ++r) {
                    const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                    att[r] = (rva == 0ull) ? VK_FORMAT_UNDEFINED : rec.ResolvePassRtFormat(fp, r, rva == swap_rt_va);
                }
                dfmt = rec.ResolvePassDepthFormat(fp);
            }
            const uint8_t msaa_n = have_p ? mf.passes[d.pass_index].msaa_samples : 1u;
            const bool zeta_has_stencil = have_p
                ? ((mf.passes[d.pass_index].zeta_va != 0ull) &&
                   gpu::tegra::ZetaFormatHasStencil(mf.passes[d.pass_index].zeta_fmt))
                : true;
            d.pipeline_id = rec.ResolveSwitch2Pipeline(
                fastmem, d.vs_gpu_va, d.fs_gpu_va, translate_va, &gmmu,
                dr ? dr->State().vtx_attrib_regs : nullptr, dr ? dr->State().vb_stride : nullptr,
                d.topology, d.draw_flags, is_swap, dr, rt_cnt,
                rt_cnt > 0 ? att[0] : VK_FORMAT_UNDEFINED, rt_cnt > 0 ? att : nullptr, dfmt,
                false, nullptr, msaa_n, zeta_has_stencil);
        }
        if (dr) {
            const bool upload_all = (from_stage1 && mf.vertex_slices.empty()) || (mf.hdr.version < 4 && mf.vertex_slices.empty());
            uint32_t vm = dr->vb_valid_mask;
            while (vm != 0) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                if (!upload_all && dr->host_vb_off[s] != UINT64_MAX) continue;
                uint64_t vbytes = dr->has_vb_limits ? dr->vb_limit_bytes[s] : 0ull;
                if (vbytes == 0) vbytes = 65536ull;
                if (vbytes > 262144ull) vbytes = 262144ull;
                dr->host_vb_off[s] = upload_guest_slice(dr->vb_gpu_va[s], vbytes);
            }
            if (dr->indexed && dr->ib_gpu_va != 0 && (dr->indirect_gpu_va == 0 || d.vertex_count > 0u) &&
                (upload_all || dr->host_ib_off == UINT64_MAX)) {
                if ((dr->ib_format == 0u || dr->ib_format == gpu::kIbWidenedFromU8) && d.vertex_count <= 524288) {
                    const uint64_t bytes_off = upload_guest_slice(dr->ib_gpu_va + dr->ib_first, d.vertex_count);
                    if (bytes_off != UINT64_MAX) {
                        std::vector<uint16_t> indices(d.vertex_count);
                        const auto* src = vtx_ring.MappedBase() + bytes_off;
                        for (size_t j = 0; j < indices.size(); ++j) indices[j] = src[j];
                        uint64_t addr = 0;
                        if (vtx_ring.PushCopy(indices.data(), indices.size() * 2, 16, &addr)) {
                            dr->host_ib_off = addr - vtx_base;
                            dr->ib_format = gpu::kIbWidenedFromU8;
                        }
                    }
                } else {
                const uint32_t isz = (dr->ib_format == 2u) ? 4u : 2u;
                uint64_t ibytes = static_cast<uint64_t>(d.vertex_count) * isz;
                if (ibytes > 262144ull) ibytes = 262144ull;
                dr->host_ib_off = upload_guest_slice(dr->ib_gpu_va + static_cast<uint64_t>(dr->ib_first) * isz, ibytes);
                }
            }
            if (dr->indirect_gpu_va != 0 && (upload_all || dr->host_indirect_off == UINT64_MAX)) {
                dr->host_indirect_off = upload_guest_slice(dr->indirect_gpu_va, 20ull);
            }
        }
    }
    vtx_ring.FlushWritten();
    std::printf("replay: uploaded vtx_ring=%.2f MiB (dedup=%zu slices)\n",
                static_cast<double>(vtx_ring.UsedBytes()) / (1024.0 * 1024.0), buf_dedup.size());

    // Keep immutable uploads and pipelines warm. Resolve rewrites resource bindings.
    gpu::MframeData saved;
    const int total_runs = repeat + (torture_aliasing ? 1 : 0);
    if (total_runs > 1) {
        saved.passes = mf.passes;
        saved.draws = mf.draws;
        mf.arenas.CloneCbufsInto(saved.arenas, mf.draw_res, saved.draw_res);
        saved.computes = mf.computes;
        saved.gpu_copies = mf.gpu_copies;
    }
    const size_t ubo_end = ubo_ring.UsedBytes();
    const size_t vtx_end = vtx_ring.UsedBytes();
    gpu::FrameTimings ft{};
    std::vector<uint32_t> reference, diff, live_base_pixels, torture_base_pixels;
    std::vector<gpu::MframeProbe> initial_probes, probes;
    std::vector<gpu::MframeBinding> bindings, initial_bindings;
    const bool compare = direct && (expect_reference || compare_passes || expect_stable || diff_out);
    replay::RestoredTargets targets;
    gpu::DebugControlState controls;
    bool stable = true;
    const gpu::OccQueryFrame occ{&mf.spans, &mf.queries};
    for (int i = 0; i < total_runs; ++i) {
        const bool is_torture_iter = torture_aliasing && (i == total_runs - 1);
        const bool is_live_repeat_iter = (repeat_live >= 2) && (i > 0) && !is_torture_iter;
        const uint32_t run_slot = is_live_repeat_iter ? static_cast<uint32_t>(i & 1u) : 0u;
        const uint32_t prev_slot = (i > 0 && repeat_live >= 2 && !is_torture_iter)
                                       ? static_cast<uint32_t>((i - 1) & 1u)
                                       : ((i > 0 && repeat_live >= 2 && is_torture_iter)
                                              ? static_cast<uint32_t>((i - 1) & 1u)
                                              : 0u);
        const uint64_t begin = platform::NowNs();
        if (i) {
            rec.CompleteSlotFence(prev_slot);
            rec.DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem, translate_va, &gmmu, translate_span_ts);
            const bool do_reset = is_torture_iter || (!is_live_repeat_iter && restored);
            if (do_reset) {
                rec.ResetReplayState(fastmem, translate_va, &gmmu);
                // Discard writes outside captured pages in the private anonymous guest arena.
                if (madvise(fm_raw, kArenaSize, MADV_DONTNEED) != 0) {
                    std::perror("replay: discard guest writes");
                    stable = false;
                    break;
                }
            }
            rec.BeginFrameSlot(run_slot);
            restore_pages();
            mf.passes = saved.passes;
            mf.draws = saved.draws;
            saved.arenas.CloneCbufsInto(mf.arenas, saved.draw_res, mf.draw_res);
            mf.computes = saved.computes;
            mf.gpu_copies = saved.gpu_copies;
            vtx_ring.ResetTo(vtx_end);
            if (run_slot == 0u) {
                ubo_ring.ResetSlotRange(0u, ubo_end, half);
                if (!from_stage1 && !mf.ubo_slice.empty()) {
                    ubo_ring.EnsureRangeCommitted(0u, mf.ubo_slice.size());
                    std::memcpy(ubo_ring.MappedBase(), mf.ubo_slice.data(), mf.ubo_slice.size());
                    ubo_ring.FlushWritten();
                }
            } else {
                const size_t s1_off = half;
                const size_t copy_sz = std::min(ubo_end, half);
                ubo_ring.EnsureRangeCommitted(s1_off, copy_sz);
                if (!from_stage1 && !mf.ubo_slice.empty()) {
                    const size_t ucopy = std::min(mf.ubo_slice.size(), half);
                    std::memcpy(ubo_ring.MappedBase() + s1_off, mf.ubo_slice.data(), ucopy);
                } else {
                    std::memcpy(ubo_ring.MappedBase() + s1_off, ubo_ring.MappedBase(), copy_sz);
                }
                ubo_ring.ResetSlotRange(1u, s1_off + copy_sz, s1_off + half);
                ubo_ring.FlushWritten();
                auto shift_to_slot1 = [&](uint64_t& va) {
                    if (va >= new_ubo_base && va - new_ubo_base < half) va += half;
                };
                for (auto& d : mf.draws) shift_to_slot1(d.ubo_gpu_va);
                for (auto* blk : mf.arenas.cbuf_blocks) {
                    auto* es = blk->Entries();
                    for (uint32_t k = 0; k < blk->count; ++k)
                        if ((blk->valid_mask[es[k].stage] & (1u << es[k].slot)) != 0u) shift_to_slot1(es[k].host_va);
                }
                for (auto& dr : mf.draw_res) {
                    if (dr.tess) {
                        for (uint32_t ts = 0u; ts < 2u; ++ts) {
                            uint32_t vm = dr.tess->cb_valid_mask[ts];
                            while (vm) {
                                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(vm));
                                vm &= vm - 1u;
                                if (cb < 18u) shift_to_slot1(dr.tess->cb_host_va[ts][cb]);
                            }
                        }
                    }
                }
                for (auto& c : mf.computes)
                    for (uint32_t cb = 0; cb < 8u; ++cb) shift_to_slot1(c.cbuf_gpu_va[cb]);
            }
        }
        const bool need_restore = direct && (!i || is_torture_iter || (!is_live_repeat_iter && restored));
        if (need_restore) {
            const bool images = !i || no_history || rec.RestoreImageHistory(mf.history);
            const bool storage = images && ((!i && from_stage1) ||
                                            rec.RestoreStorage(mf, fastmem, translate_span_ts, &gmmu));
            const bool textures = storage && rec.RestoreTextures(mf);
            if (!textures) {
                std::fprintf(stderr, "replay: restore failed for %s\n",
                             !images ? "image history" : !storage ? "storage" : "texture");
                stable = false;
                break;
            }
        }
        gpu::ParallelRecorder::AliasingTortureInfo torture_info{};
        if (is_torture_iter) {
            torture_info = rec.InjectReplayAliasingTorture(mf, fastmem, translate_va, &gmmu, translate_span);
        }
        const uint64_t start = platform::NowNs();
        const bool use_controls = profile || compare_targets || dump_pass_dir != nullptr || pass_draws_idx >= 0 || !reject_vas.empty();
        if (profile) controls.flag_profile_once.store(2u, std::memory_order_release);
        if (pass_draws_idx >= 0) controls.req_pass_draws_idx.store(pass_draws_idx, std::memory_order_release);
        if (!reject_vas.empty()) {
            const uint32_t n = static_cast<uint32_t>(
                std::min<size_t>(reject_vas.size(), gpu::DebugControlState::kMaxRejectedShaders));
            for (uint32_t r = 0; r < n; ++r) controls.reject_vas[r] = reject_vas[r];
            controls.reject_count.store(n, std::memory_order_release);
        }
        if (use_controls) rec.SetDebugState(&controls);
        if (const char* replay_test = std::getenv("MARIACHII_REPLAY_TEST")) {
            if (std::strcmp(replay_test, "skip_cs0") == 0) {
                for (auto& cp : mf.computes) {
                    if (cp.before_pass_index == 0u) { cp.grid[0] = cp.grid[1] = cp.grid[2] = 0u; }
                }
            } else if (std::strncmp(replay_test, "skip_cs_lt=", 11) == 0) {
                const size_t lim = std::strtoul(replay_test + 11, nullptr, 0);
                for (size_t ci = 0; ci < mf.computes.size() && ci < lim; ++ci) {
                    mf.computes[ci].grid[0] = mf.computes[ci].grid[1] = mf.computes[ci].grid[2] = 0u;
                }
            } else if (std::strncmp(replay_test, "skip_cs_ge=", 11) == 0) {
                const size_t lo = std::strtoul(replay_test + 11, nullptr, 0);
                for (size_t ci = lo; ci < mf.computes.size(); ++ci) {
                    if (mf.computes[ci].before_pass_index == 0u) {
                        mf.computes[ci].grid[0] = mf.computes[ci].grid[1] = mf.computes[ci].grid[2] = 0u;
                    }
                }
            }
            for (uint64_t gva : {0xae40a1a00ull, 0xae40c0000ull, 0xb34ad6300ull, 0xb84beb800ull}) {
                uint64_t sp = 0;
                const uint64_t cva = gmmu.TranslateSpan(gva, &sp);
                uint32_t w[8]{};
                if (cva >= 0x100000ull && cva + 32u <= kArenaSize) std::memcpy(w, fastmem + cva, 32);
                uint32_t nz = 0;
                if (cva >= 0x100000ull && cva + 4096u <= kArenaSize) {
                    for (uint32_t k = 0; k < 1024u; ++k) {
                        uint32_t v; std::memcpy(&v, fastmem + cva + k * 4u, 4);
                        if (v) ++nz;
                    }
                }
                std::printf("REPLAY_RAM gva=0x%llx cva=0x%llx sp=0x%llx nz4k=%u w=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
                            (unsigned long long)gva, (unsigned long long)cva, (unsigned long long)sp, nz,
                            w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            }
        }
        if (const char* sdi = std::getenv("MARIACHII_SKIP_DI")) {
            const uint32_t k = static_cast<uint32_t>(std::strtoul(sdi, nullptr, 0));
            if (k < mf.draws.size()) mf.draws[k].vertex_count = 0;
        }
        if (const char* d313 = std::getenv("CHECK_DI313")) {
            if (std::strcmp(d313, "fixall") == 0) {
                for (size_t di = 0; di < mf.draws.size() && di < mf.draw_res.size(); ++di) {
                    const auto& d = mf.draws[di];
                    auto& dr = mf.draw_res[di];
                    const auto& st = dr.State();
                    if (!dr.has_vb_limits && dr.indexed && dr.indirect_gpu_va == 0 && d.vertex_count > 0 &&
                        dr.host_ib_off != UINT64_MAX && !dr.ib_in_ssbo) {
                        const uint32_t isz = (dr.ib_format == 2u) ? 4u : 2u;
                        for (const auto& sl : mf.vertex_slices) {
                            if (dr.host_ib_off >= sl.gpu_va &&
                                dr.host_ib_off - sl.gpu_va + static_cast<uint64_t>(d.vertex_count) * isz <= sl.data.size()) {
                                const uint8_t* ibp = sl.data.data() + (dr.host_ib_off - sl.gpu_va);
                                uint32_t mx = 0;
                                for (uint32_t k = 0; k < d.vertex_count; ++k) {
                                    uint32_t idx = 0;
                                    if (isz == 4u) std::memcpy(&idx, ibp + k * 4u, 4);
                                    else { uint16_t u16 = 0; std::memcpy(&u16, ibp + k * 2u, 2); idx = u16; }
                                    if (idx > mx) mx = idx;
                                }
                                const uint64_t bv = dr.base_vertex > 0 ? static_cast<uint64_t>(dr.base_vertex) : 0ull;
                                const uint64_t mv = bv + static_cast<uint64_t>(mx) + 1ull;
                                uint32_t vm = dr.vb_valid_mask & static_cast<uint16_t>(~st.vb_instanced_mask);
                                while (vm != 0) {
                                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                                    vm &= vm - 1u;
                                    if (dr.vb_limit_bytes[s] == 0u && st.vb_stride[s] > 0u) {
                                        dr.vb_limit_bytes[s] = static_cast<uint32_t>(mv * st.vb_stride[s]);
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            } else if (313u < mf.draws.size() && 313u < mf.draw_res.size()) {
                auto& d = mf.draws[313];
                auto& dr = mf.draw_res[313];
                if (std::strcmp(d313, "inst0") == 0) {
                    d.instance_count = 1u;
                } else if (std::strcmp(d313, "inst1") == 0) {
                    d.instance_count = 1u;
                    d.first_instance = 1u;
                } else if (std::strcmp(d313, "setlim") == 0) {
                    dr.vb_limit_bytes[0] = 65484u;
                } else if (std::strcmp(d313, "dump") == 0) {
                    for (const auto& p : mf.ssbo_patches) {
                        if (p.gpu_va <= 0xb56820000ull && p.gpu_va + p.data.size() >= 0xb567f0000ull) {
                            std::printf("DI313_NEAR_PATCH gva=0x%llx end=0x%llx sz=%zu flags=0x%x\n",
                                        (unsigned long long)p.gpu_va,
                                        (unsigned long long)(p.gpu_va + p.data.size()),
                                        p.data.size(), p.flags);
                        }
                    }
                    for (const auto& sl : mf.vertex_slices) {
                        if (dr.host_vb_off[0] >= sl.gpu_va && dr.host_vb_off[0] < sl.gpu_va + sl.data.size()) {
                            const size_t off = dr.host_vb_off[0] - sl.gpu_va;
                            if (FILE* f = std::fopen("/tmp/mariachii_replay_diag/fix3/di313_vb0.bin", "wb")) {
                                std::fwrite(sl.data.data() + off, 1, sl.data.size() - off, f);
                                std::fclose(f);
                            }
                            std::printf("DI313_DUMP vb0 slice_off=%zu rem=%zu sl_sz=%zu\n", off, sl.data.size() - off, sl.data.size());
                        }
                        if (dr.host_ib_off >= sl.gpu_va && dr.host_ib_off < sl.gpu_va + sl.data.size()) {
                            const size_t off = dr.host_ib_off - sl.gpu_va;
                            if (FILE* f = std::fopen("/tmp/mariachii_replay_diag/fix3/di313_ib.bin", "wb")) {
                                std::fwrite(sl.data.data() + off, 1, sl.data.size() - off, f);
                                std::fclose(f);
                            }
                            std::printf("DI313_DUMP ib slice_off=%zu rem=%zu sl_sz=%zu\n", off, sl.data.size() - off, sl.data.size());
                        }
                    }
                    // Also dump the two SSBOs at vs_cb3+0x18 (0xb5d999100), +0x28 (0xad1b01e00), +0x38 (0xb61490000)
                    for (const auto& p : mf.ssbo_patches) {
                        if (p.gpu_va == 0xb5d999100ull || p.gpu_va == 0xad1b01e00ull || p.gpu_va == 0xb61490000ull) {
                            char fn[256];
                            std::snprintf(fn, sizeof(fn), "/tmp/mariachii_replay_diag/fix3/ssbo_%llx.bin", (unsigned long long)p.gpu_va);
                            if (FILE* f = std::fopen(fn, "wb")) {
                                std::fwrite(p.data.data(), 1, p.data.size(), f);
                                std::fclose(f);
                            }
                            std::printf("DI313_DUMP ssbo 0x%llx sz=%zu\n", (unsigned long long)p.gpu_va, p.data.size());
                        }
                    }
                }
            }
        }
        gpu::TicTscSnapView tic_tsc_view{};
        if (!mf.tic_tsc_snaps.Empty()) {
            const auto& sn = mf.tic_tsc_snaps;
            static_assert(sizeof(gpu::MframePoolSnapDesc) == sizeof(gpu::TicTscPoolSnapDesc));
            static_assert(offsetof(gpu::MframePoolSnapDesc, pool_va) == offsetof(gpu::TicTscPoolSnapDesc, pool_va) &&
                          offsetof(gpu::MframePoolSnapDesc, offset) == offsetof(gpu::TicTscPoolSnapDesc, offset) &&
                          offsetof(gpu::MframePoolSnapDesc, entry_count) == offsetof(gpu::TicTscPoolSnapDesc, entry_count));
            tic_tsc_view.tic_bytes = sn.tic_bytes.data();
            tic_tsc_view.tic_bytes_size = sn.tic_bytes.size();
            tic_tsc_view.tic_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tic_snaps.data());
            tic_tsc_view.tic_snaps_count = sn.tic_snaps.size();
            tic_tsc_view.draw_tic_snap = sn.draw_tic_snap.data();
            tic_tsc_view.draw_tic_snap_count = sn.draw_tic_snap.size();
            tic_tsc_view.comp_tic_snap = sn.comp_tic_snap.data();
            tic_tsc_view.comp_tic_snap_count = sn.comp_tic_snap.size();
            tic_tsc_view.tsc_bytes = sn.tsc_bytes.data();
            tic_tsc_view.tsc_bytes_size = sn.tsc_bytes.size();
            tic_tsc_view.tsc_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tsc_snaps.data());
            tic_tsc_view.tsc_snaps_count = sn.tsc_snaps.size();
            tic_tsc_view.draw_tsc_snap = sn.draw_tsc_snap.data();
            tic_tsc_view.draw_tsc_snap_count = sn.draw_tsc_snap.size();
            tic_tsc_view.comp_tsc_snap = sn.comp_tsc_snap.data();
            tic_tsc_view.comp_tsc_snap_count = sn.comp_tsc_snap.size();
        }
        gpu::ScopedTicTscSnapView tic_tsc_guard(!mf.tic_tsc_snaps.Empty() ? &tic_tsc_view : nullptr);
        rec.ResolveDrawTextures(fastmem, mf.passes, mf.draws, mf.draw_res, translate_va, &gmmu,
                                &mf.computes, translate_span, translate_span_ts, nullptr, &mf.gpu_copies);
        if (!mf.gpu_copies.empty()) {
            for (const auto& gp : mf.gpu_copies) {
                if (gp.skip_cpu_copy == 0u || gp.copy_bytes == 0u || gp.dst_va < 0x100000ull) continue;
                const bool is_inl = (gp.kind == gpu::GpuCopyKind::InlineBufferWrite &&
                                     gp.src_va + gp.copy_bytes <= mf.inline_data.size());
                const bool is_clr = (gp.kind == gpu::GpuCopyKind::DmaBufferClear);
                if (!is_inl && !is_clr) continue;
                size_t done = 0;
                while (done < gp.copy_bytes) {
                    uint64_t contig = 0;
                    const uint64_t c = translate_span(gp.dst_va + done, &contig, &gmmu);
                    const size_t rem = gp.copy_bytes - done;
                    const size_t chunk = (contig > 0ull && contig < rem) ? static_cast<size_t>(contig) : rem;
                    if (c >= 0x100000ull && c + chunk <= kArenaSize) {
                        if (is_inl) {
                            std::memcpy(fastmem + c, mf.inline_data.data() + gp.src_va + done, chunk);
                        } else {
                            for (size_t off = 0; off + 4u <= chunk; off += 4u) {
                                std::memcpy(fastmem + c + off, &gp.clear_value, 4u);
                            }
                        }
                    }
                    done += (chunk > 0u) ? chunk : rem;
                }
            }
        }
        if (std::getenv("CHECK_DI313")) {
            for (size_t di = 0; di < mf.draws.size() && di < mf.draw_res.size(); ++di) {
                const auto& d = mf.draws[di];
                const auto& dr = mf.draw_res[di];
                if ((dr.vb_in_ssbo_mask & 1u) != 0u) {
                    std::printf("VB0_SSBO p=%u di=%zu vs=0x%llx fs=0x%llx vc=%u ic=%u idx=%d vb0=0x%llx str=%u lim=%u host=0x%llx\n",
                                d.pass_index, di, (unsigned long long)d.vs_gpu_va, (unsigned long long)d.fs_gpu_va,
                                d.vertex_count, d.instance_count, dr.indexed ? 1 : 0,
                                (unsigned long long)dr.vb_gpu_va[0], dr.State().vb_stride[0],
                                dr.vb_limit_bytes[0], (unsigned long long)dr.host_vb_off[0]);
                }
            }
        }
        if (std::getenv("CHECK_POST")) {
            for (uint32_t di_chk : {706u, 707u, 759u}) {
                if (di_chk < mf.draw_res.size()) {
                    const auto& dr_c = mf.draw_res[di_chk];
                    std::printf("POST_RESOLVE di=%u vb0=0x%llx lim0=%u vb_ssbo=0x%x host_vb0=0x%llx\n",
                                di_chk, (unsigned long long)dr_c.vb_gpu_va[0], dr_c.vb_limit_bytes[0],
                                dr_c.vb_in_ssbo_mask, (unsigned long long)dr_c.host_vb_off[0]);
                }
            }
        }
            if (const char* sc = std::getenv("STOP_AFTER_CS")) {
                const size_t keep = static_cast<size_t>(std::strtoull(sc, nullptr, 0)) + 1u;
                if (keep < mf.computes.size()) mf.computes.resize(keep);
            }
            if (std::getenv("DUMP_CS_DLSS")) {
            auto probe_contig = [&](uint64_t gva, uint64_t max_b) -> uint64_t {
                uint64_t got = 0;
                while (got < max_b) {
                    uint64_t c = 0;
                    uint64_t cpu = translate_span(gva + got, &c, &gmmu);
                    if (cpu < 0x100000ull || c == 0) break;
                    got += c;
                }
                return got;
            };
            for (size_t ci = 42; ci <= 56 && ci < mf.computes.size(); ++ci) {
                const auto& c = mf.computes[ci];
                std::printf("DLSS_CS[%zu] bp=%u code=0x%llx grid=%ux%ux%u blk=%ux%ux%u pid=%u\n",
                            ci, c.before_pass_index, (unsigned long long)c.code_va,
                            c.grid[0], c.grid[1], c.grid[2], c.block[0], c.block[1], c.block[2], c.pipeline_id);
                if (ci >= 44 && ci <= 55) {
                    uint64_t cpu_va = c.guest_cbuf_va[0] ? translate_va(c.guest_cbuf_va[0], &gmmu) : 0ull;
                    const uint32_t n0 = c.cbuf_size[0] / 4u;
                    if (cpu_va && fastmem) {
                        const uint32_t* w0 = reinterpret_cast<const uint32_t*>(fastmem + cpu_va);
                        for (uint32_t wi = 84; wi + 1 < n0 && wi < 256u; wi += 2u) {
                            uint64_t q = uint64_t(w0[wi]) | (uint64_t(w0[wi + 1]) << 32);
                            if (q >= 0x800000000ull && q <= 0x9000000000ull) {
                                uint64_t nxt = (wi + 3 < n0) ? (uint64_t(w0[wi + 2]) | (uint64_t(w0[wi + 3]) << 32)) : 0ull;
                                uint64_t cg = probe_contig(q, 32ull << 20);
                                std::printf("  PTR +0x%03x gva=0x%llx next_q=0x%llx contig=%llu\n",
                                            wi * 4u, (unsigned long long)q, (unsigned long long)nxt, (unsigned long long)cg);
                            }
                        }
                    }
                }
                if (ci == 42 || ci == 43 || ci == 56) {
                    auto dump_tic = [&](const char* tag, uint32_t h) {
                        uint32_t tic_idx = h & 0xFFFFFu;
                        uint32_t tsc_idx = (h >> 20) & 0xFFFu;
                        uint32_t tw[8]{}, sw[8]{};
                        if (c.tic_pool_va) {
                            uint64_t tc = translate_va(c.tic_pool_va + uint64_t(tic_idx) * 32u, &gmmu);
                            if (tc) std::memcpy(tw, fastmem + tc, 32);
                        }
                        if (c.tsc_pool_va) {
                            uint64_t sc = translate_va(c.tsc_pool_va + uint64_t(tsc_idx) * 32u, &gmmu);
                            if (sc) std::memcpy(sw, fastmem + sc, 32);
                        }
                        std::printf("  IMG %-6s h=0x%08x(tic=0x%x,tsc=0x%x) tic=[%08x %08x %08x %08x %08x %08x %08x %08x] tsc=[%08x %08x %08x]\n",
                                    tag, h, tic_idx, tsc_idx,
                                    tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6], tw[7], sw[0], sw[1], sw[2]);
                    };
                    if (ci == 43) {
                        uint64_t cpu_va = translate_va(c.guest_cbuf_va[0], &gmmu);
                        const uint32_t* w0 = reinterpret_cast<const uint32_t*>(fastmem + cpu_va);
                        for (uint32_t wi = 130; wi <= 137; ++wi) {
                            char tb[16]; std::snprintf(tb, sizeof(tb), "w%u", wi);
                            dump_tic(tb, w0[wi]);
                        }
                    } else if (ci == 56) {
                        uint64_t cpu_va = translate_va(c.guest_cbuf_va[0], &gmmu);
                        const uint32_t* w0 = reinterpret_cast<const uint32_t*>(fastmem + cpu_va);
                        for (uint32_t wi : {136u, 142u, 143u, 144u, 145u, 146u, 147u, 152u, 153u, 154u, 155u}) {
                            char tb[16]; std::snprintf(tb, sizeof(tb), "w%u", wi);
                            dump_tic(tb, w0[wi]);
                        }
                    }
                }
                for (size_t bi = 0; bi < 48u; ++bi) {
                    if (c.bound_ssbo_va[bi] != 0) {
                        std::printf("  SSBO b[%zu] hva=0x%llx sz=%u\n", bi,
                                    (unsigned long long)c.bound_ssbo_va[bi], c.bound_ssbo_sz[bi]);
                    }
                }
            }
        }
        // If ResolveDrawTextures newly promoted a layered 3D volume target, re-resolve pipelines for
        // passes whose depth attachment format became VK_FORMAT_UNDEFINED on this first frame.
        for (size_t pi = 0; pi < mf.passes.size(); ++pi) {
            const auto& fp = mf.passes[pi];
            if (fp.rt_depth < 2u || fp.draw_count == 0u) continue;
            const VkFormat new_dfmt = rec.ResolvePassDepthFormat(fp);
            if (new_dfmt != VK_FORMAT_UNDEFINED) continue;
            const bool is_depth_only = (!fp.HasAnyColorRt() && fp.zeta_va != 0);
            const bool is_swap = (fp.rt_va == swap_rt_va);
            const uint32_t rt_cnt = is_depth_only ? 0u : (fp.rt_count >= 1u && fp.rt_count <= 8u ? fp.rt_count : 1u);
            VkFormat att[8]{};
            for (uint32_t r = 0; r < rt_cnt && r < 8u; ++r) {
                const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                att[r] = (rva == 0ull) ? VK_FORMAT_UNDEFINED : rec.ResolvePassRtFormat(fp, r, rva == swap_rt_va);
            }
            const size_t d_end = std::min<size_t>(fp.first_draw + fp.draw_count, mf.draws.size());
            for (size_t di = fp.first_draw; di < d_end; ++di) {
                auto& d = mf.draws[di];
                auto* dr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
                if ((d.vs_gpu_va != 0 || (dr && dr->is_mesh_draw && dr->Mesh().mesh_gpu_va)) &&
                    (d.fs_gpu_va != 0 || !(dr && dr->is_mesh_draw) || is_depth_only)) {
                    const bool zeta_has_stencil =
                        (fp.zeta_va != 0ull) && gpu::tegra::ZetaFormatHasStencil(fp.zeta_fmt);
                    d.pipeline_id = rec.ResolveSwitch2Pipeline(
                        fastmem, d.vs_gpu_va, d.fs_gpu_va, translate_va, &gmmu,
                        dr ? dr->State().vtx_attrib_regs : nullptr, dr ? dr->State().vb_stride : nullptr,
                        d.topology, d.draw_flags, is_swap, dr, rt_cnt,
                        rt_cnt > 0 ? att[0] : VK_FORMAT_UNDEFINED, rt_cnt > 0 ? att : nullptr, new_dfmt,
                        false, nullptr, fp.msaa_samples, zeta_has_stencil);
                }
            }
        }
        const uint64_t resolved = platform::NowNs();
        if (direct && (compare || expect_complete)) {
            rec.CollectBindings(mf.draws, mf.computes, bindings, &mf.passes);
            const bool matched = replay::CompareBindings(mf.bindings, bindings);
            if (expect_complete || expect_reference) stable &= matched;
            if (expect_stable) {
                if (i == 0) initial_bindings = bindings;
                else stable &= replay::CompareBindings(initial_bindings, bindings, "restored");
            }
        }
        if (compare) rec.SetFrameProbes(&probes);
        if (compare_targets || dump_pass_dir != nullptr) {
            controls.req_pass_image_va.store(UINT64_MAX);
            rec.SetDebugState(&controls);
        }
        const uint64_t recording = platform::NowNs();
        ft = rec.RenderFrameParallel(mf.passes, mf.draws, 4u, nullptr, false,
                                     &mf.draw_res, &mf.computes, &mf.gpu_copies, &mf.inline_data, &occ);
        rec.SetFrameProbes(nullptr);
        if (pass_draws_idx >= 0 && !controls.pass_draws_text.empty()) {
            std::printf("%s", controls.pass_draws_text.c_str());
        }
        if (use_controls) rec.SetDebugState(nullptr);
        if (!ft.ok) { stable = false; break; }
        const uint64_t finish = platform::NowNs();
        if (compare_targets) stable &= targets.Check(rec.AllPassImages(), rec.ReadbackBytes(), i == 0);
        if (const char* dump_gva_s = std::getenv("MARIACHII_DUMP_SSBO")) {
            vk.DeviceWaitIdle(vk.device);
            gpu::MframeCaptureInput ci{};
            rec.CollectCaptureInputs(ci);
            const uint64_t wg = std::strtoull(dump_gva_s, nullptr, 0);
            for (const auto& b : ci.buffers) {
                if (b.flags & gpu::kStorageCpuPatch) continue;
                if (wg >= b.gpu_va && wg < b.gpu_va + b.size) {
                    const size_t off = static_cast<size_t>(wg - b.gpu_va);
                    const size_t avail = std::min<size_t>(128u, b.size - off);
                    std::printf("DUMP_SSBO gva=0x%llx base=0x%llx sz=%u off=0x%zx u64=[",
                                (unsigned long long)wg, (unsigned long long)b.gpu_va, b.size, off);
                    for (size_t k = 0; k + 8 <= avail; k += 8) {
                        uint64_t v = 0; std::memcpy(&v, b.data + off + k, 8);
                        std::printf("%s%llx", k ? " " : "", (unsigned long long)v);
                    }
                    std::printf("] stride256=[");
                    for (size_t k = 0; k < 16u && off + k * 256u + 8u <= b.size; ++k) {
                        uint64_t v = 0; std::memcpy(&v, b.data + off + k * 256u, 8);
                        std::printf("%s%llx", k ? " " : "", (unsigned long long)v);
                    }
                    std::printf("]\n");
                }
            }
        }
        if (const char* replay_test = std::getenv("MARIACHII_REPLAY_TEST"); replay_test && std::strstr(replay_test, "dump_ssbo")) {
            vk.DeviceWaitIdle(vk.device);
            gpu::MframeCaptureInput ci{};
            rec.CollectCaptureInputs(ci);
            auto dump_buf = [](const char* tag, uint64_t gva, const uint8_t* p, size_t sz, uint32_t off) {
                if (!p || off + 32u > sz) return;
                uint32_t w[8]{};
                std::memcpy(w, p + off, 32);
                uint32_t nz = 0;
                const size_t nw = sz / 4u;
                for (size_t k = 0; k < nw; ++k) {
                    uint32_t v; std::memcpy(&v, p + k * 4u, 4);
                    if (v) ++nz;
                }
                std::printf("REPLAY_%s gva=0x%llx+0x%x sz=%zu nz=%u/%zu w=[%08x %08x %08x %08x %08x %08x %08x %08x]\n",
                            tag, (unsigned long long)gva, off, sz, nz, nw,
                            w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            };
            const uint64_t watch[] = {0xb34ad6300ull, 0xb6894fe00ull, 0xb34ed2900ull, 0xb04300000ull,
                                      0xb0434ab00ull, 0xb0435ff00ull, 0xb043cf000ull, 0xb043ed600ull,
                                      0xb043fd600ull, 0xb0440d600ull, 0xb84beb800ull, 0xb85ad0000ull};
            for (const auto& sp : mf.ssbo_patches) {
                for (uint64_t wg : watch) {
                    if (wg >= sp.gpu_va && wg < sp.gpu_va + sp.data.size()) {
                        dump_buf("BEFORE", sp.gpu_va, sp.data.data(), sp.data.size(), static_cast<uint32_t>(wg - sp.gpu_va));
                        if (sp.gpu_va == 0xb34ad6300ull) {
                            dump_buf("BEFORE57", sp.gpu_va, sp.data.data(), sp.data.size(), 57u * 4u);
                            dump_buf("BEFORE187", sp.gpu_va, sp.data.data(), sp.data.size(), 187u * 4u);
                        }
                    }
                }
            }
            for (const auto& b : ci.buffers) {
                if (b.flags & gpu::kStorageCpuPatch) continue;
                for (uint64_t wg : watch) {
                    if (wg >= b.gpu_va && wg < b.gpu_va + b.size) {
                        dump_buf("AFTER", b.gpu_va, b.data, b.size, static_cast<uint32_t>(wg - b.gpu_va));
                        if (b.gpu_va == 0xb34ad6300ull) {
                            dump_buf("AFTER57", b.gpu_va, b.data, b.size, 57u * 4u);
                            dump_buf("AFTER187", b.gpu_va, b.data, b.size, 187u * 4u);
                        }
                    }
                }
            }
        }
        if (std::getenv("DUMP_CS_DLSS")) {
            auto f16_to_f_d = [](uint16_t h) -> float {
                const uint32_t s = (h & 0x8000u) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
                if (e == 0u) { float v = float(m) * (1.0f / (1 << 24)); return s ? -v : v; }
                uint32_t bits = (e == 31u) ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
                float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
            };
            auto stats_f16 = [&](const char* name, uint64_t hva, uint32_t sz) {
                if (!hva || sz < 4) return;
                uint32_t nw = std::min<uint32_t>(sz / 4u, 1048576u);
                uint32_t nz = 0, nan_c = 0, inf_c = 0;
                float mn = 1e30f, mx = -1e30f;
                double sum = 0.0;
                float first8[8]{};
                for (uint32_t w = 0; w < nw; ++w) {
                    uint32_t u = rec.TestReadSsboPoolU32(hva + uint64_t(w) * 4u);
                    for (int k = 0; k < 2; ++k) {
                        uint16_t h = uint16_t((u >> (k * 16)) & 0xFFFFu);
                        float v = f16_to_f_d(h);
                        if (w * 2 + k < 8) first8[w * 2 + k] = v;
                        if (h != 0 && h != 0x8000u) ++nz;
                        if (std::isnan(v)) ++nan_c;
                        else if (std::isinf(v)) ++inf_c;
                        else {
                            if (v < mn) mn = v;
                            if (v > mx) mx = v;
                            sum += v;
                        }
                    }
                }
                std::printf("SSBO_F16 %-18s hva=0x%llx sz=%u nz=%u/%u nan=%u inf=%u min=%.4g max=%.4g mean=%.4g f0..7=[%.3g,%.3g,%.3g,%.3g,%.3g,%.3g,%.3g,%.3g]\n",
                            name, (unsigned long long)hva, sz, nz, nw * 2u, nan_c, inf_c, mn, mx,
                            (nw * 2u > nan_c + inf_c) ? sum / double(nw * 2u - nan_c - inf_c) : 0.0,
                            first8[0], first8[1], first8[2], first8[3], first8[4], first8[5], first8[6], first8[7]);
            };
            if (mf.computes.size() > 43) {
                stats_f16("CS43_out(in)", mf.computes[43].bound_ssbo_va[1], mf.computes[43].bound_ssbo_sz[1]);
                if (mf.computes.size() == 44) {
                    if (FILE* fb = std::fopen("/tmp/mariachii_replay_diag/cs43_out.bin", "wb")) {
                        const uint64_t hva = mf.computes[43].bound_ssbo_va[1];
                        std::vector<uint32_t> tmp(1310720u / 4u);
                        for (size_t wi = 0; wi < tmp.size(); ++wi) tmp[wi] = rec.TestReadSsboPoolU32(hva + wi * 4ull);
                        std::fwrite(tmp.data(), 4, tmp.size(), fb);
                        std::fclose(fb);
                    }
                }
            }
            if (mf.computes.size() == 46) {
                auto dump_buf = [&](const char* fn, uint64_t hva, size_t nbytes) {
                    if (!hva) return;
                    if (FILE* fb = std::fopen(fn, "wb")) {
                        std::vector<uint32_t> tmp(nbytes / 4u);
                        for (size_t wi = 0; wi < tmp.size(); ++wi) tmp[wi] = rec.TestReadSsboPoolU32(hva + wi * 4ull);
                        std::fwrite(tmp.data(), 4, tmp.size(), fb);
                        std::fclose(fb);
                    }
                };
                dump_buf("/tmp/mariachii_replay_diag/cs45_in.bin",  mf.computes[45].bound_ssbo_va[1], 163840);
                dump_buf("/tmp/mariachii_replay_diag/cs45_w.bin",   mf.computes[45].bound_ssbo_va[2], 147456);
                dump_buf("/tmp/mariachii_replay_diag/cs45_out3.bin",mf.computes[45].bound_ssbo_va[3], 327680);
                dump_buf("/tmp/mariachii_replay_diag/cs45_out4.bin",mf.computes[45].bound_ssbo_va[4], 327680);
                dump_buf("/tmp/mariachii_replay_diag/cs45_b.bin",   mf.computes[45].bound_ssbo_va[5], 4096);
                std::printf("DUMPED CS45!\n");
                {
                    uint64_t ccpu = translate_va(mf.computes[45].code_va, &gmmu);
                    if (ccpu && fastmem) {
                        const uint32_t* cw = reinterpret_cast<const uint32_t*>(fastmem + ccpu);
                        int n381 = 0;
                        for (uint32_t ii = 0; ii < 4096; ++ii) {
                            uint32_t w0 = cw[ii*4+0], w1 = cw[ii*4+1], w2 = cw[ii*4+2], w3 = cw[ii*4+3];
                            uint32_t op = w0 & 0xfffu;
                            if (op == 0x94d && w1 == 0 && w2 == 0) break; // EXIT? check
                            if (op == 0x381 || op == 0x981 || op == 0xfae || op == 0x388 || op == 0x988) {
                                uint32_t sz = (w2 >> 9) & 7u;
                                uint32_t rd = (w0 >> 16) & 0xffu;
                                uint32_t ra = (w0 >> 24) & 0xffu;
                                uint32_t rb = (w1 >> 0) & 0xffu;
                                uint32_t pred = (w0 >> 12) & 0xfu;
                                std::printf("SASS[%4u] op=0x%03x pred=%u rd=R%u ra=R%u rb=R%u sz=%u w=[%08x %08x %08x %08x]\n",
                                            ii, op, pred, rd, ra, rb, sz, w0, w1, w2, w3);
                                if (++n381 > 120) break;
                            }
                        }
                    }
                }
            }
            if (mf.computes.size() == 45) {
                auto dump_buf = [&](const char* fn, uint64_t hva, size_t nbytes) {
                    if (!hva) return;
                    if (FILE* fb = std::fopen(fn, "wb")) {
                        std::vector<uint32_t> tmp(nbytes / 4u);
                        for (size_t wi = 0; wi < tmp.size(); ++wi) tmp[wi] = rec.TestReadSsboPoolU32(hva + wi * 4ull);
                        std::fwrite(tmp.data(), 4, tmp.size(), fb);
                        std::fclose(fb);
                    }
                };
                dump_buf("/tmp/mariachii_replay_diag/cs44_w1.bin", mf.computes[44].bound_ssbo_va[2], 12288);
                dump_buf("/tmp/mariachii_replay_diag/cs44_w2.bin", mf.computes[44].bound_ssbo_va[3], 4096);
                dump_buf("/tmp/mariachii_replay_diag/cs44_b1.bin", mf.computes[44].bound_ssbo_va[5], 4096);
                dump_buf("/tmp/mariachii_replay_diag/cs44_b2.bin", mf.computes[44].bound_ssbo_va[8], 4096);
                dump_buf("/tmp/mariachii_replay_diag/cs44_out4.bin", mf.computes[44].bound_ssbo_va[4], 1310720);
                dump_buf("/tmp/mariachii_replay_diag/cs44_out6.bin", mf.computes[44].bound_ssbo_va[6], 655360);
                dump_buf("/tmp/mariachii_replay_diag/cs44_out7.bin", mf.computes[44].bound_ssbo_va[7], 655360);
                std::printf("DUMPED CS44 weights & outputs!\n");
            }
            if (mf.computes.size() > 56) {
                stats_f16("CS44_w2", mf.computes[44].bound_ssbo_va[2], mf.computes[44].bound_ssbo_sz[2]);
                stats_f16("CS44_out4", mf.computes[44].bound_ssbo_va[4], mf.computes[44].bound_ssbo_sz[4]);
                stats_f16("CS45_w2", mf.computes[45].bound_ssbo_va[2], mf.computes[45].bound_ssbo_sz[2]);
                stats_f16("CS47_w2", mf.computes[47].bound_ssbo_va[2], mf.computes[47].bound_ssbo_sz[2]);
                stats_f16("CS55_out(CS56_in)", mf.computes[56].bound_ssbo_va[1], mf.computes[56].bound_ssbo_sz[1]);
                if (FILE* fb = std::fopen("/tmp/mariachii_replay_diag/cs55_out.bin", "wb")) {
                    const uint64_t hva = mf.computes[56].bound_ssbo_va[1];
                    std::vector<uint32_t> tmp(3276800u / 4u);
                    for (size_t wi = 0; wi < tmp.size(); ++wi) tmp[wi] = rec.TestReadSsboPoolU32(hva + wi * 4ull);
                    std::fwrite(tmp.data(), 4, tmp.size(), fb);
                    std::fclose(fb);
                }
            }
            const uint8_t* rb0 = rec.ReadbackBytes();
            for (const auto& e : rec.AllPassImages()) {
                if (e.compute && e.pass == 57 && rb0) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(rb0 + e.offset);
                    std::printf("CS57_EXP rt=%u va=0x%llx %ux%u fmt=%d val0=%.6g (0x%04x)\n",
                                e.rt, (unsigned long long)e.va, e.width, e.height, (int)e.format,
                                f16_to_f_d(p16[0]), p16[0]);
                }
            }
        }
        if (dump_pass_dir != nullptr && i == 0) {
            auto u11_to_f = [](uint32_t v) -> float {
                const uint32_t e = (v >> 6) & 0x1Fu, m = v & 0x3Fu;
                if (e == 0u) return static_cast<float>(m) * (1.0f / (1 << 20));
                if (e == 31u) return 1.0f;
                const uint32_t bits = ((e + 112u) << 23) | (m << 17);
                float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
            };
            auto u10_to_f = [](uint32_t v) -> float {
                const uint32_t e = (v >> 5) & 0x1Fu, m = v & 0x1Fu;
                if (e == 0u) return static_cast<float>(m) * (1.0f / (1 << 19));
                if (e == 31u) return 1.0f;
                const uint32_t bits = ((e + 112u) << 23) | (m << 18);
                float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
            };
            auto clamp8 = [](float f) -> uint8_t {
                if (!(f > 0.0f)) return 0u;
                if (f >= 1.0f) return 255u;
                return static_cast<uint8_t>(f * 255.0f + 0.5f);
            };
            auto f16_to_f = [](uint16_t h) -> float {
                const uint32_t s = (h & 0x8000u) << 16;
                const uint32_t e = (h >> 10) & 0x1Fu;
                const uint32_t m = h & 0x3FFu;
                uint32_t bits = 0u;
                if (e == 0u) {
                    const float v = static_cast<float>(m) * (1.0f / (1 << 24));
                    return s ? -v : v;
                } else if (e == 31u) {
                    bits = s | 0x7F800000u | (m << 13);
                } else {
                    bits = s | ((e + 112u) << 23) | (m << 13);
                }
                float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
            };
            const uint8_t* rb = rec.ReadbackBytes();
            for (const auto& e : rec.AllPassImages()) {
                if (e.width == 0 || e.height == 0) continue;
                const bool is_depth = (e.aspect == VK_IMAGE_ASPECT_DEPTH_BIT);
                if (!is_depth && e.aspect != VK_IMAGE_ASPECT_COLOR_BIT) continue;
                const bool is_d16 = is_depth && e.format == VK_FORMAT_D16_UNORM;
                const bool is_r8 = e.format == VK_FORMAT_R8_UNORM;
                const bool is_rg8 = e.format == VK_FORMAT_R8G8_UNORM;
                const bool is_f16x4 = (e.format == VK_FORMAT_R16G16B16A16_SFLOAT);
                const bool is_u16x4 = (e.format == VK_FORMAT_R16G16B16A16_UNORM);
                const bool is_f16x2 = (e.format == VK_FORMAT_R16G16_SFLOAT);
                const bool is_f16x1 = (e.format == VK_FORMAT_R16_SFLOAT);
                const bool is_a2b10 = (e.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
                const bool is_snorm8 = (e.format == VK_FORMAT_R8G8B8A8_SNORM);
                if (!is_depth && !is_r8 && !is_rg8 && !is_f16x4 && !is_u16x4 && !is_f16x2 && !is_f16x1 &&
                    !is_a2b10 && !is_snorm8 &&
                    e.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                    e.format != VK_FORMAT_R8G8B8A8_UNORM && e.format != VK_FORMAT_R8G8B8A8_SRGB &&
                    e.format != VK_FORMAT_B8G8R8A8_UNORM && e.format != VK_FORMAT_B8G8R8A8_SRGB) continue;
                const size_t n = static_cast<size_t>(e.width) * e.height;
                const size_t bpp = (is_f16x4 || is_u16x4) ? 8u : (is_f16x1 || is_d16 || is_rg8) ? 2u :
                                   is_r8 ? 1u : 4u;
                if (e.bytes < n * bpp) continue;
                std::vector<uint32_t> rgba(n);
                if (is_depth) {
                    const auto* srcf = reinterpret_cast<const float*>(rb + e.offset);
                    const auto* src16 = reinterpret_cast<const uint16_t*>(rb + e.offset);
                    for (size_t k = 0; k < n; ++k) {
                        const float z = is_d16 ? float(src16[k]) / 65535.0f : srcf[k];
                        float d = std::pow(std::clamp(z, 0.0f, 1.0f), 0.25f);
                        uint8_t v = clamp8(d);
                        rgba[k] = uint32_t(v) | (uint32_t(v) << 8) | (uint32_t(v) << 16) | 0xFF000000u;
                    }
                } else if (is_r8 || is_rg8) {
                    const uint8_t* src = rb + e.offset;
                    for (size_t k = 0; k < n; ++k) {
                        const uint32_t r = src[k * bpp];
                        const uint32_t g = is_rg8 ? src[k * bpp + 1] : r;
                        rgba[k] = r | (g << 8) | ((is_rg8 ? 0u : r) << 16) | 0xFF000000u;
                    }
                } else if (is_f16x4) {
                    const auto* src16 = reinterpret_cast<const uint16_t*>(rb + e.offset);
                    for (size_t k = 0; k < n; ++k) {
                        const uint8_t r = clamp8(f16_to_f(src16[k * 4u + 0u]));
                        const uint8_t g = clamp8(f16_to_f(src16[k * 4u + 1u]));
                        const uint8_t b = clamp8(f16_to_f(src16[k * 4u + 2u]));
                        rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                  (static_cast<uint32_t>(b) << 16) | 0xFF000000u;
                    }
                } else if (is_u16x4) {
                    const auto* src16 = reinterpret_cast<const uint16_t*>(rb + e.offset);
                    size_t nz = 0;
                    for (size_t k = 0; k < n; ++k) {
                        if (src16[k * 4u + 0u] || src16[k * 4u + 1u]) ++nz;
                        const uint8_t r = static_cast<uint8_t>(src16[k * 4u + 0u] >> 8);
                        const uint8_t g = static_cast<uint8_t>(src16[k * 4u + 1u] >> 8);
                        const uint8_t b = (src16[k * 4u + 0u] || src16[k * 4u + 1u]) ? 200u : 0u;
                        rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                  (static_cast<uint32_t>(b) << 16) | 0xFF000000u;
                    }
                    if (std::getenv("DUMP_CS_DLSS")) {
                        std::printf("U16X4 %s_%03u_rt%u va=0x%llx nz=%zu/%zu\n",
                                    e.compute ? "cs" : "p", e.pass, e.rt, (unsigned long long)e.va, nz, n);
                    }
                } else if (is_f16x1) {
                    const auto* src16 = reinterpret_cast<const uint16_t*>(rb + e.offset);
                    for (size_t k = 0; k < n; ++k) {
                        const uint8_t v = clamp8(f16_to_f(src16[k]));
                        rgba[k] = uint32_t(v) | (uint32_t(v) << 8) | (uint32_t(v) << 16) | 0xFF000000u;
                    }
                } else if (is_f16x2) {
                    const auto* src16 = reinterpret_cast<const uint16_t*>(rb + e.offset);
                    if (e.compute && e.pass == 42 && e.rt == 4 && std::getenv("DUMP_CS_DLSS")) {
                        struct Pt { const char* name; uint32_t x, y; };
                        const Pt pts[] = {
                            {"sky", 300, 100}, {"sky_r", 960, 100}, {"vine_arch", 1450, 200},
                            {"vine_ghost", 1650, 200}, {"sky_far_r", 1850, 200}, {"hill", 960, 300},
                            {"subject_head", 900, 560}, {"subject_body", 870, 650}, {"ghost_subject_l1", 800, 620},
                            {"grass_right", 1200, 620}, {"ground", 960, 900}
                        };
                        for (const auto& pt : pts) {
                            if (pt.x >= e.width || pt.y >= e.height) continue;
                            size_t idx = (size_t(pt.y) * e.width + pt.x) * 2u;
                            std::printf("MV42 %-16s (%4u,%4u): mv=(%+.4f, %+.4f)\n",
                                        pt.name, pt.x, pt.y, f16_to_f(src16[idx]), f16_to_f(src16[idx + 1]));
                        }
                    }
                    for (size_t k = 0; k < n; ++k) {
                        const uint8_t r = clamp8(0.5f + f16_to_f(src16[k * 2u + 0u]) * 0.025f);
                        const uint8_t g = clamp8(0.5f + f16_to_f(src16[k * 2u + 1u]) * 0.25f);
                        rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                  (128u << 16) | 0xFF000000u;
                    }
                } else {
                    const auto* src32 = reinterpret_cast<const uint32_t*>(rb + e.offset);
                    if (is_a2b10) {
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t w = src32[k];
                            const uint8_t r = static_cast<uint8_t>((w & 0x3FFu) >> 2);
                            const uint8_t g = static_cast<uint8_t>(((w >> 10) & 0x3FFu) >> 2);
                            const uint8_t b = static_cast<uint8_t>(((w >> 20) & 0x3FFu) >> 2);
                            rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                      (static_cast<uint32_t>(b) << 16) | 0xFF000000u;
                        }
                    } else if (is_snorm8) {
                        const auto* s8 = reinterpret_cast<const int8_t*>(rb + e.offset);
                        for (size_t k = 0; k < n; ++k) {
                            const uint8_t r = static_cast<uint8_t>(std::clamp(int(s8[k * 4u + 0u]) + 128, 0, 255));
                            const uint8_t g = static_cast<uint8_t>(std::clamp(int(s8[k * 4u + 1u]) + 128, 0, 255));
                            const uint8_t b = static_cast<uint8_t>(std::clamp(int(s8[k * 4u + 2u]) + 128, 0, 255));
                            rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                      (static_cast<uint32_t>(b) << 16) | 0xFF000000u;
                        }
                    } else if (e.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t w = src32[k];
                            const uint8_t r = clamp8(u11_to_f(w & 0x7FFu));
                            const uint8_t g = clamp8(u11_to_f((w >> 11) & 0x7FFu));
                            const uint8_t b = clamp8(u10_to_f((w >> 22) & 0x3FFu));
                            rgba[k] = static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8) |
                                      (static_cast<uint32_t>(b) << 16) | 0xFF000000u;
                        }
                    } else {
                        std::memcpy(rgba.data(), src32, n * 4u);
                    }
                }
                char pbuf[512];
                char checkpoint[32]{};
                if (e.after_draws) std::snprintf(checkpoint, sizeof(checkpoint), "_after%05u", e.after_draws);
                std::snprintf(pbuf, sizeof(pbuf), "%s/%s_%03u_%s%u_%llx%s.png", dump_pass_dir,
                              e.compute ? "cs" : "p", e.pass, is_depth ? "z" : "rt", e.rt,
                              (unsigned long long)e.va, checkpoint);
                const VkFormat wf = (is_depth || is_r8 || is_rg8 || is_f16x4 || is_u16x4 || is_f16x2 || is_f16x1 ||
                                     e.format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
                                        ? VK_FORMAT_R8G8B8A8_UNORM : e.format;
                WritePng(pbuf, rgba.data(), e.width, e.height, wf);
            }
        }
        if (depth_window.count) {
            uint32_t seen = 0;
            const auto plane = depth_window.color ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
            for (const auto& e : rec.AllPassImages())
                if (e.pass == depth_window.pass && e.after_draws && e.aspect == plane &&
                    e.after_draws == depth_window.first + seen * depth_window.step) ++seen;
            if (seen != depth_window.count) {
                std::fprintf(stderr, "replay: incomplete %s checkpoints %u/%u\n",
                             depth_window.color ? "color" : "depth", seen, depth_window.count);
                return 1;
            }
        }
        const auto* pixels = rec.ReadbackRgbaPtr();
        constexpr size_t count = gpu::ParallelRecorder::kRtWidth * gpu::ParallelRecorder::kRtHeight;
        if (!pixels) { stable = false; break; }
        if (expect_nonblack && std::none_of(pixels, pixels + count, [](auto p) { return p & 0xffffffu; }))
            stable = false;
        if (compare) {
            const bool matches = replay::ComparePixels(mf.reference, mf.reference_format, pixels,
                                                        rec.ReadbackFormat(), "live", diff_out ? &diff : nullptr);
            const bool pass_match = replay::CompareProbes(mf.probes, probes, "live", compare_passes);
            if (expect_reference) stable &= matches && pass_match;
            if (diff_out && !WritePng(diff_out, diff.data(), 1920, 1080, VK_FORMAT_R8G8B8A8_UNORM)) stable = false;
        }
        if (expect_stable && !is_torture_iter) {
            if (i == 0) {
                reference.assign(pixels, pixels + count);
                initial_probes = probes;
            } else {
                stable &= replay::ComparePixels(reference, rec.ReadbackFormat(), pixels, rec.ReadbackFormat(),
                                                "restored", nullptr);
                if (direct) stable &= replay::CompareProbes(initial_probes, probes, "restored", compare_passes);
            }
        }
        if (repeat_live >= 2 && !is_torture_iter) {
            if (i == 0) {
                live_base_pixels.assign(pixels, pixels + count);
            } else {
                const auto ds = ComputePixelDiffStats(live_base_pixels.data(), rec.ReadbackFormat(),
                                                      pixels, rec.ReadbackFormat(), count);
                std::printf("replay: repeat_live frame=%d mae=%.4f max_ch=%u diff_gt20_pct=%.4f white_gt245_pct=%.4f\n",
                            i, ds.mae, ds.max_ch, ds.diff_gt20_pct, ds.white_gt245_pct);
                if (expect_stable || repeat_live_mae_set) {
                    const double mae_lim = expect_stable ? 0.05 : repeat_live_max_mae;
                    if (ds.mae > mae_lim || ds.diff_gt20_pct > 2.0 || ds.white_delta_pct > 5.0) {
                        std::fprintf(stderr, "replay: repeat_live divergence on frame %d (mae=%.4f gt20=%.4f%% wdelta=%.4f%%)\n",
                                     i, ds.mae, ds.diff_gt20_pct, ds.white_delta_pct);
                        stable = false;
                    }
                }
            }
        }
        if (torture_aliasing) {
            if (i == 0) {
                torture_base_pixels.assign(pixels, pixels + count);
            } else if (is_torture_iter) {
                const auto ts = ComputePixelDiffStats(torture_base_pixels.data(), rec.ReadbackFormat(),
                                                      pixels, rec.ReadbackFormat(), count);
                const bool t_ok = (ts.mae <= 0.05 && ts.diff_gt20_pct <= 0.01 && ts.white_delta_pct <= 0.1);
                std::printf("replay: torture_aliasing rt_alias_va=0x%llx(%d) ssbo_alias_va=0x%llx(%d) mae=%.4f max_ch=%u gt20=%.4f%% %s\n",
                            static_cast<unsigned long long>(torture_info.rt_alias_va),
                            torture_info.injected_rt ? 1 : 0,
                            static_cast<unsigned long long>(torture_info.ssbo_alias_va),
                            torture_info.injected_ssbo ? 1 : 0,
                            ts.mae, ts.max_ch, ts.diff_gt20_pct, t_ok ? "PASS" : "FAIL");
                if (!t_ok) stable = false;
            }
        }
        std::printf("replay: %s %d restore=%.2f resolve=%.2f checks=%.2f record=%.2f submit+wait=%.2f "
                    "gpu=%.2f render+readback=%.2f iteration=%.2f ms\n",
                    !i ? "cold" : is_torture_iter ? "torture" : is_live_repeat_iter ? "live" : restored ? "restored" : "warm",
                    i + 1, (start - begin) / 1e6,
                    (resolved - start) / 1e6, (recording - resolved) / 1e6,
                    ft.cpu_record_ms, ft.cpu_submit_wait_ms, ft.gpu_busy_ms, (finish - recording) / 1e6,
                    (finish - begin) / 1e6);
    }
    const uint64_t tr1 = platform::NowNs();

    bool success = false;
    const uint32_t* final_pixels = (!torture_base_pixels.empty() && torture_aliasing)
                                       ? torture_base_pixels.data()
                                       : rec.ReadbackRgbaPtr();
    if (ft.ok && final_pixels) {
        const auto* pixels = final_pixels;
        const size_t count = gpu::ParallelRecorder::kRtWidth * gpu::ParallelRecorder::kRtHeight;
        size_t i = 0;
        while (i < count && (pixels[i] & 0x00ffffffu) == 0u) ++i;
        if (i == count) {
            std::fprintf(stderr, "replay: black RGB output, check missing capture inputs\n");
        }
        if (WritePng(out_png, pixels, gpu::ParallelRecorder::kRtWidth,
                     gpu::ParallelRecorder::kRtHeight, rec.ReadbackFormat())) {
            success = stable && (!expect_nonblack || i < count);
            std::printf("replay: rendered -> %s (%ux%u) | total=%.1f ms (runs=%d, gpu=%.2f ms, passes=%u, draws=%u)\n",
                        out_png, gpu::ParallelRecorder::kRtWidth, gpu::ParallelRecorder::kRtHeight,
                        static_cast<double>(tr1 - t0) / 1e6,
                        total_runs,
                        ft.gpu_busy_ms, ft.passes_recorded, ft.draws_recorded);
        } else {
            std::fprintf(stderr, "replay: could not write %s\n", out_png);
        }
    } else {
        std::fprintf(stderr, "replay: RenderFrameParallel failed\n");
    }

    const size_t live = vk.dm_live;
    if (!replay::FinishReplay(rec, vk, success && verify_resources, fastmem, translate_span_ts, &gmmu)) success = false;
    vk.Shutdown();
    if (gpu_dm_mib) {
        ps5_memory_stats dm{};
        const bool clean = ps5_memory_query(&dm) && dm.free_bytes == dm.total_bytes;
        std::printf("replay: GPU DM capacity=%llu MiB peak=%zu KiB live=%zu KiB outstanding=%zu KiB clean=%d\n",
                    static_cast<unsigned long long>(gpu_dm_mib), vk.dm_peak >> 10, live >> 10, vk.dm_live >> 10, clean);
        success = success && vk.dm_peak && !vk.dm_live && clean;
    }
    munmap(fm_raw, kArenaSize);
    return success ? 0 : 1;
}
