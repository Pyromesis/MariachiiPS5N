// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

namespace mariachii::replay_detail {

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


// Seed read-only v4 SSBO snapshots into fastmem BEFORE applying mf.pages so
// clean RO SSBOs whose guest pages were skipped by PS5 dirty-page tracking
// remain coherent on Frame 1+ (--repeat-live / .mseq) without ever overwriting
// captured guest mf.pages or GPU-written (kStorageWritten) CPU aliases.
void SeedReadOnlySsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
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
void SeedCpuPatchSsboPagesIntoFastmem(uint8_t* fastmem, size_t arena_size,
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

bool ApplySequenceInputs(gpu::ParallelRecorder& rec, const gpu::MframeData& frame,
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


} // namespace mariachii::replay_detail
