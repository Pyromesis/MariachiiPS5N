// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "replay_internal.h"

namespace mariachii::replay_detail {

int RunSingleFrameReplay(const ReplayCliOpts& opts) {
    const char* mframe_path = opts.mframe_path;
    const uint64_t gpu_dm_mib = opts.gpu_dm_mib;
    const char* out_png = opts.out_png;
    const bool pass_dump = opts.pass_dump;
    [[maybe_unused]] const bool sw_llvmpipe = opts.sw_llvmpipe;
    const bool subgroup_hmma = opts.subgroup_hmma;
    const bool expect_nonblack = opts.expect_nonblack;
    const bool expect_stable = opts.expect_stable;
    const bool compare_targets = opts.compare_targets;
    const bool mesh_reserve = opts.mesh_reserve;
    const auto depth_window = opts.depth_window;
    const bool expect_complete = opts.expect_complete;
    const bool expect_reference = opts.expect_reference;
    const bool coverage = opts.coverage;
    const bool compare_passes = opts.compare_passes;
    const bool restored = opts.restored;
    const bool profile = opts.profile;
    const char* ref_out = opts.ref_out;
    const char* diff_out = opts.diff_out;
    const char* manifest = opts.manifest;
    const char* dump_pass_dir = opts.dump_pass_dir;
    const int repeat = opts.repeat;
    const int repeat_live = opts.repeat_live;
    const double repeat_live_max_mae = opts.repeat_live_max_mae;
    [[maybe_unused]] const bool repeat_live_mae_set = opts.repeat_live_mae_set;
    const bool torture_aliasing = opts.torture_aliasing;
    const bool from_stage1 = opts.from_stage1;
    const bool no_history = opts.no_history;
    const bool inspect_history = opts.inspect_history;
    const bool verify_resources = opts.verify_resources;
    [[maybe_unused]] const bool force_seq = opts.force_seq;
    const int32_t pass_draws_idx = opts.pass_draws_idx;
    const int32_t inspect_pass_idx = opts.inspect_pass_idx;
    const int32_t inspect_cs_idx = opts.inspect_cs_idx;
    const uint64_t inspect_fs_va = opts.inspect_fs_va;
    const bool inspect_frame = opts.inspect_frame;
    const auto& reject_vas = opts.reject_vas;
    [[maybe_unused]] const uint32_t serial_ns_limit = opts.serial_ns_limit;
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

} // namespace mariachii::replay_detail
