// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_compute_state.h"
#include "gpu/parallel_recorder_upload.h"
#include "gpu/recorder_buffers_inl.h"
#include "shader/descriptor_plan.h"
#include "gpu/attachment_plan.h"
#include "gpu/depth_reservation.h"
#include "platform/memory_account.h"
#include "kernel/deadline_sched.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <time.h>

namespace mariachii::gpu {

using namespace resolve_internal;

void ParallelRecorder::ResolveComputeDispatches(const uint8_t* fastmem_base,
                                                std::vector<ComputeDispatchPacket>& computes,
                                                uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                void* user,
                                                bool* io_cb_open,
                                                TranslateSpanFn translate_span,
                                                bool defer_gw_sync,
                                                TranslateSpanWorkerFn translate_span_ts,
                                                const std::vector<GpuCopyPacket>* gpu_copies,
                                                const std::vector<PassBatch>* passes) {
    cs_array_elems_.clear();
    cs_array_spans_.clear();
    comp_bindless_table_bases_.assign(computes.size() * 2u, 0ull);
    if (io_cb_open == nullptr) g_bt_scratch.Clear();
    if (!initialized_ || fastmem_base == nullptr || translate_va == nullptr || computes.empty()) return;
    const uint32_t cs_ssbo_reset_start = ssbo_pool_reset_count_;
    bool local_cb_open = false;
    bool& cb_open = io_cb_open ? *io_cb_open : local_cb_open;
    uint64_t last_cs_tic_va = 0, last_cs_tic_cpu = 0, last_cs_tic_contig = 0;
    uint64_t last_cs_tsc_va = 0, last_cs_tsc_cpu = 0, last_cs_tsc_contig = 0;
    const uint64_t ring_base = ubo_ring_.GpuBase();
    const uint64_t ring_end = ring_base + ubo_ring_.Capacity();
    const uint8_t* ring_cpu = ubo_ring_.MappedBase();
    uint32_t last_cs_pid = 0;
    const shader::CompiledPipeline* last_cs_cp = nullptr;
    using CsTscSlot = ComputeBindingState::CsTscSlot;
    using CsSsboSlot = ComputeBindingState::CsSsboSlot;
    using CsTicSlot = ComputeBindingState::CsTicSlot;
    static CsTscSlot s_cs_tsc[1024];
    constexpr uint32_t kCsSsboSets = ComputeBindingState::kCsSsboSets;
    static CsSsboSlot s_cs_ssbo[kCsSsboSets][2];
    static uint8_t s_cs_ssbo_rr[kCsSsboSets];
    static CsTicSlot s_cs_tic[2048];
    static uint32_t s_cs_epoch = 0;
    static uint32_t s_cs_tic_epoch = 0;
    if (++s_cs_epoch == 0u) {
        std::memset(s_cs_tsc, 0, sizeof(s_cs_tsc));
        std::memset(s_cs_ssbo, 0, sizeof(s_cs_ssbo));
        std::memset(s_cs_ssbo_rr, 0, sizeof(s_cs_ssbo_rr));
        s_cs_epoch = 1u;
    }
    if (++s_cs_tic_epoch == 0u) {
        std::memset(s_cs_tic, 0, sizeof(s_cs_tic));
        s_cs_tic_epoch = 1u;
    }

    using CsSpanProbeSlot = ComputeBindingState::CsSpanProbeSlot;
    constexpr uint32_t kCsSpanProbeSlots = ComputeBindingState::kCsSpanProbeSlots;
    static CsSpanProbeSlot s_cs_span_probe[kCsSpanProbeSlots];
    const uint64_t cs_tlb_ep = cur_tlb_epoch_;
    const bool prof_comp = dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    std::memset(prof_ssbo_fence_waits_, 0, sizeof(prof_ssbo_fence_waits_));
    std::memset(prof_ssbo_fence_reasons_, 0, sizeof(prof_ssbo_fence_reasons_));
    const uint64_t cur_cs_seq = gpu_submit_seq_ + 1ull;
    const uint32_t cur_cs_frame32 = static_cast<uint32_t>(cur_cs_seq);
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx < ssbo_entries_.size()) {
            ssbo_entries_[gidx].first_gpu_write_cs_idx = UINT32_MAX;
            ssbo_entries_[gidx].last_gpu_write_cs_idx = UINT32_MAX;
            ssbo_entries_[gidx].first_gpu_write_pass = UINT32_MAX;
        }
    }
    ComputeResolveState frame{
        fastmem_base, computes, translate_va, user, defer_gw_sync, ring_base, ring_end,
        ring_cpu, prof_comp, cur_cs_frame32,
    };
    BuildGpuCopyDstRanges(gpu_copies, cur_cs_seq);
    RefreshAllGwRanges();
    // Layer 3A: Pre-scan cold unique compute shaders and translate SM86 SASS -> SPIR-V in parallel
    // across CCX-1 workers whenever >= 2 cold compute shaders arrive in the same frame.
    using PrecompiledCs = ComputeWorkerBatch::PrecompiledCs;
    std::vector<PrecompiledCs> precompiled_cs;
    if (translate_span_ts != nullptr && computes.size() >= 2u && (sw2_compute_pipe_hash_.empty() || computes.size() < 16u || has_any_batch_transfer_cs_ || capture_reads_ != nullptr || fastmem_base == nullptr)) {
        if (sw2_compute_pipe_hash_.empty()) {
            sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        }
        for (const auto& c : computes) {
            if (c.code_va < 0x100000ull || c.grid[0] == 0 || c.grid[1] == 0 || c.grid[2] == 0) continue;
            const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                    (static_cast<uint64_t>(c.block[1]) << 16) |
                                    (static_cast<uint64_t>(c.block[2]) << 32);
            uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
            ch ^= ch >> 33;
            ch *= 0xff51afd7ed558ccdull;
            ch ^= ch >> 33;
            const size_t cmask = sw2_compute_pipe_hash_.size() - 1u;
            size_t cslot = static_cast<size_t>(ch) & cmask;
            bool cached = false;
            for (size_t pr = 0; pr < sw2_compute_pipe_hash_.size(); ++pr) {
                const int32_t ei = sw2_compute_pipe_hash_[cslot];
                if (ei < 0) break;
                const auto& e = sw2_compute_pipes_[static_cast<size_t>(ei)];
                if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) {
                    cached = true;
                    break;
                }
                cslot = (cslot + 1u) & cmask;
            }
            if (cached) continue;
            bool dup = false;
            for (const auto& p : precompiled_cs) {
                if (p.code_va == c.code_va && p.wg_key == wg_key && p.shared_mem == c.shared_mem) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            PrecompiledCs pc{};
            pc.code_va = c.code_va;
            pc.wg_key = wg_key;
            pc.shared_mem = c.shared_mem;
            pc.cs_cpu = translate_va(c.code_va, user);
            const uint64_t tic_cpu = (c.tic_pool_va != 0) ? translate_va(c.tic_pool_va, user) : 0ull;
            pc.env_ctx.fastmem_base = fastmem_base;
            pc.env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull)
                                          ? (fastmem_base + tic_cpu) : nullptr;
            pc.env_ctx.tic_pool_gpu_va = c.tic_pool_va;
            pc.env_ctx.workgroup_size[0] = c.block[0];
            pc.env_ctx.workgroup_size[1] = c.block[1];
            pc.env_ctx.workgroup_size[2] = c.block[2];
            pc.env_ctx.shared_mem_size = c.shared_mem;
            pc.env_ctx.local_mem_size = c.local_mem;
            for (uint32_t cb = 0; cb < 8u; ++cb) {
                if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0 &&
                    (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                    pc.env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                    pc.env_ctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                } else if (c.guest_cbuf_va[cb] != 0) {
                    const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                    if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                        pc.env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                        pc.env_ctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0) ? c.cbuf_size[cb] : 0x10000u;
                    }
                }
            }
            pc.env_ctx.is_proprietary_driver = (c.qmd_major < 3u);
            pc.env_ctx.is_maxwell_sass = c.is_maxwell_sass;
            if (c.is_maxwell_sass && c.tex_cb_slot < 18u) {
                pc.env_ctx.tex_cb_slot = c.tex_cb_slot;
                pc.env_ctx.has_tex_cb_slot = true;
            }
            precompiled_cs.push_back(std::move(pc));
        }
        if (precompiled_cs.size() >= 2u) {
            if (constant_snapshot_active_) FinishConstantSnapshot();
            struct CsParCtx {
                const uint8_t* fastmem_base;
                TranslateSpanWorkerFn translate_span_ts;
                void* user;
                PrecompiledCs* items;
                uint32_t count;
                std::atomic<uint32_t> next{0u};
            } pctx{fastmem_base, translate_span_ts, user, precompiled_cs.data(),
                   static_cast<uint32_t>(precompiled_cs.size()), {0u}};
            uint32_t max_w = kMaxWorkers;
#ifndef MARIACHII_HOST_BUILD
            uint64_t free_dm = 0, largest = 0;
            if (platform::GetCachedDmStats(&free_dm, &largest)) {
                if (free_dm < (160ull << 20)) max_w = 1u;
                else if (free_dm < (224ull << 20)) max_w = 2u;
            } else {
                max_w = 2u;
            }
#endif
            sched::ScopedBlockingCompile pre_cs_compile_guard(&sched::g_deadline_budget);
            RunParallelExact(
                pctx.count, max_w,
                [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                    auto* ctx = static_cast<CsParCtx*>(u);
                    struct LocalTrans {
                        TranslateSpanWorkerFn fn;
                        void* user;
                        uint32_t wid;
                    } lt{ctx->translate_span_ts, ctx->user, wid};
                    auto ts_cb = [](uint64_t gva, void* lu) -> uint64_t {
                        const auto* l = static_cast<const LocalTrans*>(lu);
                        return l->fn(gva, nullptr, l->wid, l->user);
                    };
                    for (;;) {
                        const uint32_t ji = ctx->next.fetch_add(1u, std::memory_order_relaxed);
                        if (ji >= ctx->count) break;
                        auto& it = ctx->items[ji];
                        it.env_ctx.translate_va = ts_cb;
                        it.env_ctx.translate_user = &lt;
                        it.out = shader::CompileSwitch2ComputeToSpirv(ctx->fastmem_base, it.cs_cpu, it.code_va, &it.env_ctx);
                    }
                },
                &pctx);
        } else {
            precompiled_cs.clear();
        }
    }
    uint64_t pc_pipe = 0, pc_ssbo_hit = 0, pc_ssbo_probe = 0, pc_ssbo_res = 0, pc_tex_cache = 0, pc_post = 0;
    uint32_t pn_ssbo_hit = 0, pn_ssbo_probe = 0, pn_ssbo_res = 0, pn_tex_cache = 0, pn_tex_sparse = 0;
    uint8_t* cs_ephem_cpu = nullptr;
    uint64_t cs_ephem_gpu = 0ull;
    uint32_t cs_ephem_rem = 0u;
    const uint64_t ubo_cap_cs = ubo_ring_.Capacity();
    const bool par_cs_run = (translate_span_ts != nullptr && fastmem_base != nullptr &&
                             computes.size() >= 16u && !has_any_batch_transfer_cs_ &&
                             capture_reads_ == nullptr && !sw2_compute_pipe_hash_.empty() &&
                             !(constant_snapshot_active_ && computes.size() <= 32u && steady_3d_frames_ >= 4u));
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
        cs_par_ephem_[w].clear();
    }
    uint32_t pn_par_full = 0u, pn_par_part = 0u;
    uint64_t pc_par_ns = 0ull;
    if (par_cs_run) {
        ComputeWorkerBatch batch{translate_span_ts, cur_cs_seq, precompiled_cs, ubo_cap_cs,
                                 pn_par_full, pn_par_part, pc_par_ns};
        ResolveComputeWorkers(frame, batch);
    }
    // A later binding can create or grow a writer after a reader has already
    // been snapshotted. Recheck the guest extent, never the padded ring slot.
    auto rebind_cs_read = [&](uint32_t epoch, ComputeDispatchPacket& c, uint16_t bi,
                              uint64_t gva, uint32_t explicit_sz) {
        const uint32_t size = explicit_sz ? explicit_sz : std::min(c.bound_ssbo_sz[bi], 4u * 1024u * 1024u);
        if (!size || !OverlapsRecentGwOrAll(epoch, gva, size)) return;
        uint32_t hsz = 0u;
        const uint64_t hva = ResolvePersistentSsbo(
            fastmem_base, gva, size, false, translate_va, user, &hsz, translate_span,
            defer_gw_sync, /*exact_size=*/false, /*is_xfb=*/false, /*explicit_nvn=*/explicit_sz != 0u);
        if (hva && ssbo_pool_reset_count_ == cs_ssbo_reset_start) {
            c.bound_ssbo_va[bi] = hva;
            c.bound_ssbo_sz[bi] = hsz;
        }
    };
    const uint32_t pre_serial_gw_add_epoch = ssbo_gw_add_epoch_;
    uint32_t first_serial_gw_add_ci = UINT32_MAX;
    const uint64_t pre_serial_img_rev = image_registry_revision_;
    uint32_t first_serial_img_alloc_ci = UINT32_MAX;
    bool frame_has_hmma = false;
    uint64_t last_ind_pg = UINT64_MAX;
    uint64_t last_ind_cpu = 0ull;
    uint64_t cb_tr_gva[8]{};
    uint64_t cb_tr_cpu[8]{};
    uint64_t cb_tr_contig[8]{};
    std::vector<std::pair<uint32_t, uint8_t>> bda_span_targets;
    ComputeBindingState bindings{
        {s_cs_tsc, s_cs_ssbo, s_cs_ssbo_rr, s_cs_tic, s_cs_epoch, s_cs_tic_epoch, s_cs_span_probe},
        {pc_ssbo_hit, pc_ssbo_probe, pc_ssbo_res, pc_tex_cache, pn_ssbo_hit,
         pn_ssbo_probe, pn_ssbo_res, pn_tex_cache, pn_tex_sparse},
        {cs_ephem_cpu, cs_ephem_gpu, cs_ephem_rem, last_ind_pg, last_ind_cpu,
         cb_tr_gva, cb_tr_cpu, cb_tr_contig, bda_span_targets},
        {translate_span, passes, cb_open, last_cs_tic_contig, last_cs_tsc_contig, cs_tlb_ep},
    };
    for (size_t ci_idx = 0; ci_idx < computes.size(); ++ci_idx) {
        auto& c = computes[ci_idx];
        const uint32_t ci = static_cast<uint32_t>(ci_idx);
        uint8_t par_mode = par_cs_run ? cs_par_slots_[ci].mode : 0u;
        if (par_cs_run && par_mode != 0u &&
            image_registry_revision_ != pre_serial_img_rev &&
            first_serial_img_alloc_ci != UINT32_MAX && ci > first_serial_img_alloc_ci &&
            cs_par_slots_[ci].has_par_img) {
            const auto* cpi = pipe_cache_.FindById(cs_par_slots_[ci].pipe_id);
            if (cpi != nullptr) {
                uint64_t rlo = cs_par_slots_[ci].resolved_lo;
                uint64_t rhi = cs_par_slots_[ci].resolved_hi;
                bool cleared_any = false;
                for (uint8_t bi_u8 : cpi->resolve_binding_indices) {
                    const auto& bi_b = cpi->bindings[bi_u8];
                    if (bi_b.type == 2u || bi_b.type == 3u) {
                        if (bi_u8 < 64u) rlo &= ~(1ull << bi_u8);
                        else if (bi_u8 < 128u) rhi &= ~(1ull << (bi_u8 - 64u));
                        c.bound_tex[bi_u8] = nullptr;
                        c.bound_rt_slot[bi_u8] = -1;
                        c.bound_vol_slot[bi_u8] = -1;
                        c.bound_sampler[bi_u8] = 0u;
                        cleared_any = true;
                    }
                }
                if (cleared_any) {
                    cs_par_slots_[ci].resolved_lo = rlo;
                    cs_par_slots_[ci].resolved_hi = rhi;
                    cs_par_slots_[ci].has_par_img = 0u;
                    if (par_mode == 2u) {
                        par_mode = 1u;
                        cs_par_slots_[ci].mode = 1u;
                    }
                }
            }
        }
        if (par_mode == 2u) continue;
        const uint64_t t_c0 = prof_comp ? TexProfNowNs() : 0ull;
        const shader::CompiledPipeline* cp = nullptr;
        uint64_t par_res_lo = 0ull, par_res_hi = 0ull;
        if (par_mode == 1u) {
            cp = pipe_cache_.FindById(cs_par_slots_[ci].pipe_id);
            if (cp == nullptr) continue;
            par_res_lo = cs_par_slots_[ci].resolved_lo;
            par_res_hi = cs_par_slots_[ci].resolved_hi;
            if (c.tic_pool_va != last_cs_tic_va) {
                last_cs_tic_va = c.tic_pool_va;
                last_cs_tic_contig = 0;
                last_cs_tic_cpu = (c.tic_pool_va != 0)
                                      ? (translate_span ? translate_span(c.tic_pool_va, &last_cs_tic_contig, user)
                                                        : translate_va(c.tic_pool_va, user))
                                      : 0ull;
            }
            if (c.tsc_pool_va != last_cs_tsc_va) {
                last_cs_tsc_va = c.tsc_pool_va;
                last_cs_tsc_contig = 0;
                last_cs_tsc_cpu = (c.tsc_pool_va != 0)
                                      ? (translate_span ? translate_span(c.tsc_pool_va, &last_cs_tsc_contig, user)
                                                        : translate_va(c.tsc_pool_va, user))
                                      : 0ull;
            }
        }
        bool has_tic = false;
        bool has_tsc = false;
        uint64_t tic_pool_cpu = 0ull;
        uint64_t tsc_pool_cpu = 0ull;
        const TicTscSnapView* const cs_snap_view = g_active_tic_tsc_snaps.load(std::memory_order_acquire);
        const uint16_t cs_tic_snap_id = cs_snap_view ? cs_snap_view->CompTicId(ci) : 0u;
        const uint16_t cs_tsc_snap_id = cs_snap_view ? cs_snap_view->CompTscId(ci) : 0u;
        const uint64_t cs_tic_pool_key = c.tic_pool_va | (static_cast<uint64_t>(cs_tic_snap_id) << 48);
        const uint64_t cs_tsc_pool_key = c.tsc_pool_va | (static_cast<uint64_t>(cs_tsc_snap_id) << 48);
        if (par_mode == 1u) {
            tic_pool_cpu = last_cs_tic_cpu;
            tsc_pool_cpu = last_cs_tsc_cpu;
            has_tic = (cs_tic_snap_id != 0u) || (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
            has_tsc = (cs_tsc_snap_id != 0u) || (tsc_pool_cpu >= 0x100000ull && tsc_pool_cpu < 0x4000000000ull);
        } else {
        c.hmma_blit_src_rt = -1;
        c.hmma_blit_dst_rt = -1;
        c.hmma_chain_skip = false;
        c.pipeline_id = 0;
        if (c.code_va < 0x100000ull || c.grid[0] == 0 || c.grid[1] == 0 || c.grid[2] == 0) continue;

        const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                (static_cast<uint64_t>(c.block[1]) << 16) |
                                (static_cast<uint64_t>(c.block[2]) << 32);
        auto read_cs_cbuf_u64 = [&](uint32_t cidx, uint32_t coff, uint64_t* out_v) -> bool {
            if (cidx >= 8u) return false;
            if (c.cbuf_gpu_va[cidx] >= ring_base && c.cbuf_gpu_va[cidx] < ring_end &&
                coff + 8u <= c.cbuf_size[cidx] &&
                (c.cbuf_gpu_va[cidx] - ring_base) + coff + 8u <= ubo_ring_.Capacity()) {
                std::memcpy(out_v, ring_cpu + (c.cbuf_gpu_va[cidx] - ring_base) + coff, 8);
                return true;
            }
            if (c.guest_cbuf_va[cidx] != 0 && (c.cbuf_size[cidx] == 0 || coff + 8u <= c.cbuf_size[cidx])) {
                return ReadGuestBytesVa(fastmem_base, c.guest_cbuf_va[cidx] + coff, out_v, 8u,
                                        [&](uint64_t g) { return translate_va(g, user); });
            }
            return false;
        };

        auto slot_is_mapped_ser = [&](const shader::UnboundSsboSlot& us) -> bool {
            uint64_t ptr = 0;
            if (!read_cs_cbuf_u64(us.cbuf_index, us.cbuf_offset, &ptr)) return false;
            if (ptr < 0x100000ull || (ptr >> 40) != 0ull) return false;
            if (us.indirect_offset == 0xFFFFFFFFu) {
                const uint64_t cpu = translate_va(ptr, user);
                return cpu >= 0x100000ull && cpu < 0x4000000000ull;
            }
            uint64_t addr = 0;
            if (ReadGuestBytesVa(fastmem_base, ptr + us.indirect_offset, &addr, 8u,
                                 [&](uint64_t g) { return translate_va(g, user); })) {
                if (addr >= 0x100000ull && (addr >> 40) == 0ull) {
                    const uint64_t a_cpu = translate_va(addr, user);
                    return a_cpu >= 0x100000ull && a_cpu < 0x4000000000ull;
                }
            }
            return false;
        };
        constexpr size_t kSw2ComputeUnionSsboCap = 52u;
        auto make_ssbo_probe_key = [](const shader::UnboundSsboSlot& s) -> uint64_t {
            if (s.indirect_offset != 0xFFFFFFFFu) {
                return (1ull << 63) | (static_cast<uint64_t>(s.indirect_offset & 0x3FFFFFu) << 40) |
                       (static_cast<uint64_t>(s.cbuf_index & 0xFFu) << 32) | s.cbuf_offset;
            }
            return (static_cast<uint64_t>(s.cbuf_index & 0xFFu) << 32) | s.cbuf_offset;
        };
        auto hash_active_slots_ser = [&](const std::vector<shader::UnboundSsboSlot>& slots,
                                         std::vector<uint64_t>* out_keys = nullptr) -> uint64_t {
            uint64_t sig = 0x9e3779b97f4a7c15ull;
            if (out_keys) out_keys->clear();
            for (const auto& ps : slots) {
                if (slot_is_mapped_ser(ps)) {
                    const uint64_t k = (static_cast<uint64_t>(ps.cbuf_index) << 48) ^
                                       (static_cast<uint64_t>(ps.cbuf_offset) << 16) ^
                                       ps.indirect_offset;
                    sig = (sig ^ k) * 0x100000001b3ull;
                    if (out_keys) out_keys->push_back(make_ssbo_probe_key(ps));
                }
            }
            return sig;
        };
        auto variant_covers_ser = [](const std::vector<uint64_t>& covered_sorted,
                                     const std::vector<uint64_t>& active) -> bool {
            if (active.size() > covered_sorted.size()) return false;
            for (uint64_t k : active) {
                if (!std::binary_search(covered_sorted.begin(), covered_sorted.end(), k)) return false;
            }
            return true;
        };
        auto merge_probe_slots = [](std::vector<shader::UnboundSsboSlot>& dst,
                                    const std::vector<shader::UnboundSsboSlot>& src) {
            for (const auto& s : src) {
                if (dst.size() >= 512u) break;
                bool exists = false;
                for (const auto& d : dst) {
                    if (d.cbuf_index == s.cbuf_index && d.cbuf_offset == s.cbuf_offset &&
                        d.indirect_offset == s.indirect_offset) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) dst.push_back(s);
            }
        };

        int32_t found_idx = -1;
        bool need_rebuild = false;
        uint64_t active_variant_sig = 0ull;
        if (sw2_compute_pipe_hash_.empty()) {
            sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        }
        uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
        ch ^= ch >> 33;
        ch *= 0xff51afd7ed558ccdull;
        ch ^= ch >> 33;
        const size_t cmask = sw2_compute_pipe_hash_.size() - 1u;
        size_t cslot = static_cast<size_t>(ch) & cmask;
        for (size_t pr = 0; pr < sw2_compute_pipe_hash_.size(); ++pr) {
            const int32_t ei = sw2_compute_pipe_hash_[cslot];
            if (ei < 0) break;
            const auto& e = sw2_compute_pipes_[static_cast<size_t>(ei)];
            if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) {
                found_idx = ei;
                if (e.per_dispatch_variants) {
                    std::vector<uint64_t> active_keys_ser;
                    active_variant_sig = hash_active_slots_ser(e.probe_slots, &active_keys_ser);
                    c.pipeline_id = 0u;
                    for (const auto& v : e.variants) {
                        if (v.active_sig == active_variant_sig) {
                            c.pipeline_id = v.pipe_id;
                            break;
                        }
                    }
                    if (c.pipeline_id == 0u) {
                        for (const auto& v : e.variants) {
                            if (variant_covers_ser(v.covered_keys, active_keys_ser)) {
                                c.pipeline_id = v.pipe_id;
                                break;
                            }
                        }
                    }
                    if (c.pipeline_id == 0u) {
                        need_rebuild = true;
                    }
                } else {
                    c.pipeline_id = e.pipe_id;
                    for (const auto& us : e.unbound_slots) {
                        if (slot_is_mapped_ser(us)) {
                            need_rebuild = true;
                            break;
                        }
                    }
                }
                break;
            }
            cslot = (cslot + 1u) & cmask;
        }
        if (c.tic_pool_va != last_cs_tic_va) {
            last_cs_tic_va = c.tic_pool_va;
            last_cs_tic_contig = 0;
            last_cs_tic_cpu = (c.tic_pool_va != 0)
                                  ? (translate_span ? translate_span(c.tic_pool_va, &last_cs_tic_contig, user)
                                                    : translate_va(c.tic_pool_va, user))
                                  : 0ull;
        }
        if (c.tsc_pool_va != last_cs_tsc_va) {
            last_cs_tsc_va = c.tsc_pool_va;
            last_cs_tsc_contig = 0;
            last_cs_tsc_cpu = (c.tsc_pool_va != 0)
                                  ? (translate_span ? translate_span(c.tsc_pool_va, &last_cs_tsc_contig, user)
                                                    : translate_va(c.tsc_pool_va, user))
                                  : 0ull;
        }
        tic_pool_cpu = last_cs_tic_cpu;
        tsc_pool_cpu = last_cs_tsc_cpu;
        has_tic = (cs_tic_snap_id != 0u) ||
                  (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
        has_tsc = (cs_tsc_snap_id != 0u) ||
                  (tsc_pool_cpu >= 0x100000ull && tsc_pool_cpu < 0x4000000000ull);

        if (found_idx < 0 || need_rebuild) {
            sched::ScopedBlockingCompile cs_compile_guard(&sched::g_deadline_budget);
            if (constant_snapshot_active_) FinishConstantSnapshot();
            shader::Switch2SpirvOutput cs_out{};
            bool used_precompiled = false;
            if (found_idx < 0 && !precompiled_cs.empty()) {
                for (auto& pc : precompiled_cs) {
                    if (!pc.consumed && pc.code_va == c.code_va && pc.wg_key == wg_key &&
                        pc.shared_mem == c.shared_mem) {
                        cs_out = std::move(pc.out);
                        pc.consumed = true;
                        used_precompiled = true;
                        RecordShaderCodeStamp(c.code_va, pc.cs_cpu, fastmem_base, translate_va, user, true, c.is_maxwell_sass);
                        break;
                    }
                }
            }
            if (!used_precompiled) {
                const uint64_t cs_cpu = translate_va(c.code_va, user);
                RecordShaderCodeStamp(c.code_va, cs_cpu, fastmem_base, translate_va, user, true, c.is_maxwell_sass);
                shader::ShaderEnvContext env_ctx{};
                env_ctx.fastmem_base = fastmem_base;
                env_ctx.translate_va = translate_va;
                env_ctx.translate_user = user;
                env_ctx.tic_pool_ptr = has_tic ? (fastmem_base + tic_pool_cpu) : nullptr;
                env_ctx.tic_pool_gpu_va = c.tic_pool_va;
                env_ctx.workgroup_size[0] = c.block[0];
                env_ctx.workgroup_size[1] = c.block[1];
                env_ctx.workgroup_size[2] = c.block[2];
                env_ctx.shared_mem_size = c.shared_mem;
                env_ctx.local_mem_size = c.local_mem;
                for (uint32_t cb = 0; cb < 8u; ++cb) {
                    if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0 &&
                        (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                        env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                        env_ctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                    } else if (c.guest_cbuf_va[cb] != 0) {
                        const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                        if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                            env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                            env_ctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0) ? c.cbuf_size[cb] : 0x10000u;
                        }
                    }
                }
                bool use_variant_compile = false;
                if (found_idx >= 0) {
                    auto& fe = sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                    if (!fe.per_dispatch_variants && fe.keep_ssbo_keys.size() >= kSw2ComputeUnionSsboCap) {
                        fe.per_dispatch_variants = true;
                        merge_probe_slots(fe.probe_slots, fe.unbound_slots);
                        merge_probe_slots(fe.probe_slots, fe.mapped_slots);
                        fe.unbound_slots.clear();
                        fe.mapped_slots.clear();
                        fe.keep_ssbo_keys.clear();
                        active_variant_sig = hash_active_slots_ser(fe.probe_slots);
                        platform::Log("pipe_cache: switching cs=0x%llx to per-dispatch SSBO variants (probes=%zu)",
                                      static_cast<unsigned long long>(c.code_va), fe.probe_slots.size());
                    }
                    use_variant_compile = fe.per_dispatch_variants;
                    if (!use_variant_compile && !fe.keep_ssbo_keys.empty()) {
                        env_ctx.keep_ssbo_keys = fe.keep_ssbo_keys.data();
                        env_ctx.keep_ssbo_count = static_cast<uint32_t>(fe.keep_ssbo_keys.size());
                    }
                }
                env_ctx.is_proprietary_driver = (c.qmd_major < 3u);
                env_ctx.is_maxwell_sass = c.is_maxwell_sass;
                if (c.is_maxwell_sass && c.tex_cb_slot < 18u) {
                    env_ctx.tex_cb_slot = c.tex_cb_slot;
                    env_ctx.has_tex_cb_slot = true;
                }
                cs_out = shader::CompileSwitch2ComputeToSpirv(fastmem_base, cs_cpu, c.code_va, &env_ctx);
                if (!cs_out.ok && found_idx >= 0 && !use_variant_compile && env_ctx.keep_ssbo_count > 0u) {
                    // Union rebuild hit the per-stage SSBO binding limit: fall back cleanly to
                    // per-dispatch active-subset specialization without accumulated keys.
                    auto& fe = sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                    fe.per_dispatch_variants = true;
                    merge_probe_slots(fe.probe_slots, fe.unbound_slots);
                    merge_probe_slots(fe.probe_slots, fe.mapped_slots);
                    fe.unbound_slots.clear();
                    fe.mapped_slots.clear();
                    fe.keep_ssbo_keys.clear();
                    active_variant_sig = hash_active_slots_ser(fe.probe_slots);
                    env_ctx.keep_ssbo_keys = nullptr;
                    env_ctx.keep_ssbo_count = 0u;
                    cs_out = shader::CompileSwitch2ComputeToSpirv(fastmem_base, cs_cpu, c.code_va, &env_ctx);
                }
            }
            // Same-frame compute SSBO union lookahead: if later dispatches of the same compute shader
            // in this frame activate additional SSBO slots that were unbound on this dispatch, union
            // them on CPU before enqueuing to RADV ACO so we never compile back-to-back multi-second
            // superseded pipelines (e.g. id=241 -> id=244) in the same frame.
            const bool is_variant_mode = (found_idx >= 0 && sw2_compute_pipes_[static_cast<size_t>(found_idx)].per_dispatch_variants);
            if (cs_out.ok && !cs_out.unbound_ssbo_slots.empty() && ci + 1u < computes.size() &&
                cs_out.mapped_ssbo_keys.size() < kSw2ComputeUnionSsboCap) {
                std::vector<uint64_t> union_keys = cs_out.mapped_ssbo_keys;
                bool added_future_slot = false;
                auto has_key = [&](uint64_t k) {
                    for (uint64_t ek : union_keys) {
                        if (ek == k) return true;
                    }
                    return false;
                };
                if (!is_variant_mode && found_idx >= 0) {
                    for (uint64_t ek : sw2_compute_pipes_[static_cast<size_t>(found_idx)].keep_ssbo_keys) {
                        if (union_keys.size() >= kSw2ComputeUnionSsboCap) break;
                        if (!has_key(ek)) union_keys.push_back(ek);
                    }
                }
                auto slot_mapped_in = [&](const ComputeDispatchPacket& dc, const shader::UnboundSsboSlot& us) -> bool {
                    if (us.cbuf_index >= 8u) return false;
                    uint64_t ptr = 0ull;
                    if (dc.cbuf_gpu_va[us.cbuf_index] >= ring_base && dc.cbuf_gpu_va[us.cbuf_index] < ring_end &&
                        us.cbuf_offset + 8u <= dc.cbuf_size[us.cbuf_index] &&
                        (dc.cbuf_gpu_va[us.cbuf_index] - ring_base) + us.cbuf_offset + 8u <= ubo_ring_.Capacity()) {
                        std::memcpy(&ptr, ring_cpu + (dc.cbuf_gpu_va[us.cbuf_index] - ring_base) + us.cbuf_offset, 8);
                    } else if (dc.guest_cbuf_va[us.cbuf_index] != 0ull &&
                               (dc.cbuf_size[us.cbuf_index] == 0u || us.cbuf_offset + 8u <= dc.cbuf_size[us.cbuf_index])) {
                        if (!ReadGuestBytesVa(fastmem_base, dc.guest_cbuf_va[us.cbuf_index] + us.cbuf_offset, &ptr, 8u,
                                              [&](uint64_t g) { return translate_va(g, user); })) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                    if (ptr < 0x100000ull || (ptr >> 40) != 0ull) return false;
                    if (us.indirect_offset == 0xFFFFFFFFu) {
                        const uint64_t cpu = translate_va(ptr, user);
                        return cpu >= 0x100000ull && cpu < 0x4000000000ull;
                    }
                    uint64_t addr = 0ull;
                    if (ReadGuestBytesVa(fastmem_base, ptr + us.indirect_offset, &addr, 8u,
                                         [&](uint64_t g) { return translate_va(g, user); })) {
                        if (addr >= 0x100000ull && (addr >> 40) == 0ull) {
                            const uint64_t a_cpu = translate_va(addr, user);
                            return a_cpu >= 0x100000ull && a_cpu < 0x4000000000ull;
                        }
                    }
                    return false;
                };
                for (size_t cj = ci + 1u; cj < computes.size() && union_keys.size() < kSw2ComputeUnionSsboCap; ++cj) {
                    const auto& dc = computes[cj];
                    if (dc.code_va != c.code_va || dc.shared_mem != c.shared_mem) continue;
                    const uint64_t dwg = static_cast<uint64_t>(dc.block[0]) |
                                         (static_cast<uint64_t>(dc.block[1]) << 16) |
                                         (static_cast<uint64_t>(dc.block[2]) << 32);
                    if (dwg != wg_key) continue;
                    for (const auto& us : cs_out.unbound_ssbo_slots) {
                        if (union_keys.size() >= kSw2ComputeUnionSsboCap) break;
                        const uint64_t k = make_ssbo_probe_key(us);
                        if (!has_key(k) && slot_mapped_in(dc, us)) {
                            union_keys.push_back(k);
                            added_future_slot = true;
                        }
                    }
                }
                if (added_future_slot && union_keys.size() <= kSw2ComputeUnionSsboCap) {
                    const uint64_t cs_cpu_u = translate_va(c.code_va, user);
                    shader::ShaderEnvContext uctx{};
                    uctx.fastmem_base = fastmem_base;
                    uctx.translate_va = translate_va;
                    uctx.translate_user = user;
                    uctx.tic_pool_ptr = has_tic ? (fastmem_base + tic_pool_cpu) : nullptr;
                    uctx.tic_pool_gpu_va = c.tic_pool_va;
                    uctx.workgroup_size[0] = c.block[0];
                    uctx.workgroup_size[1] = c.block[1];
                    uctx.workgroup_size[2] = c.block[2];
                    uctx.shared_mem_size = c.shared_mem;
                    uctx.local_mem_size = c.local_mem;
                    for (uint32_t cb = 0; cb < 8u; ++cb) {
                        if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0 &&
                            (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                            uctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                            uctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                        } else if (c.guest_cbuf_va[cb] != 0) {
                            const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                uctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                                uctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0) ? c.cbuf_size[cb] : 0x10000u;
                            }
                        }
                    }
                    uctx.keep_ssbo_keys = union_keys.data();
                    uctx.keep_ssbo_count = static_cast<uint32_t>(union_keys.size());
                    uctx.is_proprietary_driver = (c.qmd_major < 3u);
                    uctx.is_maxwell_sass = c.is_maxwell_sass;
                    if (c.is_maxwell_sass && c.tex_cb_slot < 18u) {
                        uctx.tex_cb_slot = c.tex_cb_slot;
                        uctx.has_tex_cb_slot = true;
                    }
                    auto u_out = shader::CompileSwitch2ComputeToSpirv(fastmem_base, cs_cpu_u, c.code_va, &uctx);
                    if (u_out.ok) {
                        cs_out = std::move(u_out);
                    }
                }
            }
            auto unbound_slots = cs_out.unbound_ssbo_slots;
            auto mapped_slots = cs_out.mapped_ssbo_slots;
            auto mapped_keys = cs_out.mapped_ssbo_keys;
            uint32_t pid = 0;
            if (cs_out.ok) {
                const auto* cp = pipe_cache_.ReflectAndEnqueueSwitch2Compute(c.code_va, std::move(cs_out), c.block);
                if (cp != nullptr) {
                    pid = cp->pipeline_id;
                } else if (dbg_state_ != nullptr) {
                    dbg_state_->RecordCompileFail(0u, c.code_va, 0ull, c.block, "compute_reflect_fail");
                }
                last_cs_pid = 0u;
                last_cs_cp = nullptr;
            } else {
                if (dbg_state_ != nullptr) {
                    dbg_state_->RecordCompileFail(0u, c.code_va, 0ull, c.block, cs_out.error);
                }
                static uint32_t s_cs_fail_logs = 0;
                if (s_cs_fail_logs < 16u) {
                    ++s_cs_fail_logs;
                    platform::Log("pipe_cache: Switch2 Compute SPIR-V fail cs=0x%llx | %s",
                                  static_cast<unsigned long long>(c.code_va), cs_out.error);
                }
            }
            if (found_idx >= 0) {
                auto& e = sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                if (e.per_dispatch_variants) {
                    const size_t prev_probes = e.probe_slots.size();
                    merge_probe_slots(e.probe_slots, unbound_slots);
                    merge_probe_slots(e.probe_slots, mapped_slots);
                    if (e.probe_slots.size() != prev_probes) {
                        active_variant_sig = hash_active_slots_ser(e.probe_slots);
                    }
                    if (pid != 0) {
                        std::vector<uint64_t> covered = mapped_keys;
                        std::sort(covered.begin(), covered.end());
                        covered.erase(std::unique(covered.begin(), covered.end()), covered.end());
                        bool updated = false;
                        for (auto& v : e.variants) {
                            if (v.active_sig == active_variant_sig) {
                                v.pipe_id = pid;
                                v.covered_keys = std::move(covered);
                                updated = true;
                                break;
                            }
                        }
                        if (!updated) {
                            if (e.variants.size() >= 64u) e.variants.erase(e.variants.begin());
                            e.variants.push_back({active_variant_sig, pid, std::move(covered)});
                        }
                        e.pipe_id = pid;
                        c.pipeline_id = pid;
                    } else {
                        c.pipeline_id = e.pipe_id;
                    }
                } else if (pid != 0) {
                    platform::Log("pipe_cache: rebuilt compute cs=0x%llx id=%u->%u (unbound=%zu mapped=%zu)",
                                  static_cast<unsigned long long>(c.code_va), e.pipe_id, pid,
                                  unbound_slots.size(), mapped_keys.size());
                    e.pipe_id = pid;
                    e.unbound_slots = std::move(unbound_slots);
                    e.mapped_slots = std::move(mapped_slots);
                    e.keep_ssbo_keys = std::move(mapped_keys);
                    c.pipeline_id = e.pipe_id;
                } else {
                    e.unbound_slots.clear();
                    c.pipeline_id = e.pipe_id;
                }
            } else {
                Sw2ComputePipeEntry ne{};
                ne.cs_va = c.code_va;
                ne.wg_key = wg_key;
                ne.shared_mem = c.shared_mem;
                ne.pipe_id = pid;
                if (pid != 0) {
                    ne.unbound_slots = std::move(unbound_slots);
                    ne.mapped_slots = std::move(mapped_slots);
                    ne.keep_ssbo_keys = std::move(mapped_keys);
                }
                const int32_t new_ei = static_cast<int32_t>(sw2_compute_pipes_.size());
                sw2_compute_pipes_.push_back(std::move(ne));
                if (sw2_compute_pipes_.size() * 2u >= sw2_compute_pipe_hash_.size()) {
                    size_t cap = sw2_compute_pipe_hash_.empty() ? kSw2ComputePipeHashBuckets
                                                                : (sw2_compute_pipe_hash_.size() * 2u);
                    while (sw2_compute_pipes_.size() * 2u >= cap) cap *= 2u;
                    sw2_compute_pipe_hash_.assign(cap, -1);
                    const size_t rmask = cap - 1u;
                    for (int32_t rei = 0; rei < static_cast<int32_t>(sw2_compute_pipes_.size()); ++rei) {
                        const auto& re = sw2_compute_pipes_[static_cast<size_t>(rei)];
                        uint64_t rch = (re.cs_va >> 4) ^ (re.wg_key * 0x9e3779b97f4a7c15ull) ^ re.shared_mem;
                        rch ^= rch >> 33; rch *= 0xff51afd7ed558ccdull; rch ^= rch >> 33;
                        size_t rs = static_cast<size_t>(rch) & rmask;
                        while (sw2_compute_pipe_hash_[rs] >= 0) rs = (rs + 1u) & rmask;
                        sw2_compute_pipe_hash_[rs] = rei;
                    }
                } else {
                    const size_t rmask = sw2_compute_pipe_hash_.size() - 1u;
                    size_t ins = static_cast<size_t>(ch) & rmask;
                    while (sw2_compute_pipe_hash_[ins] >= 0) {
                        ins = (ins + 1u) & rmask;
                    }
                    sw2_compute_pipe_hash_[ins] = new_ei;
                }
                c.pipeline_id = pid;
            }
        }
        if (c.pipeline_id == 0) continue;
        cp = (c.pipeline_id == last_cs_pid) ? last_cs_cp : pipe_cache_.FindById(c.pipeline_id);
        last_cs_pid = c.pipeline_id;
        last_cs_cp = cp;
        if (cp == nullptr) continue;
        if (cp->batch_transfer.valid) {
            has_any_batch_transfer_cs_ = true;
            if (found_idx >= 0) {
                auto& se = sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                se.unbound_slots.clear();
                se.keep_ssbo_keys.clear();
            }
            const auto& bt = cp->batch_transfer;
            auto read_cs_cbuf_bytes = [&](uint32_t cidx, uint32_t coff, void* dst, uint32_t nbytes) -> bool {
                if (cidx >= 8u || nbytes == 0u || static_cast<uint64_t>(coff) + nbytes > 65536ull) return false;
                if (c.cbuf_size[cidx] > 0u && static_cast<uint64_t>(coff) + nbytes > c.cbuf_size[cidx]) return false;
                if (c.cbuf_gpu_va[cidx] >= ring_base && c.cbuf_gpu_va[cidx] < ring_end &&
                    (c.cbuf_gpu_va[cidx] - ring_base) + coff + nbytes <= ubo_ring_.Capacity()) {
                    std::memcpy(dst, ring_cpu + (c.cbuf_gpu_va[cidx] - ring_base) + coff, nbytes);
                    return true;
                }
                if (c.guest_cbuf_va[cidx] != 0ull) {
                    auto* dst_b = static_cast<uint8_t*>(dst);
                    uint32_t done = 0u;
                    while (done < nbytes) {
                        const uint64_t gva = c.guest_cbuf_va[cidx] + coff + done;
                        uint64_t cg = 0ull;
                        const uint64_t cpu = translate_span ? translate_span(gva, &cg, user) : translate_va(gva, user);
                        if (!translate_span) cg = 0x1000ull - (gva & 0xFFFull);
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || cg == 0ull) return false;
                        const uint32_t take = (nbytes - done < cg) ? (nbytes - done) : static_cast<uint32_t>(cg);
                        std::memcpy(dst_b + done, fastmem_base + cpu, take);
                        done += take;
                    }
                    return true;
                }
                return false;
            };
            auto read_guest_span = [&](uint64_t gva, uint8_t* dst_b, uint64_t total) {
                uint64_t done = 0ull;
                while (done < total) {
                    uint64_t cg = 0ull;
                    const uint64_t cur = gva + done;
                    const uint64_t cpu = translate_span ? translate_span(cur, &cg, user) : translate_va(cur, user);
                    if (!translate_span) cg = 0x1000ull - (cur & 0xFFFull);
                    const uint64_t rem = total - done;
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || cg == 0ull) {
                        const uint64_t pg_rem = 0x1000ull - (cur & 0xFFFull);
                        const uint64_t step = (rem < pg_rem) ? rem : pg_rem;
                        std::memset(dst_b + done, 0, static_cast<size_t>(step));
                        done += step;
                        continue;
                    }
                    const uint64_t take = (rem < cg) ? rem : cg;
                    std::memcpy(dst_b + done, fastmem_base + cpu, static_cast<size_t>(take));
                    if (capture_reads_) capture_reads_->Observe(cpu, static_cast<size_t>(take));
                    done += take;
                }
            };
            static uint32_t s_bt_warn_logs = 0u;
            static uint32_t s_bt_exec_logs = 0u;
            bool bt_valid = (c.grid[1] == 1u && c.grid[2] == 1u && c.grid[0] >= 1u && c.grid[0] <= 4096u &&
                             bt.base_cbuf < 8u && (bt.overflow_cbuf == 0xFFu || bt.overflow_cbuf < 8u) &&
                             bt.stride_bytes >= 24u && bt.stride_bytes <= 64u &&
                             bt.vec_bit < 32u && bt.fill_bit < 32u && bt.tail_shift < 32u &&
                             bt.dst_offset + 8u <= bt.stride_bytes && bt.src_offset + 8u <= bt.stride_bytes &&
                             bt.count_offset + 4u <= bt.stride_bytes && bt.op_offset + 4u <= bt.stride_bytes);
            struct BtOp {
                bool is_fill = false;
                uint64_t dst_va = 0;
                uint64_t src_va = 0;
                uint32_t fill_u32 = 0;
                uint64_t bytes = 0;
            };
            std::vector<BtOp> ops;
            ops.reserve(c.grid[0] < 64u ? c.grid[0] : 64u);
            const uint32_t known_op_bits = (1u << bt.vec_bit) | (1u << bt.fill_bit) | bt.tail_mask;
            uint64_t total_bt_bytes = 0ull;
            if (bt_valid) {
                uint8_t desc[64]{};
                for (uint32_t wg = 0u; wg < c.grid[0]; ++wg) {
                    const bool use_ovf = (bt.overflow_cbuf != 0xFFu && wg >= bt.overflow_wg);
                    const uint32_t cb = use_ovf ? bt.overflow_cbuf : bt.base_cbuf;
                    const uint32_t off = (use_ovf ? (wg - bt.overflow_wg) : wg) * bt.stride_bytes;
                    if (!read_cs_cbuf_bytes(cb, off, desc, bt.stride_bytes)) {
                        bt_valid = false;
                        break;
                    }
                    uint64_t dst_va = 0, src_or_val = 0;
                    uint32_t count = 0, op_bits = 0;
                    std::memcpy(&dst_va, desc + bt.dst_offset, 8);
                    std::memcpy(&src_or_val, desc + bt.src_offset, 8);
                    std::memcpy(&count, desc + bt.count_offset, 4);
                    std::memcpy(&op_bits, desc + bt.op_offset, 4);
                    if ((op_bits & ~known_op_bits) != 0u) {
                        bt_valid = false;
                        if (s_bt_warn_logs < 8u) {
                            ++s_bt_warn_logs;
                            platform::Log("batch_transfer: reject cs=0x%llx wg=%u unknown op=0x%x (known=0x%x)",
                                          static_cast<unsigned long long>(c.code_va), wg, op_bits, known_op_bits);
                        }
                        break;
                    }
                    const bool is_vec = ((op_bits >> bt.vec_bit) & 1u) != 0u;
                    const bool is_fill = ((op_bits >> bt.fill_bit) & 1u) != 0u;
                    const uint32_t tail_bytes = (is_vec && bt.tail_mask != 0u)
                                                    ? (((op_bits & bt.tail_mask) >> bt.tail_shift) * 4u)
                                                    : 0u;
                    const uint64_t bytes = static_cast<uint64_t>(count) * (is_vec ? 16ull : 4ull) + tail_bytes;
                    dst_va &= 0xFFFFFFFFFFull;
                    if (bytes == 0ull || dst_va < 0x100000ull) continue;
                    if (bytes > (64ull << 20) || (bytes & 3ull) != 0ull) {
                        bt_valid = false;
                        break;
                    }
                    uint64_t src_va = 0ull;
                    uint32_t fill_u32 = 0u;
                    if (is_fill) {
                        fill_u32 = static_cast<uint32_t>(src_or_val & 0xFFFFFFFFull);
                    } else {
                        src_va = src_or_val & 0xFFFFFFFFFFull;
                        if (src_va < 0x100000ull) continue;
                    }
                    total_bt_bytes += bytes;
                    if (!ops.empty()) {
                        auto& prev = ops.back();
                        if (prev.is_fill == is_fill && prev.dst_va + prev.bytes == dst_va &&
                            prev.bytes + bytes <= (64ull << 20) &&
                            (is_fill ? (prev.fill_u32 == fill_u32) : (prev.src_va + prev.bytes == src_va))) {
                            prev.bytes += bytes;
                            continue;
                        }
                    }
                    ops.push_back({is_fill, dst_va, src_va, fill_u32, bytes});
                }
            }
            if (!bt_valid) {
                if (s_bt_warn_logs < 8u) {
                    ++s_bt_warn_logs;
                    platform::Log("batch_transfer: skipped invalid cs=0x%llx bp=%u grid=(%u,%u,%u) cb%u_sz=%u",
                                  static_cast<unsigned long long>(c.code_va), c.before_pass_index,
                                  c.grid[0], c.grid[1], c.grid[2], bt.base_cbuf,
                                  bt.base_cbuf < 8u ? c.cbuf_size[bt.base_cbuf] : 0u);
                }
                c.pipeline_id = 0u;
                continue;
            }
            if (ops.empty()) {
                c.pipeline_id = 0u;
                continue;
            }
            RefreshAllGwRanges();
            RefreshGpuWrittenRanges();
            auto is_in_upload_srcs = [&](uint64_t gva, uint64_t bytes) -> uint64_t {
                for (auto it = g_bt_scratch.upload_srcs.rbegin(); it != g_bt_scratch.upload_srcs.rend(); ++it) {
                    if (gva >= it->dst_gva && gva + bytes <= it->dst_gva + it->bytes) {
                        return it->dst_hva + (gva - it->dst_gva);
                    }
                }
                return 0ull;
            };
            auto is_upload_dst_covered = [&](uint64_t lo, uint64_t hi) -> bool {
                for (const auto& r : g_bt_scratch.upload_dsts) {
                    if (lo >= r.lo && hi <= r.hi) return true;
                }
                return false;
            };
            auto is_batch_cs_idx = [&](uint32_t lw) -> bool {
                for (const uint32_t bci : g_bt_scratch.batch_cs_indices) {
                    if (bci == lw) return true;
                }
                return false;
            };
            auto src_overlaps_prior_cs_wr = [&](uint64_t lo, uint64_t hi) -> bool {
                for (const auto& r : all_gw_ranges_) {
                    if (r.gva >= hi) break;
                    if (lo >= r.end) continue;
                    if (r.entry_idx < ssbo_entries_.size()) {
                        const uint32_t lw = ssbo_entries_[r.entry_idx].last_gpu_write_cs_idx;
                        if (lw != UINT32_MAX && lw < ci && !is_batch_cs_idx(lw)) return true;
                    }
                }
                return false;
            };
            auto find_upload_src = [&](uint64_t gva, uint64_t bytes) -> uint64_t {
                if (const uint64_t uhva = is_in_upload_srcs(gva, bytes); uhva != 0ull) return uhva;
                if (const auto* r = FindCoveringGpuWrittenRange(gva, static_cast<uint32_t>(bytes))) {
                    if (!r->xfb_only && r->hva >= ssbo_pool_.GpuBase() && gva + bytes <= r->end) {
                        return r->hva + (gva - r->gva);
                    }
                }
                return 0ull;
            };
            bool any_gpu_src = false;
            bool any_prior_cs_hazard = false;
            for (const auto& op : ops) {
                if (!op.is_fill) {
                    const bool from_upload = (is_in_upload_srcs(op.src_va, op.bytes) != 0ull);
                    if (!from_upload && src_overlaps_prior_cs_wr(op.src_va, op.src_va + op.bytes)) {
                        any_prior_cs_hazard = true;
                    }
                    if (from_upload || find_upload_src(op.src_va, op.bytes) != 0ull) any_gpu_src = true;
                }
                if (!is_upload_dst_covered(op.dst_va, op.dst_va + op.bytes) &&
                    src_overlaps_prior_cs_wr(op.dst_va, op.dst_va + op.bytes)) {
                    any_prior_cs_hazard = true;
                }
            }
            if (any_prior_cs_hazard && s_bt_warn_logs < 8u) {
                ++s_bt_warn_logs;
                platform::Log("batch_transfer: prior compute write overlap on cs=0x%llx bp=%u ops=%zu",
                              static_cast<unsigned long long>(c.code_va), c.before_pass_index, ops.size());
            }
            const bool use_upload_cb = (c.before_pass_index == 0u || any_gpu_src) && !any_prior_cs_hazard;
            const uint64_t ssbo_base = ssbo_pool_.GpuBase();
            const uint64_t ssbo_cap = ssbo_pool_.Capacity();
            bool staged_any_cpu = false;
            if (use_upload_cb && ctx_->CmdCopyBuffer != nullptr && ctx_->CmdFillBuffer != nullptr) {
                struct PendingUploadOp {
                    bool is_fill;
                    uint64_t dst_off;
                    uint64_t src_off;
                    bool src_in_ssbo;
                    uint32_t fill_u32;
                    uint64_t bytes;
                    uint64_t dst_va;
                    uint64_t dst_hva;
                };
                std::vector<PendingUploadOp> uops;
                uops.reserve(ops.size());
                for (const auto& op : ops) {
                    uint32_t dst_hsz = 0u;
                    const uint64_t dst_hva = ResolvePersistentSsbo(
                        fastmem_base, op.dst_va, static_cast<uint32_t>(op.bytes), /*is_written=*/true,
                        translate_va, user, &dst_hsz, translate_span, /*defer_gw_sync=*/defer_gw_sync,
                        /*exact_size=*/true, false, false, false, c.before_pass_index);
                    if (dst_hva < ssbo_base || dst_hva - ssbo_base + op.bytes > ssbo_cap ||
                        ((dst_hva - ssbo_base) & 3ull) != 0ull) {
                        continue;
                    }
                    const uint64_t dst_off = dst_hva - ssbo_base;
                    if (op.is_fill) {
                        uops.push_back({true, dst_off, 0ull, false, op.fill_u32, op.bytes, op.dst_va, dst_hva});
                    } else {
                        const uint64_t gpu_src = find_upload_src(op.src_va, op.bytes);
                        if (gpu_src >= ssbo_base && gpu_src - ssbo_base + op.bytes <= ssbo_cap) {
                            uops.push_back({false, dst_off, gpu_src - ssbo_base, true, 0u, op.bytes, op.dst_va, dst_hva});
                        } else {
                            void* scpu = nullptr;
                            uint64_t sgpu = 0ull;
                            if (!vtx_ring_.Allocate(static_cast<size_t>(op.bytes), 16u, &scpu, &sgpu) || !scpu) {
                                continue;
                            }
                            read_guest_span(op.src_va, static_cast<uint8_t*>(scpu), op.bytes);
                            const uint64_t src_vtx_off = sgpu - vtx_ring_.GpuBase();
                            vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(src_vtx_off), static_cast<size_t>(op.bytes));
                            staged_any_cpu = true;
                            uops.push_back({false, dst_off, src_vtx_off, false, 0u, op.bytes, op.dst_va, dst_hva});
                        }
                    }
                    (void)MarkComputeWrite(frame, op.dst_va, ci, -1);
                }
                if (!uops.empty()) {
                    if (staged_any_cpu) {
                        vtx_ring_.FlushCpuFence();
                        vtx_ring_.FlushWritten();
                    }
                    EnsureTextureUpload(cb_open);
                    const VkMemoryBarrier pre_mb{
                        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                             1, &pre_mb, 0, nullptr, 0, nullptr);
                    for (const auto& uo : uops) {
                        if (uo.is_fill) {
                            ctx_->CmdFillBuffer(upload_cb_, ssbo_pool_.Handle(), uo.dst_off, uo.bytes, uo.fill_u32);
                        } else {
                            const VkBufferCopy reg{uo.src_off, uo.dst_off, uo.bytes};
                            ctx_->CmdCopyBuffer(upload_cb_,
                                                uo.src_in_ssbo ? ssbo_pool_.Handle() : vtx_ring_.Handle(),
                                                ssbo_pool_.Handle(), 1, &reg);
                        }
                        g_bt_scratch.upload_dsts.push_back({uo.dst_va, uo.dst_va + uo.bytes});
                        g_bt_scratch.upload_srcs.push_back({uo.dst_va, uo.dst_hva, uo.bytes});
                    }
                    const VkMemoryBarrier post_mb{
                        VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                             1, &post_mb, 0, nullptr, 0, nullptr);
                    g_bt_scratch.batch_cs_indices.push_back(ci);
                    RefreshGpuWrittenRanges();
                }
            } else if (ctx_->CmdCopyBuffer != nullptr) {
                uint32_t cur_first_reg = static_cast<uint32_t>(g_bt_scratch.deferred_regions.size());
                bool cur_src_in_ssbo = false;
                bool any_deferred_reg = false;
                auto flush_deferred_run = [&]() {
                    const uint32_t cur_end = static_cast<uint32_t>(g_bt_scratch.deferred_regions.size());
                    if (cur_end > cur_first_reg) {
                        g_bt_scratch.deferred_fills.push_back(
                            BatchTransferDeferredFill{c.before_pass_index, ci, cur_first_reg,
                                                      cur_end - cur_first_reg, cur_src_in_ssbo});
                        cur_first_reg = cur_end;
                        any_deferred_reg = true;
                    }
                };
                auto push_deferred_copy = [&](bool src_is_ssbo, const VkBufferCopy& reg) {
                    const uint32_t cur_end = static_cast<uint32_t>(g_bt_scratch.deferred_regions.size());
                    if (cur_end > cur_first_reg && cur_src_in_ssbo != src_is_ssbo) {
                        flush_deferred_run();
                    }
                    if (static_cast<uint32_t>(g_bt_scratch.deferred_regions.size()) == cur_first_reg) {
                        cur_src_in_ssbo = src_is_ssbo;
                    }
                    g_bt_scratch.deferred_regions.push_back(reg);
                };
                uint32_t last_fill_val = 0u;
                uint64_t last_fill_off = 0ull;
                uint32_t last_fill_bytes = 0u;
                for (const auto& op : ops) {
                    uint32_t dst_hsz = 0u;
                    const uint64_t dst_hva = ResolvePersistentSsbo(
                        fastmem_base, op.dst_va, static_cast<uint32_t>(op.bytes), /*is_written=*/true,
                        translate_va, user, &dst_hsz, translate_span, /*defer_gw_sync=*/defer_gw_sync,
                        /*exact_size=*/true, false, false, false, c.before_pass_index);
                    if (dst_hva < ssbo_base || dst_hva - ssbo_base + op.bytes > ssbo_cap) continue;
                    const uint64_t dst_off = dst_hva - ssbo_base;
                    if (op.is_fill) {
                        const uint32_t tmpl_sz = static_cast<uint32_t>(op.bytes < 65536ull ? op.bytes : 65536ull);
                        if (last_fill_bytes < tmpl_sz || last_fill_val != op.fill_u32) {
                            void* fcpu = nullptr;
                            uint64_t fgpu = 0ull;
                            if (!vtx_ring_.Allocate(tmpl_sz, 16u, &fcpu, &fgpu) || !fcpu) continue;
                            auto* fw = static_cast<uint32_t*>(fcpu);
                            for (uint32_t k = 0u; k < tmpl_sz / 4u; ++k) fw[k] = op.fill_u32;
                            last_fill_val = op.fill_u32;
                            last_fill_off = fgpu - vtx_ring_.GpuBase();
                            last_fill_bytes = tmpl_sz;
                            vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(last_fill_off), tmpl_sz);
                            staged_any_cpu = true;
                        }
                        uint64_t rem = op.bytes;
                        uint64_t dpos = dst_off;
                        while (rem > 0ull) {
                            const uint64_t take = (rem < last_fill_bytes) ? rem : last_fill_bytes;
                            push_deferred_copy(false, VkBufferCopy{last_fill_off, dpos, take});
                            dpos += take;
                            rem -= take;
                        }
                    } else {
                        const uint64_t gpu_src = find_upload_src(op.src_va, op.bytes);
                        if (gpu_src >= ssbo_base && gpu_src - ssbo_base + op.bytes <= ssbo_cap) {
                            push_deferred_copy(true, VkBufferCopy{gpu_src - ssbo_base, dst_off, op.bytes});
                        } else {
                            void* scpu = nullptr;
                            uint64_t sgpu = 0ull;
                            if (!vtx_ring_.Allocate(static_cast<size_t>(op.bytes), 16u, &scpu, &sgpu) || !scpu) {
                                continue;
                            }
                            read_guest_span(op.src_va, static_cast<uint8_t*>(scpu), op.bytes);
                            const uint64_t src_vtx_off = sgpu - vtx_ring_.GpuBase();
                            vtx_ring_.FlushCpuRangeNoFence(static_cast<size_t>(src_vtx_off), static_cast<size_t>(op.bytes));
                            staged_any_cpu = true;
                            push_deferred_copy(false, VkBufferCopy{src_vtx_off, dst_off, op.bytes});
                        }
                    }
                    (void)MarkComputeWrite(frame, op.dst_va, ci, -1);
                }
                flush_deferred_run();
                if (any_deferred_reg) {
                    if (staged_any_cpu) {
                        vtx_ring_.FlushCpuFence();
                        vtx_ring_.FlushWritten();
                    }
                    RefreshGpuWrittenRanges();
                }
            }
            if (s_bt_exec_logs < 16u) {
                ++s_bt_exec_logs;
                platform::Log("batch_transfer: exec cs=0x%llx ci=%u bp=%u grid=%u -> %zu coalesced ops (%llu B) via %s",
                              static_cast<unsigned long long>(c.code_va), ci, c.before_pass_index,
                              c.grid[0], ops.size(), static_cast<unsigned long long>(total_bt_bytes),
                              use_upload_cb ? "upload_cb" : "pass_fill");
            }
            c.pipeline_id = 0u;
            continue;
        }
        if (cp->uses_hmma || cp->aco_deferred_hmma) frame_has_hmma = true;
        const size_t nb_init = cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings;
        for (size_t i = 0; i < nb_init; ++i) {
            c.bound_tex[i] = nullptr;
            c.bound_rt_slot[i] = -1;
            c.bound_vol_slot[i] = -1;
            c.bound_sampler[i] = 0;
            c.bound_ssbo_va[i] = 0ull;
            c.bound_ssbo_sz[i] = 0u;
        }
        } // end else (par_mode == 0u)

        if (prof_comp) pc_pipe += TexProfNowNs() - t_c0;
        // Serial bindings see all preceding dispatches. Only readers in this
        // dispatch (including cache hits) can still be invalidated by its writers.
        using SerialRead = ComputeBindingPacket::SerialRead;
        SerialRead serial_reads[kMaxShaderBindings];
        uint32_t serial_read_count = 0;
        const uint32_t ci_gw_ep_before = ssbo_gw_add_epoch_;
        const uint64_t ci_img_rev_before = image_registry_revision_;
        ResolveComputeBindings(frame, bindings, {
            c, ci, par_mode, cp, par_res_lo, par_res_hi, has_tic, has_tsc, tic_pool_cpu, tsc_pool_cpu,
            cs_snap_view, cs_tic_snap_id, cs_tsc_snap_id, cs_tic_pool_key, cs_tsc_pool_key,
            serial_reads, serial_read_count,
        });
        if (ssbo_gw_add_epoch_ != ci_gw_ep_before) {
            if (first_serial_gw_add_ci == UINT32_MAX) first_serial_gw_add_ci = ci;
            for (uint32_t i = 0; i < serial_read_count && ssbo_pool_reset_count_ == cs_ssbo_reset_start; ++i) {
                const auto& read = serial_reads[i];
                rebind_cs_read(ci_gw_ep_before, c, read.bi, read.gva, read.size);
            }
        }
        if (par_cs_run && image_registry_revision_ != ci_img_rev_before && first_serial_img_alloc_ci == UINT32_MAX) {
            first_serial_img_alloc_ci = ci;
        }
    }
    if (par_cs_run && ssbo_pool_reset_count_ == cs_ssbo_reset_start &&
        ssbo_gw_add_epoch_ != pre_serial_gw_add_epoch && first_serial_gw_add_ci != UINT32_MAX) {
        RefreshAllGwRanges();
        for (uint32_t w = 0u; w < kMaxWorkers && ssbo_pool_reset_count_ == cs_ssbo_reset_start; ++w) {
            for (const auto& ec : cs_par_ephem_[w]) {
                if (ec.ci < first_serial_gw_add_ci) continue;
                rebind_cs_read(pre_serial_gw_add_epoch, computes[ec.ci], ec.bi, ec.gva, ec.explicit_sz);
                if (ssbo_pool_reset_count_ != cs_ssbo_reset_start) break;
            }
        }
    }
    if (ssbo_pool_reset_count_ != cs_ssbo_reset_start && !ssbo_reset_retry_active_) {
        platform::Log("ssbo_pool: mid-frame reset detected during ResolveComputeDispatches — re-resolving %zu dispatches cleanly",
                      computes.size());
        ssbo_relocs_.clear();
        g_bt_scratch.Clear();
        for (auto& cc : computes) {
            std::memset(cc.bound_ssbo_va, 0, sizeof(cc.bound_ssbo_va));
            std::memset(cc.bound_ssbo_sz, 0, sizeof(cc.bound_ssbo_sz));
        }
        ssbo_reset_retry_active_ = true;
        ResolveComputeDispatches(fastmem_base, computes, translate_va, user, io_cb_open,
                                 translate_span, defer_gw_sync, translate_span_ts, gpu_copies, passes);
        ssbo_reset_retry_active_ = false;
        return;
    }
    const uint64_t t_post0 = prof_comp ? TexProfNowNs() : 0ull;
    // Truly shrink GW entry sizes when a heap sub-allocator frees the tail of a persistent GW
    // SSBO and exclusively binds a smaller explicit descriptor size for >= 2 consecutive frames.
    // Shrinking ge.size (while keeping pool_sz in place) ensures any later re-growth goes through
    // GrowGpuWrittenSsbo (absorbing tail entries cleanly) instead of silently re-expanding over them.
    if (!gpu_written_ssbo_indices_.empty()) {
        auto is_entry_pending_rb = [&](uint32_t target_idx) -> bool {
            for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
                for (uint32_t rb_idx : pending_ssbo_readback_[s]) {
                    if (rb_idx == target_idx) return true;
                }
            }
            for (const auto& dg : deferred_gw_growths_) {
                if (dg.entry_idx == target_idx) return true;
            }
            return false;
        };
        bool any_gw_shrunk = false;
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx >= ssbo_entries_.size()) continue;
            auto& ge = ssbo_entries_[gidx];
            if (!ge.gpu_written || ge.frame_explicit_frame != cur_cs_frame32) continue;
            if (ge.frame_had_unbounded == 0u && ge.frame_max_explicit_sz > 0u) {
                const uint32_t aligned = (ge.frame_max_explicit_sz + 15u) & ~15u;
                const bool same_shadow_class = ((aligned <= 524288u) == (ge.size <= 524288u));
                if (aligned > 0u && aligned + 256u <= ge.size && same_shadow_class) {
                    if (ge.shrink_streak < 16u) ++ge.shrink_streak;
                    if (ge.shrink_streak >= 2u && !is_entry_pending_rb(gidx)) {
                        ge.size = aligned;
                        ge.gw_active_size = 0u;
                        ge.shrink_streak = 0u;
                        const size_t new_words = aligned / 4u;
                        if (ge.shadow_words.size() > new_words) ge.shadow_words.resize(new_words);
                        if (ge.gpu_words.size() > new_words) ge.gpu_words.resize(new_words);
                        if (ge.shadow_flags.size() > new_words) ge.shadow_flags.resize(new_words);
                        ge.block_hashes.clear();
                        if (ge.large_shadow) {
                            const uint32_t keep_pages =
                                (aligned + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                            auto& pages = ge.large_shadow->pages;
                            pages.erase(std::remove_if(pages.begin(), pages.end(),
                                [keep_pages](const std::unique_ptr<LargeSsboPageShadow>& pg) {
                                    return !pg || pg->page_idx >= keep_pages;
                                }), pages.end());
                            if (ge.large_shadow->page_gpu_hashes.size() > keep_pages) {
                                ge.large_shadow->page_gpu_hashes.resize(keep_pages);
                            }
                            if (ge.large_shadow->init_page_hashes.size() > keep_pages) {
                                ge.large_shadow->init_page_hashes.resize(keep_pages);
                            }
                        }
                        if (++ge.entry_gen == 0u) ge.entry_gen = 1u;
                        RetireSsboVersion(ge);
                        MarkGpuWrittenDirty();
                        any_gw_shrunk = true;
                    }
                } else {
                    ge.shrink_streak = 0u;
                }
            } else {
                ge.shrink_streak = 0u;
            }
        }
        if (any_gw_shrunk) {
            BumpSsboGwAddEpoch(0ull, 0ull);
            RefreshAllGwRanges();
        }
    }
    // Patch earlier compute dispatches if a later compute binding grew or absorbed a GPU-written SSBO.
    if (!ssbo_relocs_.empty()) {
        const StorageRelocations cs_remap(ssbo_relocs_);
        RelocateComputeBindings(computes, pipe_cache_, cs_remap);
        RelocateBdaShadowTables(this, static_cast<uint32_t>(gpu_submit_seq_ + 1u),
                                ubo_ring_, nullptr, pipe_cache_, cs_remap);
        ssbo_relocs_.clear();
    }
    if (!bda_span_targets.empty()) {
        struct RawBdaSpan {
            uint64_t gva = 0ull;
            uint64_t gend = 0ull;
            uint64_t bda = 0ull;
            uint8_t prio = 0u;
        };
        std::vector<RawBdaSpan> raw_spans;
        raw_spans.reserve(gpu_written_ssbo_indices_.size() + ro_ssbo_indices_.size() +
                          large_ro_ssbo_indices_.size() + computes.size() * 4u);
        auto push_span = [&](uint64_t gva, uint32_t sz, uint64_t bda, uint8_t prio) {
            gva &= 0xFFFFFFFFFFull;
            if (gva < 0x100000ull || sz == 0u || bda == 0ull) return;
            const uint64_t gend = gva + static_cast<uint64_t>(sz);
            if (gend <= gva) return;
            raw_spans.push_back({gva, gend, bda, prio});
        };
        for (uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (!e.gpu_written || e.xfb_only || e.host_va[0] == 0ull || e.size == 0u) continue;
            push_span(e.guest_va, e.size, e.host_va[0], 2u);
        }
        auto push_ro_idx = [&](uint32_t idx) {
            if (idx >= ssbo_entries_.size()) return;
            const auto& e = ssbo_entries_[idx];
            const uint8_t slot = (e.active_slot < kFramesInFlight && e.host_va[e.active_slot] != 0ull)
                                     ? e.active_slot
                                     : 0u;
            if (e.host_va[slot] == 0ull || e.size == 0u) return;
            push_span(e.guest_va, e.size, e.host_va[slot], 1u);
        };
        for (uint32_t idx : ro_ssbo_indices_) push_ro_idx(idx);
        for (uint32_t idx : large_ro_ssbo_indices_) push_ro_idx(idx);
        for (const auto& cc : computes) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (cc.guest_cbuf_va[k] == 0ull || cc.cbuf_gpu_va[k] == 0ull || cc.cbuf_size[k] == 0u) continue;
                push_span(cc.guest_cbuf_va[k], cc.cbuf_size[k], cc.cbuf_gpu_va[k], 0u);
            }
        }
        std::sort(raw_spans.begin(), raw_spans.end(), [](const RawBdaSpan& a, const RawBdaSpan& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            if (a.gva != b.gva) return a.gva < b.gva;
            return (a.gend - a.gva) > (b.gend - b.gva);
        });
        constexpr size_t kMaxBdaSpans = 4096u;
        std::vector<RawBdaSpan> merged;
        merged.reserve(std::min(raw_spans.size(), kMaxBdaSpans));
        std::vector<RawBdaSpan> pending;
        for (const auto& sp : raw_spans) {
            if (merged.size() >= kMaxBdaSpans) break;
            pending.clear();
            pending.push_back(sp);
            size_t pi = 0u;
            while (pi < pending.size() && merged.size() < kMaxBdaSpans) {
                RawBdaSpan cur = pending[pi++];
                auto it = std::lower_bound(merged.begin(), merged.end(), cur.gva,
                                           [](const RawBdaSpan& e, uint64_t val) { return e.gend <= val; });
                bool split = false;
                for (; it != merged.end() && it->gva < cur.gend; ++it) {
                    if (it->gva <= cur.gva && it->gend >= cur.gend) {
                        cur.gva = cur.gend;
                        break;
                    }
                    if (cur.gva < it->gva) {
                        const uint64_t right_s = it->gend;
                        if (right_s < cur.gend) {
                            pending.push_back({right_s, cur.gend, cur.bda + (right_s - cur.gva), cur.prio});
                        }
                        cur.gend = it->gva;
                        split = true;
                        break;
                    }
                    cur.bda += (it->gend - cur.gva);
                    cur.gva = it->gend;
                }
                if (cur.gva < cur.gend) {
                    auto pos = std::lower_bound(merged.begin(), merged.end(), cur.gva,
                                                [](const RawBdaSpan& e, uint64_t val) { return e.gva < val; });
                    merged.insert(pos, cur);
                }
                (void)split;
            }
        }
        const uint32_t span_cnt = static_cast<uint32_t>(merged.size());
        const uint32_t total_bytes = 16u + span_cnt * 32u;
        void* dst_ptr = nullptr;
        uint64_t thva = 0ull;
        uint32_t doff = 0u;
        if (ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, total_bytes, 16u, &dst_ptr, &thva, &doff) &&
            dst_ptr != nullptr && thva != 0ull) {
            auto* dst = static_cast<uint8_t*>(dst_ptr);
            const uint64_t hdr0 = static_cast<uint64_t>(span_cnt);
            const uint64_t hdr1 = 0ull;
            std::memcpy(dst + 0u, &hdr0, 8u);
            std::memcpy(dst + 8u, &hdr1, 8u);
            for (uint32_t i = 0u; i < span_cnt; ++i) {
                const auto& e = merged[i];
                const uint64_t flags = (e.prio == 2u) ? 1ull : 0ull;
                uint8_t* rec = dst + 16u + static_cast<size_t>(i) * 32u;
                std::memcpy(rec + 0u, &e.gva, 8u);
                std::memcpy(rec + 8u, &e.gend, 8u);
                std::memcpy(rec + 16u, &e.bda, 8u);
                std::memcpy(rec + 24u, &flags, 8u);
            }
            ubo_ring_.FlushCpuRange(doff, total_bytes);
            for (const auto& [tci, tbi] : bda_span_targets) {
                if (tci < computes.size() && tbi < kMaxShaderBindings) {
                    computes[tci].bound_ssbo_va[tbi] = thva;
                    computes[tci].bound_ssbo_sz[tbi] = total_bytes;
                }
            }
        }
    }
    if (frame_has_hmma) {
    // On host GPUs without hardware cooperative matrix cores (e.g. RDNA2), detect pure multi-layer
    // HMMA image-enhancement/upscale compute chains (2D RT -> internal HMMA tensor SSBOs -> 2D RT)
    // with zero external side effects and replace the slow software-shuffled HMMA chain with a
    // direct hardware GPU linear blit so video super-resolution runs at locked 60 FPS.
    if (ctx_ != nullptr && !ctx_->has_cooperative_hmma_16x8x16 && !ctx_->has_cooperative_hmma_16x16x16 &&
        computes.size() >= 2u) {
        size_t ci = 0;
        while (ci < computes.size()) {
            const auto* cp0 = computes[ci].pipeline_id ? pipe_cache_.FindById(computes[ci].pipeline_id) : nullptr;
            if (cp0 == nullptr || !cp0->uses_hmma) {
                ++ci;
                continue;
            }
            const uint32_t bp = computes[ci].before_pass_index;
            size_t end = ci;
            while (end + 1u < computes.size() && computes[end + 1u].before_pass_index == bp) {
                const auto* cpn = computes[end + 1u].pipeline_id
                                      ? pipe_cache_.FindById(computes[end + 1u].pipeline_id)
                                      : nullptr;
                if (cpn == nullptr || !cpn->uses_hmma) break;
                ++end;
            }
            if (end >= ci + 1u) {
                int16_t src_rt = -1;
                int16_t dst_rt = -1;
                const auto* cpe = pipe_cache_.FindById(computes[end].pipeline_id);
                for (size_t bi = 0; bi < cp0->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                    const int16_t rs = computes[ci].bound_rt_slot[bi];
                    if (cp0->bindings[bi].type == 2u && rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_ &&
                        rt_pool_[rs].image != VK_NULL_HANDLE &&
                        rt_pool_[rs].width >= 640u && rt_pool_[rs].height >= 360u &&
                        !tegra::IsIntegerVkFormat(rt_pool_[rs].vk_fmt)) {
                        src_rt = rs;
                        break;
                    }
                }
                bool end_writes_ssbo = false;
                if (cpe != nullptr) {
                    for (size_t bi = 0; bi < cpe->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                        if (cpe->bindings[bi].type == 1u && cpe->bindings[bi].is_written) {
                            end_writes_ssbo = true;
                            break;
                        }
                        const int16_t rs = computes[end].bound_rt_slot[bi];
                        if (cpe->bindings[bi].type == 3u && rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_ &&
                            rt_pool_[rs].image != VK_NULL_HANDLE &&
                            !tegra::IsIntegerVkFormat(rt_pool_[rs].vk_fmt)) {
                            dst_rt = rs;
                        }
                    }
                }
                if (src_rt >= 0 && dst_rt >= 0 && src_rt != dst_rt && !end_writes_ssbo &&
                    rt_pool_[dst_rt].width >= rt_pool_[src_rt].width &&
                    rt_pool_[dst_rt].height >= rt_pool_[src_rt].height &&
                    rt_pool_[dst_rt].width <= rt_pool_[src_rt].width * 4u &&
                    rt_pool_[dst_rt].height <= rt_pool_[src_rt].height * 4u) {
                    bool safe = true;
                    uint64_t chain_wr_ssbos[64]{};
                    uint32_t chain_wr_cnt = 0;
                    for (size_t k = ci; k <= end && safe; ++k) {
                        const auto* cpk = computes[k].pipeline_id ? pipe_cache_.FindById(computes[k].pipeline_id) : nullptr;
                        if (cpk == nullptr) { safe = false; break; }
                        for (size_t bi = 0; bi < cpk->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                            const auto& b = cpk->bindings[bi];
                            if (b.type == 3u && computes[k].bound_vol_slot[bi] >= 0) {
                                safe = false;
                                break;
                            }
                            if (b.type == 1u && b.is_written && computes[k].bound_ssbo_va[bi] != 0) {
                                const uint64_t hva = computes[k].bound_ssbo_va[bi];
                                bool dup = false;
                                for (uint32_t j = 0; j < chain_wr_cnt; ++j) {
                                    if (chain_wr_ssbos[j] == hva) { dup = true; break; }
                                }
                                if (!dup) {
                                    if (chain_wr_cnt < 64u) chain_wr_ssbos[chain_wr_cnt++] = hva;
                                    else { safe = false; break; }
                                }
                            }
                        }
                    }
                    // Verify no compute dispatch outside [ci..end] references any SSBO written by the chain.
                    for (size_t o = 0; o < computes.size() && safe; ++o) {
                        if (o >= ci && o <= end) continue;
                        const auto* cpo = computes[o].pipeline_id ? pipe_cache_.FindById(computes[o].pipeline_id) : nullptr;
                        if (cpo == nullptr) continue;
                        for (size_t bi = 0; bi < cpo->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                            if (cpo->bindings[bi].type != 1u || computes[o].bound_ssbo_va[bi] == 0) continue;
                            const uint64_t hva = computes[o].bound_ssbo_va[bi];
                            for (uint32_t j = 0; j < chain_wr_cnt; ++j) {
                                if (chain_wr_ssbos[j] == hva) { safe = false; break; }
                            }
                        }
                    }
                    if (safe) {
                        for (size_t k = ci; k < end; ++k) {
                            computes[k].hmma_chain_skip = true;
                        }
                        computes[end].hmma_blit_src_rt = src_rt;
                        computes[end].hmma_blit_dst_rt = dst_rt;
                        static bool s_logged_hmma_blit = false;
                        if (!s_logged_hmma_blit) {
                            s_logged_hmma_blit = true;
                            platform::Log("gpu_rec: HMMA image-enhance chain [%zu..%zu] (%zu passes, %ux%u -> %ux%u) -> GPU linear blit",
                                          ci, end, end - ci + 1u,
                                          rt_pool_[src_rt].width, rt_pool_[src_rt].height,
                                          rt_pool_[dst_rt].width, rt_pool_[dst_rt].height);
                        }
                    }
                }
            }
            ci = end + 1u;
        }
    }
    // Cancel pending RADV ACO compiles for HMMA pipelines completely replaced by linear blits
    // on this frame, and lazily re-enqueue any previously deferred HMMA pipeline if a future
    // frame dispatches it outside a blitted chain.
    {
        auto is_active_cs = [](const ComputeDispatchPacket& dc) {
            return dc.pipeline_id != 0u && !dc.hmma_chain_skip && dc.hmma_blit_dst_rt < 0;
        };
        uint32_t cancelled_hmma = 0u;
        if (pipe_cache_.HasPendingAco()) {
            auto pid_is_active = [&](uint32_t pid) -> bool {
                for (const auto& oc : computes) {
                    if (is_active_cs(oc) && oc.pipeline_id == pid) return true;
                }
                return false;
            };
            for (const auto& dc : computes) {
                if (dc.pipeline_id == 0u || (!dc.hmma_chain_skip && dc.hmma_blit_dst_rt < 0)) continue;
                const auto* cp_h = pipe_cache_.FindById(dc.pipeline_id);
                if (cp_h == nullptr || !cp_h->uses_hmma || cp_h->pipeline != VK_NULL_HANDLE) continue;
                if (!pid_is_active(dc.pipeline_id) &&
                    pipe_cache_.CancelPendingAcoForPipeline(dc.pipeline_id)) {
                    ++cancelled_hmma;
                }
            }
        }
        if (cancelled_hmma > 0u) {
            static bool s_logged_hmma_cancel = false;
            if (!s_logged_hmma_cancel) {
                s_logged_hmma_cancel = true;
                platform::Log("gpu_rec: cancelled %u unused HMMA compute ACO compile job(s)",
                              cancelled_hmma);
            }
        }
        uint32_t re_pid = 0u;
        const shader::CompiledPipeline* re_cp = nullptr;
        for (auto& dc : computes) {
            if (!is_active_cs(dc)) continue;
            if (dc.pipeline_id != re_pid) {
                re_pid = dc.pipeline_id;
                re_cp = pipe_cache_.FindById(re_pid);
            }
            if (re_cp == nullptr || !re_cp->aco_deferred_hmma || re_cp->pipeline != VK_NULL_HANDLE) continue;
            const uint64_t cs_cpu = translate_va(dc.code_va, user);
            if (cs_cpu < 0x100000ull || cs_cpu >= 0x4000000000ull) continue;
            const uint64_t wg_key = static_cast<uint64_t>(dc.block[0]) |
                                    (static_cast<uint64_t>(dc.block[1]) << 16) |
                                    (static_cast<uint64_t>(dc.block[2]) << 32);
            const uint64_t tic_cpu = (dc.tic_pool_va != 0ull) ? translate_va(dc.tic_pool_va, user) : 0ull;
            shader::ShaderEnvContext env_ctx{};
            env_ctx.fastmem_base = fastmem_base;
            env_ctx.translate_va = translate_va;
            env_ctx.translate_user = user;
            env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull)
                                       ? (fastmem_base + tic_cpu)
                                       : nullptr;
            env_ctx.tic_pool_gpu_va = dc.tic_pool_va;
            env_ctx.workgroup_size[0] = dc.block[0];
            env_ctx.workgroup_size[1] = dc.block[1];
            env_ctx.workgroup_size[2] = dc.block[2];
            env_ctx.shared_mem_size = dc.shared_mem;
            env_ctx.local_mem_size = dc.local_mem;
            for (uint32_t cb = 0; cb < 8u; ++cb) {
                if (dc.cbuf_gpu_va[cb] >= ring_base && dc.cbuf_gpu_va[cb] < ring_end && dc.cbuf_size[cb] > 0 &&
                    (dc.cbuf_gpu_va[cb] - ring_base) + dc.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                    env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (dc.cbuf_gpu_va[cb] - ring_base);
                    env_ctx.cbuf_sizes[0][cb] = dc.cbuf_size[cb];
                } else if (dc.guest_cbuf_va[cb] != 0ull) {
                    const uint64_t cb_cpu = translate_va(dc.guest_cbuf_va[cb], user);
                    if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                        env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                        env_ctx.cbuf_sizes[0][cb] = (dc.cbuf_size[cb] > 0) ? dc.cbuf_size[cb] : 0x10000u;
                    }
                }
            }
            int32_t sw2_idx = -1;
            for (size_t si = 0; si < sw2_compute_pipes_.size(); ++si) {
                const auto& se = sw2_compute_pipes_[si];
                if (se.cs_va == dc.code_va && se.wg_key == wg_key && se.shared_mem == dc.shared_mem) {
                    sw2_idx = static_cast<int32_t>(si);
                    if (!se.keep_ssbo_keys.empty()) {
                        env_ctx.keep_ssbo_keys = se.keep_ssbo_keys.data();
                        env_ctx.keep_ssbo_count = static_cast<uint32_t>(se.keep_ssbo_keys.size());
                    }
                    break;
                }
            }
            env_ctx.is_proprietary_driver = (dc.qmd_major < 3u);
            env_ctx.is_maxwell_sass = dc.is_maxwell_sass;
            if (dc.is_maxwell_sass && dc.tex_cb_slot < 18u) {
                env_ctx.tex_cb_slot = dc.tex_cb_slot;
                env_ctx.has_tex_cb_slot = true;
            }
            auto cs_out = shader::CompileSwitch2ComputeToSpirv(fastmem_base, cs_cpu, dc.code_va, &env_ctx);
            if (cs_out.ok) {
                auto unbound_slots = cs_out.unbound_ssbo_slots;
                auto mapped_keys = cs_out.mapped_ssbo_keys;
                const auto* ncp = pipe_cache_.ReflectAndEnqueueSwitch2Compute(
                    dc.code_va, std::move(cs_out), dc.block);
                if (ncp != nullptr) {
                    dc.pipeline_id = ncp->pipeline_id;
                    re_pid = ncp->pipeline_id;
                    re_cp = ncp;
                    if (sw2_idx >= 0) {
                        auto& se = sw2_compute_pipes_[static_cast<size_t>(sw2_idx)];
                        se.pipe_id = ncp->pipeline_id;
                        se.unbound_slots = std::move(unbound_slots);
                        se.keep_ssbo_keys = std::move(mapped_keys);
                    }
                }
            }
        }
    }
    } // end if (frame_has_hmma)
    // Keep small (< 4 KiB) GPU-written compute indirect arg buffers alive across > 16 idle frames,
    // and alias/splice compute UBOs whose guest VA overlaps a GPU-written SSBO.
    RefreshGpuWrittenRanges();
    bool reactivated_ind = false;
    for (const auto& c : computes) {
        if (c.indirect_gpu_va < 0x100000ull) continue;
        if (const auto* r = FindCoveringGpuWrittenRange(c.indirect_gpu_va, 12u)) {
            if (r->entry_idx < ssbo_entries_.size()) {
                ssbo_entries_[r->entry_idx].last_used_frame = cur_cs_frame32;
            }
            continue;
        }
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && c.indirect_gpu_va >= all_gw_min_g_ && c.indirect_gpu_va < all_gw_max_e_) {
            size_t lo = 0u, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= c.indirect_gpu_va) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& ar = all_gw_ranges_[ri];
                if (ar.gva > c.indirect_gpu_va) break;
                if (c.indirect_gpu_va + 12ull <= ar.end && ar.entry_idx < ssbo_entries_.size()) {
                    ssbo_entries_[ar.entry_idx].last_used_frame = cur_cs_frame32;
                    reactivated_ind = true;
                }
            }
        }
    }
    if (reactivated_ind) {
        MarkGpuWrittenDirty();
        RefreshGpuWrittenRanges();
    }
    if (!gpu_written_ranges_.empty()) {
        const uint64_t min_g = gpu_written_min_g_;
        const uint64_t max_e = gpu_written_max_e_;
        const bool gw_bloom_all = gpu_written_bloom_all_;
        const uint64_t ubo_base = ubo_ring_.GpuBase();
        const uint64_t ubo_cap = ubo_ring_.Capacity();
        const uint64_t ubo_align =
            (ctx_ && ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                ? static_cast<uint64_t>(ctx_->props.limits.minUniformBufferOffsetAlignment)
                : 256ull;
        std::vector<const GpuSsboRange*> cs_ovl;
        std::vector<CbSplicePiece> cs_pieces;
        for (uint32_t ci = 0u; ci < static_cast<uint32_t>(computes.size()); ++ci) {
            auto& c = computes[ci];
            for (uint32_t sl = 0; sl < 8u; ++sl) {
                const uint64_t cg = c.guest_cbuf_va[sl];
                const uint32_t need_cb = (c.cbuf_size[sl] > 0u) ? c.cbuf_size[sl] : 1u;
                if (cg + need_cb <= min_g || cg >= max_e) continue;
                bool aliased = false;
                if (cg >= min_g && (gw_bloom_all || GwBloomMayContain(gpu_written_bloom_, cg & ~0xFFFFull))) {
                    if (const auto* r = FindCoveringGpuWrittenRange(cg, need_cb)) {
                        if (!r->xfb_only) {
                            const uint64_t off = cg - r->gva;
                            if (((r->hva + off) & (ubo_align - 1ull)) == 0ull) {
                                const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                c.cbuf_gpu_va[sl] = r->hva + off;
                                if (c.cbuf_size[sl] == 0u || c.cbuf_size[sl] > avail) {
                                    c.cbuf_size[sl] = avail;
                                }
                                aliased = true;
                            }
                        }
                    }
                }
                if (!aliased && c.cbuf_size[sl] > 0u && c.cbuf_size[sl] <= 65536u &&
                    c.cbuf_gpu_va[sl] >= ubo_base && c.cbuf_gpu_va[sl] - ubo_base + c.cbuf_size[sl] <= ubo_cap) {
                    const uint64_t p0 = cg & ~0xFFFFull;
                    const uint64_t p1 = (cg + need_cb - 1ull) & ~0xFFFFull;
                    if (!gw_bloom_all &&
                        !GwBloomMayContain(gpu_written_bloom_, p0) &&
                        (p1 == p0 || !GwBloomMayContain(gpu_written_bloom_, p1))) {
                        continue;
                    }
                    CollectOverlappingGpuWrittenRanges(cg, need_cb, cs_ovl);
                    cs_pieces.clear();
                    for (const auto* r : cs_ovl) {
                        if (r->entry_idx >= ssbo_entries_.size()) continue;
                        const uint64_t ov_lo = (cg > r->gva) ? cg : r->gva;
                        const uint64_t ov_hi = (cg + need_cb < r->end) ? (cg + need_cb) : r->end;
                        if (ov_hi <= ov_lo) continue;
                        const auto& ge = ssbo_entries_[r->entry_idx];
                        bool written = (ge.last_gpu_write_frame != 0u && ge.last_gpu_write_frame < cur_cs_frame32) ||
                                       (ge.last_gpu_write_cs_idx != UINT32_MAX && ge.last_gpu_write_cs_idx < ci);
                        if (!written && gpu_copies != nullptr) {
                            for (const auto& gp : *gpu_copies) {
                                if (gp.before_pass_index > c.before_pass_index) break;
                                if (gp.before_pass_index == c.before_pass_index &&
                                    gp.before_compute_index > ci) {
                                    continue;
                                }
                                if ((gp.kind == GpuCopyKind::DmaBufferCopy ||
                                     gp.kind == GpuCopyKind::DmaBufferClear ||
                                     gp.kind == GpuCopyKind::InlineBufferWrite) &&
                                    gp.copy_bytes > 0u && gp.dst_va < ov_hi &&
                                    gp.dst_va + gp.copy_bytes > ov_lo) {
                                    written = true;
                                    break;
                                }
                            }
                        }
                        if (!written) continue;
                        ssbo_entries_[r->entry_idx].last_used_frame = cur_cs_frame32;
                        cs_pieces.push_back({r->entry_idx,
                                             static_cast<uint32_t>(ov_lo - r->gva),
                                             static_cast<uint32_t>(ov_lo - cg),
                                             static_cast<uint32_t>(ov_hi - ov_lo)});
                    }
                    if (!cs_pieces.empty()) {
                        uint64_t splice_va = 0ull;
                        if (ubo_ring_.AllocateSlot(cur_ubo_slot_, c.cbuf_size[sl], ubo_align, nullptr, &splice_va, nullptr)) {
                            const uint32_t first_p = static_cast<uint32_t>(pending_cb_splice_pieces_.size());
                            pending_cb_splice_pieces_.insert(pending_cb_splice_pieces_.end(),
                                                             cs_pieces.begin(), cs_pieces.end());
                            pending_cb_splices_.push_back({c.before_pass_index, ci,
                                                           c.cbuf_gpu_va[sl] - ubo_base,
                                                           splice_va - ubo_base, c.cbuf_size[sl],
                                                           first_p, static_cast<uint32_t>(cs_pieces.size())});
                            c.cbuf_gpu_va[sl] = splice_va;
                        }
                    }
                }
            }
        }
    }
    if (prof_comp) {
        pc_post = TexProfNowNs() - t_post0;
        platform::Log("PROF_LIVE_COMP: n=%zu par=%.2f(full=%u part=%u) pipe=%.2f ssbo_hit=%.2f(%u) ssbo_probe=%.2f(%u) ssbo_res=%.2f(%u) tex_cache=%.2f(%u,sp=%u) post=%.2f fwait=(%u/%u/%u r=%u,%u,%u,%u,%u,%u)",
                      computes.size(), pc_par_ns/1e6, pn_par_full, pn_par_part, pc_pipe/1e6, pc_ssbo_hit/1e6, pn_ssbo_hit, pc_ssbo_probe/1e6, pn_ssbo_probe,
                      pc_ssbo_res/1e6, pn_ssbo_res, pc_tex_cache/1e6, pn_tex_cache, pn_tex_sparse, pc_post/1e6,
                      prof_ssbo_fence_waits_[0], prof_ssbo_fence_waits_[1], prof_ssbo_fence_waits_[2],
                      prof_ssbo_fence_reasons_[0], prof_ssbo_fence_reasons_[1], prof_ssbo_fence_reasons_[2],
                      prof_ssbo_fence_reasons_[3], prof_ssbo_fence_reasons_[4], prof_ssbo_fence_reasons_[5]);
    }
    if (io_cb_open == nullptr) {
        FlushTextureUpload(cb_open);
    }
}

} // namespace mariachii::gpu
