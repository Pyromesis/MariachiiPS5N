// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/parallel_recorder_compute_state.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "shader/descriptor_plan.h"
#include "gpu/attachment_plan.h"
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

void ParallelRecorder::ResolveComputeWorkers(ComputeResolveState& frame, ComputeWorkerBatch& batch) {
    using PrecompiledCs = ComputeWorkerBatch::PrecompiledCs;
    auto& [fastmem_base, computes, translate_va, user, defer_gw_sync, ring_base,
           ring_end, ring_cpu, prof_comp, cur_cs_frame32] = frame;
    auto& [translate_span_ts, cur_cs_seq, precompiled_cs, ubo_cap_cs,
           pn_par_full, pn_par_part, pc_par_ns] = batch;
    if (constant_snapshot_active_) {
        FinishConstantSnapshot();
    }
    const uint64_t t_par0 = prof_comp ? TexProfNowNs() : 0ull;
    cs_par_slots_.assign(computes.size(), CsParSlot{});
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
        cs_par_touches_[w].clear();
        cs_par_img_touches_[w].clear();
    }
    struct CsParResolveCtx {
        ParallelRecorder* self;
        const uint8_t* fastmem_base;
        std::vector<ComputeDispatchPacket>* computes;
        TranslateSpanWorkerFn translate_span_ts;
        void* user;
        const uint8_t* ring_cpu;
        uint64_t ring_base;
        uint64_t ring_end;
        uint64_t ubo_cap;
        uint64_t cur_cs_seq;
        uint32_t cur_cs_frame32;
        uint32_t cur_tex_f;
        uint64_t tlb_ep;
        const TicTscSnapView* snap_view;
        bool defer_gw_sync;
        bool has_dp;
        bool use_dirty_ring;
        size_t ubo_reserve;
        size_t ubo_lim;
        std::atomic<uint32_t> cold_pipe_misses{0u};
    } rctx{this, fastmem_base, &computes, translate_span_ts, user, ring_cpu, ring_base, ring_end,
           ubo_cap_cs, cur_cs_seq, cur_cs_frame32, static_cast<uint32_t>(gpu_submit_seq_),
           cur_tlb_epoch_, g_active_tic_tsc_snaps.load(std::memory_order_acquire),
           defer_gw_sync, HasDirtyPageTracking(), use_dirty_ring_,
           (ubo_cap_cs >= (128ull << 20)) ? (32ull << 20) : 0u, ubo_ring_.LimitSlot(cur_ubo_slot_), {0u}};

    RunParallelExact(
        static_cast<uint32_t>(computes.size()), kMaxWorkers,
        [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
            auto* cx = static_cast<CsParResolveCtx*>(u);
            auto* self = cx->self;
            auto& comps = *cx->computes;
            const uint32_t widx = wid & 3u;
            auto& touches = self->cs_par_touches_[widx];
            auto& img_touches = self->cs_par_img_touches_[widx];
            auto& ephems = self->cs_par_ephem_[widx];
            struct WCsTsc {
                uint64_t pool_key = 0;
                uint32_t idx = UINT32_MAX;
                uint64_t sampler = 0;
            };
            struct WCsTic {
                uint64_t pool_key = 0;
                uint32_t key = UINT32_MAX;
                const CachedTexture* tex = nullptr;
                int16_t rt_slot = -1;
                int16_t vol_slot = -1;
                uint8_t touch_kind = 0xFFu;
                uint8_t touch_mip = 0u;
                uint8_t touch_face = 0u;
            };
            WCsTsc w_tsc[256]{};
            WCsTic w_tic[256]{};
            uint64_t w_tic_va = 0ull, w_tic_cpu = 0ull, w_tic_contig = 0ull;
            uint64_t w_tsc_va = 0ull, w_tsc_cpu = 0ull, w_tsc_contig = 0ull;
            struct WCsSsbo {
                uint64_t gva = 0;
                uint64_t hva = 0;
                uint32_t hsz = 0;
                uint32_t explicit_sz = 0;
                int32_t entry_idx = -1;
                int32_t touch_pos = -1;
                uint8_t wr = 0;
                uint8_t is_gw = 0;
            };
            static constexpr uint32_t kWSets = 512u;
            WCsSsbo w_ssbo[kWSets][2]{};
            uint8_t w_rr[kWSets]{};
            auto w_store = [&](uint32_t set, const WCsSsbo& v) {
                if (w_ssbo[set][0].gva == v.gva || w_ssbo[set][0].gva == 0ull) {
                    w_ssbo[set][0] = v;
                } else if (w_ssbo[set][1].gva == v.gva || w_ssbo[set][1].gva == 0ull) {
                    w_ssbo[set][1] = v;
                } else {
                    const uint32_t way = w_rr[set] & 1u;
                    w_rr[set] = static_cast<uint8_t>(way ^ 1u);
                    w_ssbo[set][way] = v;
                }
            };
            uint64_t cb_tr_gva[8]{};
            uint64_t cb_tr_cpu[8]{};
            uint64_t cb_tr_contig[8]{};
            uint64_t last_ind_pg = UINT64_MAX;
            uint64_t last_ind_cpu = 0ull;
            uint32_t last_pid = 0u;
            const shader::CompiledPipeline* last_cp = nullptr;
            uint8_t* w_ephem_cpu = nullptr;
            uint64_t w_ephem_gpu = 0ull;
            uint32_t w_ephem_rem = 0u;
            auto w_alloc_ephem = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
                const uint32_t al = (sz + 63u) & ~63u;
                if (al <= w_ephem_rem) {
                    *out_cpu = w_ephem_cpu;
                    *out_gpu = w_ephem_gpu;
                    w_ephem_cpu += al;
                    w_ephem_gpu += al;
                    w_ephem_rem -= al;
                    return true;
                }
                constexpr uint32_t kChunk = 131072u;
                const size_t used = self->ubo_ring_.UsedBytesSlot(self->cur_ubo_slot_);
                if (used + al + cx->ubo_reserve > cx->ubo_lim) return false;
                void* cp_ptr = nullptr;
                uint64_t g_va = 0ull;
                if (al < kChunk / 2u && used + kChunk + cx->ubo_reserve <= cx->ubo_lim &&
                    self->ubo_ring_.AllocateAtomicSlot(self->cur_ubo_slot_, kChunk, 64u, &cp_ptr, &g_va)) {
                    *out_cpu = cp_ptr;
                    *out_gpu = g_va;
                    w_ephem_cpu = static_cast<uint8_t*>(cp_ptr) + al;
                    w_ephem_gpu = g_va + al;
                    w_ephem_rem = kChunk - al;
                    return true;
                }
                return self->ubo_ring_.AllocateAtomicSlot(self->cur_ubo_slot_, al, 64u, out_cpu, out_gpu);
            };
            for (uint32_t ci = begin; ci < end; ++ci) {
                auto& c = comps[ci];
                c.hmma_blit_src_rt = -1;
                c.hmma_blit_dst_rt = -1;
                c.hmma_chain_skip = false;
                c.pipeline_id = 0u;
                if (c.code_va < 0x100000ull || c.grid[0] == 0u || c.grid[1] == 0u || c.grid[2] == 0u) {
                    self->cs_par_slots_[ci].mode = 2u;
                    continue;
                }
                const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                        (static_cast<uint64_t>(c.block[1]) << 16) |
                                        (static_cast<uint64_t>(c.block[2]) << 32);
                uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
                ch ^= ch >> 33;
                ch *= 0xff51afd7ed558ccdull;
                ch ^= ch >> 33;
                const size_t cmask = self->sw2_compute_pipe_hash_.size() - 1u;
                size_t cslot = static_cast<size_t>(ch) & cmask;
                int32_t found_idx = -1;
                for (size_t pr = 0u; pr < self->sw2_compute_pipe_hash_.size(); ++pr) {
                    const int32_t ei = self->sw2_compute_pipe_hash_[cslot];
                    if (ei < 0) break;
                    const auto& e = self->sw2_compute_pipes_[static_cast<size_t>(ei)];
                    if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) {
                        found_idx = ei;
                        break;
                    }
                    cslot = (cslot + 1u) & cmask;
                }
                if (found_idx < 0) {
                    cx->cold_pipe_misses.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                const auto& pe = self->sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                auto slot_is_mapped_par = [&](const shader::UnboundSsboSlot& us) -> bool {
                    uint64_t ptr = 0ull;
                    bool got_p = false;
                    if (us.cbuf_index < 8u) {
                        if (c.cbuf_gpu_va[us.cbuf_index] >= cx->ring_base && c.cbuf_gpu_va[us.cbuf_index] < cx->ring_end &&
                            us.cbuf_offset + 8u <= c.cbuf_size[us.cbuf_index] &&
                            (c.cbuf_gpu_va[us.cbuf_index] - cx->ring_base) + us.cbuf_offset + 8u <= cx->ubo_cap) {
                            std::memcpy(&ptr, cx->ring_cpu + (c.cbuf_gpu_va[us.cbuf_index] - cx->ring_base) + us.cbuf_offset, 8);
                            got_p = true;
                        } else if (c.guest_cbuf_va[us.cbuf_index] != 0ull &&
                                   (c.cbuf_size[us.cbuf_index] == 0u || us.cbuf_offset + 8u <= c.cbuf_size[us.cbuf_index])) {
                            uint64_t ucg = 0ull;
                            const uint64_t ucpu = cx->translate_span_ts(c.guest_cbuf_va[us.cbuf_index] + us.cbuf_offset, &ucg, widx, cx->user);
                            if (ucpu >= 0x100000ull && ucpu < 0x4000000000ull && ucg >= 8ull) {
                                std::memcpy(&ptr, cx->fastmem_base + ucpu, 8);
                                got_p = true;
                            }
                        }
                    }
                    if (!got_p || ptr < 0x100000ull || (ptr >> 40) != 0ull) return false;
                    if (us.indirect_offset == 0xFFFFFFFFu) {
                        uint64_t pcg = 0ull;
                        const uint64_t pcpu = cx->translate_span_ts(ptr, &pcg, widx, cx->user);
                        return pcpu >= 0x100000ull && pcpu < 0x4000000000ull;
                    }
                    uint64_t hcg = 0ull;
                    const uint64_t hcpu = cx->translate_span_ts(ptr + us.indirect_offset, &hcg, widx, cx->user);
                    if (hcpu >= 0x100000ull && hcpu < 0x4000000000ull && hcg >= 8ull) {
                        uint64_t addr = 0ull;
                        std::memcpy(&addr, cx->fastmem_base + hcpu, 8);
                        if (addr >= 0x100000ull && (addr >> 40) == 0ull) {
                            uint64_t acg = 0ull;
                            const uint64_t acpu = cx->translate_span_ts(addr, &acg, widx, cx->user);
                            return acpu >= 0x100000ull && acpu < 0x4000000000ull;
                        }
                    }
                    return false;
                };
                uint32_t chosen_pid = pe.pipe_id;
                if (pe.per_dispatch_variants) {
                    uint64_t sig = 0x9e3779b97f4a7c15ull;
                    uint64_t act_keys[128];
                    size_t act_n = 0u;
                    bool act_overflow = false;
                    for (const auto& ps : pe.probe_slots) {
                        if (slot_is_mapped_par(ps)) {
                            const uint64_t k = (static_cast<uint64_t>(ps.cbuf_index) << 48) ^
                                               (static_cast<uint64_t>(ps.cbuf_offset) << 16) ^
                                               ps.indirect_offset;
                            sig = (sig ^ k) * 0x100000001b3ull;
                            const uint64_t pk = (ps.indirect_offset != 0xFFFFFFFFu)
                                                    ? ((1ull << 63) |
                                                       (static_cast<uint64_t>(ps.indirect_offset & 0x3FFFFFu) << 40) |
                                                       (static_cast<uint64_t>(ps.cbuf_index & 0xFFu) << 32) |
                                                       ps.cbuf_offset)
                                                    : ((static_cast<uint64_t>(ps.cbuf_index & 0xFFu) << 32) |
                                                       ps.cbuf_offset);
                            if (act_n < 128u) act_keys[act_n++] = pk;
                            else act_overflow = true;
                        }
                    }
                    chosen_pid = 0u;
                    for (const auto& v : pe.variants) {
                        if (v.active_sig == sig) { chosen_pid = v.pipe_id; break; }
                    }
                    if (chosen_pid == 0u && !act_overflow) {
                        for (const auto& v : pe.variants) {
                            if (act_n > v.covered_keys.size()) continue;
                            bool covers = true;
                            for (size_t ai = 0u; ai < act_n; ++ai) {
                                if (!std::binary_search(v.covered_keys.begin(), v.covered_keys.end(), act_keys[ai])) {
                                    covers = false;
                                    break;
                                }
                            }
                            if (covers) { chosen_pid = v.pipe_id; break; }
                        }
                    }
                    if (chosen_pid == 0u) continue;
                } else {
                    if (chosen_pid == 0u) continue;
                    if (!pe.unbound_slots.empty()) {
                        bool need_rb = false;
                        for (const auto& us : pe.unbound_slots) {
                            if (slot_is_mapped_par(us)) { need_rb = true; break; }
                        }
                        if (need_rb) continue;
                    }
                }
                const auto* cp = (chosen_pid == last_pid) ? last_cp : self->pipe_cache_.FindById(chosen_pid);
                last_pid = chosen_pid;
                last_cp = cp;
                if (cp == nullptr || cp->batch_transfer.valid || cp->uses_hmma || cp->aco_deferred_hmma ||
                    !cp->handle_programs.empty()) {
                    continue;
                }
                c.pipeline_id = chosen_pid;
                const size_t nb_init = cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings;
                for (size_t i = 0u; i < nb_init; ++i) {
                    c.bound_tex[i] = nullptr;
                    c.bound_rt_slot[i] = -1;
                    c.bound_vol_slot[i] = -1;
                    c.bound_sampler[i] = 0u;
                    c.bound_ssbo_va[i] = 0ull;
                    c.bound_ssbo_sz[i] = 0u;
                }
                uint64_t res_lo = 0ull, res_hi = 0ull;
                bool all_done = true;
                bool any_par_img = false;
                auto mark_res = [&](uint8_t bi_u8) {
                    if (bi_u8 < 64u) res_lo |= (1ull << bi_u8);
                    else if (bi_u8 < 128u) res_hi |= (1ull << (bi_u8 - 64u));
                };
                bool tic_pool_ready = false;
                bool w_has_tic = false, w_has_tsc = false;
                uint16_t w_tic_snap_id = 0u, w_tsc_snap_id = 0u;
                uint64_t w_tic_pool_key = 0ull, w_tsc_pool_key = 0ull;
                auto ensure_w_tic_tsc = [&]() {
                    if (tic_pool_ready) return;
                    tic_pool_ready = true;
                    if (c.tic_pool_va != w_tic_va) {
                        w_tic_va = c.tic_pool_va;
                        w_tic_contig = 0ull;
                        w_tic_cpu = (c.tic_pool_va != 0ull)
                                        ? cx->translate_span_ts(c.tic_pool_va, &w_tic_contig, widx, cx->user)
                                        : 0ull;
                    }
                    if (c.tsc_pool_va != w_tsc_va) {
                        w_tsc_va = c.tsc_pool_va;
                        w_tsc_contig = 0ull;
                        w_tsc_cpu = (c.tsc_pool_va != 0ull)
                                        ? cx->translate_span_ts(c.tsc_pool_va, &w_tsc_contig, widx, cx->user)
                                        : 0ull;
                    }
                    w_tic_snap_id = cx->snap_view ? cx->snap_view->CompTicId(ci) : 0u;
                    w_tsc_snap_id = cx->snap_view ? cx->snap_view->CompTscId(ci) : 0u;
                    w_tic_pool_key = c.tic_pool_va | (static_cast<uint64_t>(w_tic_snap_id) << 48);
                    w_tsc_pool_key = c.tsc_pool_va | (static_cast<uint64_t>(w_tsc_snap_id) << 48);
                    w_has_tic = (w_tic_snap_id != 0u) || (w_tic_cpu >= 0x100000ull && w_tic_cpu < 0x4000000000ull);
                    w_has_tsc = (w_tsc_snap_id != 0u) || (w_tsc_cpu >= 0x100000ull && w_tsc_cpu < 0x4000000000ull);
                };
                auto read_cs_cbuf_u32_par = [&](uint32_t cidx, uint32_t coff, uint32_t* out_v) -> bool {
                    if (cidx >= 8u) return false;
                    const uint8_t* ptr = (coff + 4u <= c.cbuf_size[cidx])
                                             ? self->TryMapCbufHostPtr(c.cbuf_gpu_va[cidx], coff, 4u)
                                             : nullptr;
                    if (ptr != nullptr) {
                        std::memcpy(out_v, ptr, 4);
                        return true;
                    }
                    if (c.guest_cbuf_va[cidx] != 0ull) {
                        const uint64_t gva = c.guest_cbuf_va[cidx];
                        if (cb_tr_gva[cidx] != gva) {
                            cb_tr_gva[cidx] = gva;
                            cb_tr_contig[cidx] = 0ull;
                            cb_tr_cpu[cidx] = cx->translate_span_ts(gva, &cb_tr_contig[cidx], widx, cx->user);
                        }
                        if (cb_tr_cpu[cidx] >= 0x100000ull && cb_tr_cpu[cidx] < 0x4000000000ull &&
                            static_cast<uint64_t>(coff) + 4ull <= cb_tr_contig[cidx]) {
                            std::memcpy(out_v, cx->fastmem_base + cb_tr_cpu[cidx] + coff, 4);
                            return true;
                        }
                        uint64_t cg0 = 0ull;
                        const uint64_t cb_cpu = cx->translate_span_ts(gva + coff, &cg0, widx, cx->user);
                        if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull && cg0 >= 4ull) {
                            std::memcpy(out_v, cx->fastmem_base + cb_cpu, 4);
                            return true;
                        }
                    }
                    *out_v = 0u;
                    return true;
                };
                for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                    const size_t bi = bi_u8;
                    const auto& b = cp->bindings[bi];
                    const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
                    const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
                    if (b.type == 2u || b.type == 3u) {
                        if (b.count > 1u || b.handle_program != 0xFFFFFFFFu || b.cbuf_index >= 8u) {
                            all_done = false;
                            continue;
                        }
                        ensure_w_tic_tsc();
                        if (!w_has_tic) {
                            mark_res(bi_u8);
                            continue;
                        }
                        uint32_t raw_h = 0u;
                        if (!read_cs_cbuf_u32_par(b.cbuf_index, b.cbuf_offset, &raw_h)) {
                            all_done = false;
                            continue;
                        }
                        uint32_t handle = raw_h << b.shift_left;
                        if (b.has_secondary) {
                            uint32_t sec_h = 0u;
                            if (b.sec_cbuf_index >= 8u ||
                                !read_cs_cbuf_u32_par(b.sec_cbuf_index, b.sec_cbuf_offset, &sec_h)) {
                                all_done = false;
                                continue;
                            }
                            handle |= (sec_h << b.sec_shift_left);
                        }
                        const uint32_t tic_idx = handle & 0xFFFFFu;
                        if (tic_idx >= 1048576u) {
                            mark_res(bi_u8);
                            continue;
                        }
                        const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
                        uint64_t par_sampler = 0ull;
                        uint32_t par_tsc[8]{};
                        bool got_par_tsc = false;
                        auto read_par_tsc = [&]() -> bool {
                            if (got_par_tsc) return true;
                            if (!w_has_tsc) return false;
                            if (w_tsc_snap_id != 0u) {
                                if (const uint8_t* sp = cx->snap_view->ReadEntry(true, w_tsc_snap_id, c.tsc_pool_va, tsc_idx)) {
                                    std::memcpy(par_tsc, sp, 32);
                                    got_par_tsc = true;
                                    return true;
                                }
                            }
                            const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                            uint64_t tsc_ec = 0ull;
                            uint64_t tsc_cg = 0ull;
                            if (tsc_off + 32ull <= w_tsc_contig) {
                                tsc_ec = w_tsc_cpu + tsc_off;
                                tsc_cg = 32ull;
                            } else {
                                tsc_ec = cx->translate_span_ts(c.tsc_pool_va + tsc_off, &tsc_cg, widx, cx->user);
                            }
                            if (tsc_ec >= 0x100000ull && tsc_ec < 0x4000000000ull && tsc_cg >= 32ull) {
                                std::memcpy(par_tsc, cx->fastmem_base + tsc_ec, 32);
                                got_par_tsc = true;
                                return true;
                            }
                            return false;
                        };
                        if (w_has_tsc) {
                            const uint32_t tslot = tsc_idx & 255u;
                            if (w_tsc[tslot].pool_key == w_tsc_pool_key && w_tsc[tslot].idx == tsc_idx) {
                                par_sampler = w_tsc[tslot].sampler;
                            } else if (read_par_tsc() && (tsc_idx > 0u || (par_tsc[0] | par_tsc[1]) != 0u)) {
                                const VkSampler sh = self->tex_cache_.FindSampler(par_tsc, 0u);
                                if (sh == VK_NULL_HANDLE) {
                                    all_done = false;
                                    continue;
                                }
                                par_sampler = reinterpret_cast<uint64_t>(sh);
                                w_tsc[tslot] = {w_tsc_pool_key, tsc_idx, par_sampler};
                            }
                        }
                        auto apply_par_min_lod_clamp = [&](const CachedTexture* eff, uint64_t* io_samp) -> bool {
                            if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return true;
                            VkSampler cs = VK_NULL_HANDLE;
                            if (read_par_tsc() && (tsc_idx > 0u || (par_tsc[0] | par_tsc[1]) != 0u)) {
                                cs = self->tex_cache_.FindSampler(par_tsc, eff->min_lod_clamp);
                                if (cs == VK_NULL_HANDLE) return false;
                            } else {
                                cs = self->tex_cache_.FindClampedDefaultSampler(eff->min_lod_clamp);
                                if (cs == VK_NULL_HANDLE) return false;
                            }
                            *io_samp = reinterpret_cast<uint64_t>(cs);
                            return true;
                        };
                        const uint32_t cs_tic_key =
                            tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                            ((b.type == 3u) ? (1u << 21) : 0u) | (c.is_maxwell_sass ? (1u << 22) : 0u);
                        const uint32_t cs_tslot =
                            (tic_idx ^ ((b.tex_type == 3u) ? 128u : 0u) ^ ((b.type == 3u) ? 64u : 0u) ^
                             (c.is_maxwell_sass ? 32u : 0u)) & 255u;
                        if (w_tic[cs_tslot].pool_key == w_tic_pool_key &&
                            w_tic[cs_tslot].key == cs_tic_key &&
                            w_tic[cs_tslot].tex != nullptr) {
                            const auto& wt = w_tic[cs_tslot];
                            const bool st_rt_needs_seed =
                                (b.type == 3u && wt.rt_slot >= 0 &&
                                 static_cast<uint32_t>(wt.rt_slot) < self->rt_pool_active_ &&
                                 self->rt_pool_[wt.rt_slot].cpu_seeded_storage);
                            const bool need_2d_arr =
                                (b.type == 2u && b.tex_type == 3u && wt.tex->view_is_2d &&
                                 wt.tex->view_2d_array == VK_NULL_HANDLE);
                            if (!st_rt_needs_seed && !need_2d_arr &&
                                (b.type != 2u || apply_par_min_lod_clamp(wt.tex, &par_sampler))) {
                                c.bound_tex[bi] = wt.tex;
                                c.bound_sampler[bi] = par_sampler;
                                c.bound_rt_slot[bi] = wt.rt_slot;
                                c.bound_vol_slot[bi] = wt.vol_slot;
                                const uint8_t is_wr_u8 = (b.type == 3u && (b.is_written || !b.is_read)) ? 1u : 0u;
                                if (wt.vol_slot >= 0 && static_cast<uint32_t>(wt.vol_slot) < self->vol_pool_active_) {
                                    if (__atomic_load_n(&self->vol_pool_[wt.vol_slot].last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                        __atomic_store_n(&self->vol_pool_[wt.vol_slot].last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                    }
                                    if (b.type == 3u && wt.touch_kind != 0xFFu) {
                                        img_touches.push_back({static_cast<uint16_t>(wt.vol_slot), wt.touch_kind,
                                                               is_wr_u8, wt.touch_mip, wt.touch_face});
                                    }
                                } else if (wt.rt_slot >= 0 && static_cast<uint32_t>(wt.rt_slot) < self->rt_pool_active_) {
                                    if (__atomic_load_n(&self->rt_pool_[wt.rt_slot].last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                        __atomic_store_n(&self->rt_pool_[wt.rt_slot].last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                    }
                                    if (is_wr_u8) {
                                        img_touches.push_back({static_cast<uint16_t>(wt.rt_slot), 0u, 1u, 0u, 0u});
                                    }
                                }
                                any_par_img = true;
                                mark_res(bi_u8);
                                continue;
                            }
                        }
                        uint32_t tic[8]{};
                        bool got_tic = false;
                        if (w_tic_snap_id != 0u) {
                            if (const uint8_t* sp = cx->snap_view->ReadEntry(false, w_tic_snap_id, c.tic_pool_va, tic_idx)) {
                                std::memcpy(tic, sp, 32);
                                got_tic = true;
                            }
                        }
                        if (!got_tic) {
                            const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ull;
                            uint64_t tic_ec = 0ull, tic_cg = 0ull;
                            if (tic_off + 32ull <= w_tic_contig) {
                                tic_ec = w_tic_cpu + tic_off;
                                tic_cg = 32ull;
                            } else {
                                tic_ec = cx->translate_span_ts(c.tic_pool_va + tic_off, &tic_cg, widx, cx->user);
                            }
                            if (tic_ec < 0x100000ull || tic_ec >= 0x4000000000ull || tic_cg < 32ull) {
                                mark_res(bi_u8);
                                continue;
                            }
                            std::memcpy(tic, cx->fastmem_base + tic_ec, 32);
                        }
                        const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                        const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
                        const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
                        const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                        const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
                        if (tex_gva < 0x100000ull || width == 0u || height == 0u || width > kMaxRtDimW || height > kMaxRtDimH) {
                            c.bound_sampler[bi] = par_sampler;
                            mark_res(bi_u8);
                            continue;
                        }
                        const uint32_t tic_fmt = tic[0] & 0x7Fu;
                        const uint32_t comp_type = (tic[0] >> 7) & 7u;
                        const uint32_t cs_swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                        const VkFormat mapped_st = TicFormatToStorageVk(tic_fmt, comp_type, cs_swizzle_bits);
                        const VkFormat want_storage_fmt = (mapped_st != VK_FORMAT_UNDEFINED)
                                                              ? mapped_st
                                                              : VK_FORMAT_R16G16B16A16_SFLOAT;
                        const uint32_t cs_hdr_ver = (tic[2] >> 21) & 7u;
                        const bool cs_block_linear = (cs_hdr_ver == 3u || cs_hdr_ver == 4u);
                        const uint32_t cs_cube_side = (tex_type == 1u && cs_block_linear)
                                                          ? CubeSide(width, height, SurfaceFormatBpp(want_storage_fmt))
                                                          : 0u;
                        const bool cs_srgb = ((tic[4] >> 22) & 1u) != 0;
                        const VkFormat want_cs_vk = (b.type == 3u)
                                                        ? ((b.img_format == 8u && self->ctx_->has_image_atomic_int64)
                                                               ? VK_FORMAT_R64_UINT
                                                               : want_storage_fmt)
                                                        : TicFormatToRtVk(tic_fmt, comp_type, cs_srgb);
                        const uint32_t cs_max_mip = (tic[3] >> 28) & 0xFu;
                        const uint32_t cs_max_lod = (tic[7] >> 4) & 0xFu;
                        const uint32_t base_mip = tic[7] & 0xFu;
                        const CachedTexture* res_tex = nullptr;
                        int16_t res_rt = -1;
                        int16_t res_vol = -1;
                        uint8_t res_tkind = 0xFFu, res_tmip = 0u, res_tface = 0u;
                        bool img_matched = false;
                        bool img_defer = false;
                        bool cacheable_tic = false;
                        const uint8_t is_wr_u8 = (b.type == 3u && (b.is_written || !b.is_read)) ? 1u : 0u;

                        // 1) Cube-face-mip 2D view into existing vol_pool_ cubemap
                        if (tex_type == 1u && cs_block_linear && cs_cube_side >= 1u && cs_cube_side <= 512u &&
                            !self->vol_cube_slots_.empty()) {
                            const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                            const uint32_t tws_g = (tic[3] >> 10) & 7u;
                            const uint32_t nmip_g = cs_max_mip + 1u;
                            const uint32_t bpp_g = SurfaceFormatBpp(want_storage_fmt);
                            TegraMipLevelInfo cmi[16]{};
                            size_t tic_stride = 0u;
                            if (bpp_g > 0u) {
                                ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, cmi, &tic_stride);
                            }
                            for (const uint32_t vs : self->vol_cube_slots_) {
                                const auto& vl = self->vol_pool_[vs];
                                if (vl.image == VK_NULL_HANDLE || vl.gpu_va == 0ull || vl.cube_face_mip_table == nullptr) continue;
                                if (vl.format != want_storage_fmt) continue;
                                if (vl.layer_stride == 0ull) {
                                    if (tex_gva >= vl.gpu_va && tic_stride > 0u &&
                                        (tex_gva - vl.gpu_va) < static_cast<uint64_t>(vl.array_layers) * tic_stride) {
                                        img_defer = true;
                                        break;
                                    }
                                    continue;
                                }
                                if (tex_gva < vl.gpu_va) continue;
                                const uint64_t rel = tex_gva - vl.gpu_va;
                                if (rel >= static_cast<uint64_t>(vl.array_layers) * vl.layer_stride) continue;
                                const uint32_t face = static_cast<uint32_t>(rel / vl.layer_stride);
                                const uint64_t in_face = rel % vl.layer_stride;
                                if (vl.face_bytes != 0ull && in_face >= vl.face_bytes) continue;
                                uint32_t target_mip = UINT32_MAX;
                                if (in_face == 0ull) {
                                    const bool full_face_dim = (vl.width == cs_cube_side && vl.height == cs_cube_side);
                                    const bool sub_mip_dim = (std::max(1u, vl.width >> base_mip) == cs_cube_side &&
                                                              std::max(1u, vl.height >> base_mip) == cs_cube_side);
                                    if (base_mip < vl.mip_levels && base_mip < 8u && (full_face_dim || sub_mip_dim)) {
                                        target_mip = base_mip;
                                    }
                                } else if (vl.mip_levels > 1u) {
                                    const uint32_t nm = std::min(vl.mip_levels, 8u);
                                    for (uint32_t m = 1u; m < nm; ++m) {
                                        if (in_face != vl.cube_offsets[m]) continue;
                                        const uint32_t eff_m = m + base_mip;
                                        if (eff_m < nm &&
                                            std::max(1u, vl.width >> eff_m) == cs_cube_side &&
                                            std::max(1u, vl.height >> eff_m) == cs_cube_side) {
                                            target_mip = eff_m;
                                            break;
                                        }
                                    }
                                }
                                if (target_mip != UINT32_MAX && face < 24u && face < vl.array_layers &&
                                    target_mip < 8u && target_mip < vl.mip_levels &&
                                    vl.cube_face_mip_views[face][target_mip] != VK_NULL_HANDLE) {
                                    res_tex = &vl.cube_face_mip_table->tex[face][target_mip];
                                    res_vol = static_cast<int16_t>(vs);
                                    if (__atomic_load_n(&self->vol_pool_[vs].last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                        __atomic_store_n(&self->vol_pool_[vs].last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                    }
                                    if (b.type == 3u) {
                                        res_tkind = 2u;
                                        res_tmip = static_cast<uint8_t>(target_mip);
                                        res_tface = static_cast<uint8_t>(face);
                                        img_touches.push_back({static_cast<uint16_t>(vs), 2u, is_wr_u8,
                                                               res_tmip, res_tface});
                                    } else {
                                        cacheable_tic = true;
                                    }
                                    img_matched = true;
                                    break;
                                }
                            }
                            if (!img_matched && !img_defer && b.type == 3u && width == height && width >= 16u &&
                                (depth == 6u || depth == 12u) && tic_stride > 0u) {
                                img_defer = true;
                            }
                        }

                        // 2) Existing vol_pool_ target
                        const bool is_2d_mip_vol =
                            (tex_type == 1u || tex_type == 7u) && cs_max_mip > 0u &&
                            width >= 2u && height >= 2u && width <= 4096u && height <= 4096u;
                        const bool use_vol_pool =
                            (tex_type == 2u || tex_type == 3u || tex_type == 5u || tex_type == 8u) ||
                            (is_2d_mip_vol && (b.type == 3u || BloomMayContain(self->vol_va_bloom_, tex_gva))) ||
                            ((tex_type == 1u || tex_type == 7u) && (b.type == 2u || b.type == 3u) &&
                             (BloomMayContain(self->vol_va_bloom_, tex_gva) ||
                              (depth == 1u && self->vol_pool_active_ > 0u)));
                        if (!img_matched && !img_defer && use_vol_pool) {
                            if (b.type == 2u && tex_type == 3u) {
                                uint64_t cube_cva = 0ull;
                                if (self->image_registry_.HasAnyCpuVa()) {
                                    uint64_t ccg = 0ull;
                                    const uint64_t c0 = cx->translate_span_ts(tex_gva, &ccg, widx, cx->user);
                                    if (c0 >= 0x100000ull && c0 < 0x4000000000ull) cube_cva = c0;
                                }
                                bool need_ser = false;
                                res_tex = self->ResolveSingleCubeMip(tic, cx->cur_cs_seq, &res_vol,
                                                                     /*allow_create=*/false, &need_ser, cube_cva);
                                if (need_ser) {
                                    img_defer = true;
                                } else if (res_tex != nullptr) {
                                    img_matched = true;
                                    cacheable_tic = true;
                                }
                            }
                            if (!img_matched && !img_defer && BloomMayContain(self->vol_va_bloom_, tex_gva)) {
                                uint32_t best_vs = UINT32_MAX;
                                uint64_t best_frame = 0ull;
                                for (uint32_t vs = 0u; vs < self->vol_pool_active_; ++vs) {
                                    const auto& vl = self->vol_pool_[vs];
                                    if (vl.image == VK_NULL_HANDLE) continue;
                                    if (vl.gpu_va == tex_gva &&
                                        ImageRegistry::VolSlotMatchesComputeTic(
                                            vl.tex_type, vl.width, vl.height, vl.depth,
                                            tex_type, width, height, depth,
                                            vl.format, want_cs_vk, tic_fmt, b.type == 3u,
                                            vl.is_4bpp_mutable)) {
                                        const uint64_t luf = __atomic_load_n(&vl.last_used_frame, __ATOMIC_RELAXED);
                                        if (best_vs == UINT32_MAX || luf >= best_frame) {
                                            best_vs = vs;
                                            best_frame = luf;
                                        }
                                        continue;
                                    }
                                    if (best_vs == UINT32_MAX &&
                                        vl.tex_type == 8u && vl.array_layers == 12u &&
                                        vl.width == 128u && vl.height == 128u &&
                                        tex_gva == vl.gpu_va + 0x84000ull && b.type == 3u) {
                                        const uint32_t m = (base_mip < vl.mip_levels && base_mip < 8u &&
                                                            vl.mip_views_hi[base_mip] != VK_NULL_HANDLE)
                                                               ? base_mip : 0u;
                                        if (vl.mip_views_hi[m] != VK_NULL_HANDLE) {
                                            if (__atomic_load_n(&self->vol_pool_[vs].last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                                __atomic_store_n(&self->vol_pool_[vs].last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                            }
                                            res_tex = &vl.mip_tex_hi[m];
                                            res_vol = static_cast<int16_t>(vs);
                                            res_tkind = 3u;
                                            res_tmip = static_cast<uint8_t>(m);
                                            img_touches.push_back({static_cast<uint16_t>(vs), 3u, 1u, res_tmip, 0u});
                                            img_matched = true;
                                            break;
                                        }
                                    }
                                }
                                if (!img_matched && best_vs != UINT32_MAX) {
                                    auto& vl = self->vol_pool_[best_vs];
                                    if (tex_type == 2u && cs_block_linear &&
                                        (vl.z_block_depth == 0u || vl.z_slab_stride == 0ull)) {
                                        img_defer = true;
                                    } else if (b.type == 3u) {
                                        const uint32_t m = (base_mip < vl.mip_levels && base_mip < 8u &&
                                                            vl.mip_views[base_mip] != VK_NULL_HANDLE)
                                                               ? base_mip : 0u;
                                        const VkFormat v_unorm = tegra::SrgbToUnormAlias(vl.format);
                                        if (v_unorm != VK_FORMAT_UNDEFINED && v_unorm != vl.format && vl.supports_storage) {
                                            const CachedTexture* st_tex = self->GetVolSwizzledView(
                                                vl,
                                                (vl.mip_views[m] != VK_NULL_HANDLE) ? SurfaceViewVariant::VolMip
                                                                                    : SurfaceViewVariant::Default,
                                                m, false, 0u, tic_fmt, /*allow_create=*/false, v_unorm,
                                                0u, 0u, /*for_storage=*/true);
                                            if (st_tex == nullptr) {
                                                img_defer = true;
                                            } else {
                                                res_tex = st_tex;
                                            }
                                        } else if (!vl.supports_storage) {
                                            res_tex = self->fallback_tex_;
                                        } else {
                                            res_tex = (vl.mip_views[m] != VK_NULL_HANDLE)
                                                          ? &vl.mip_tex[m] : &vl.tex;
                                        }
                                        if (!img_defer) {
                                            if (__atomic_load_n(&vl.last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                                __atomic_store_n(&vl.last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                            }
                                            res_vol = static_cast<int16_t>(best_vs);
                                            res_tkind = 1u;
                                            res_tmip = static_cast<uint8_t>(m);
                                            img_touches.push_back({static_cast<uint16_t>(best_vs), 1u, is_wr_u8,
                                                                   res_tmip, 0u});
                                            img_matched = true;
                                        }
                                    } else {
                                        const bool single_mip_2d =
                                            (tex_type == 1u || tex_type == 7u) && vl.mip_levels > 1u &&
                                            base_mip == cs_max_lod && base_mip < vl.mip_levels &&
                                            base_mip < 8u && vl.mip_views[base_mip] != VK_NULL_HANDLE;
                                        const SurfaceViewVariant vv =
                                            single_mip_2d
                                                ? SurfaceViewVariant::VolMip
                                                : ((tex_type == 8u && vl.cube_array_view != VK_NULL_HANDLE)
                                                       ? SurfaceViewVariant::CubeArray
                                                       : ((tex_type == 3u && vl.cube_view != VK_NULL_HANDLE)
                                                              ? SurfaceViewVariant::Cube
                                                              : SurfaceViewVariant::Default));
                                        const uint32_t vmip = single_mip_2d ? base_mip : 0u;
                                        uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                                        DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                                        const CachedTexture* vtex = self->GetVolSwizzledView(
                                            vl, vv, vmip, false, cs_swizzle_bits, tic_fmt, /*allow_create=*/false,
                                            want_cs_vk, tic_base_mip, tic_mip_count);
                                        if (vtex == nullptr) {
                                            img_defer = true;
                                        } else {
                                            if (__atomic_load_n(&vl.last_used_frame, __ATOMIC_RELAXED) != cx->cur_cs_seq) {
                                                __atomic_store_n(&vl.last_used_frame, cx->cur_cs_seq, __ATOMIC_RELAXED);
                                            }
                                            res_tex = vtex;
                                            res_vol = static_cast<int16_t>(best_vs);
                                            img_matched = true;
                                            cacheable_tic = true;
                                        }
                                    }
                                }
                            }
                            // Defer single-slice 2D-Array subslice candidates to serial
                            if (!img_matched && !img_defer && (tex_type == 5u || tex_type == 1u) &&
                                depth == 1u && self->vol_pool_active_ > 0u) {
                                for (uint32_t vs = 0u; vs < self->vol_pool_active_; ++vs) {
                                    const auto& vl = self->vol_pool_[vs];
                                    if (vl.image == VK_NULL_HANDLE || vl.tex_type != 5u ||
                                        vl.array_layers < 2u || vl.layer_stride == 0ull) continue;
                                    if (vl.width != width || vl.height != height || vl.format != want_storage_fmt) continue;
                                    if (tex_gva < vl.gpu_va) continue;
                                    const uint64_t rel = tex_gva - vl.gpu_va;
                                    if (rel < static_cast<uint64_t>(vl.array_layers) * vl.layer_stride &&
                                        (rel % vl.layer_stride) == 0ull && base_mip < vl.mip_levels) {
                                        img_defer = true;
                                        break;
                                    }
                                }
                            }
                            // Defer cubemap RT-to-Vol promotion candidates to serial
                            if (!img_matched && !img_defer && b.type == 2u && (tex_type == 3u || tex_type == 8u) &&
                                width == height && width >= 16u && width <= 512u && depth >= 1u && depth <= 4u &&
                                self->HasCubePromoCandidate(tex_gva, width, height, depth, tex_type, tic, want_cs_vk, tic_fmt)) {
                                img_defer = true;
                            }
                            // Defer cold vol_pool_ allocation on b.type == 3u to serial
                            if (!img_matched && !img_defer && b.type == 3u &&
                                ((tex_type != 1u && tex_type != 7u) || is_2d_mip_vol)) {
                                img_defer = true;
                            }
                        }

                        if (!img_matched && !img_defer && b.type == 3u && tex_type != 1u && tex_type != 7u) {
                            c.bound_sampler[bi] = par_sampler;
                            mark_res(bi_u8);
                            continue;
                        }

                        // 3) image_registry_ lookup (RT / Depth)
                        if (!img_matched && !img_defer) {
                            SurfaceQuery sq{};
                            sq.gpu_va = tex_gva;
                            sq.width = width;
                            sq.height = height;
                            sq.depth = depth;
                            sq.tex_type = tex_type;
                            sq.tic_fmt = tic_fmt;
                            sq.want_vk_fmt = want_cs_vk;
                            sq.srgb = cs_srgb;
                            sq.for_storage = (b.type == 3u);
                            sq.skip_vol = true;
                            SurfaceMatch sm = self->image_registry_.Find(sq);
                            if (!sm.matched && self->image_registry_.HasAnyCpuVa()) {
                                uint64_t tcg = 0ull;
                                const uint64_t tcva = cx->translate_span_ts(tex_gva, &tcg, widx, cx->user);
                                if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                                    sm = self->image_registry_.FindByCpuVa(tcva, sq);
                                }
                            }
                            if (sm.matched && (b.type != 3u || sm.kind == SurfaceKind::Rt)) {
                                if (b.type == 3u && sm.kind == SurfaceKind::Rt && sm.slot < self->rt_pool_active_) {
                                    const auto& rts = self->rt_pool_[sm.slot];
                                    const uint32_t bpp = VkFormatTexelBpp(rts.vk_fmt);
                                    const uint32_t align_px = (height == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : 16u;
                                    const uint32_t w_gob = ((width + align_px - 1u) / align_px) * align_px;
                                    const bool need_1d_shrink =
                                        (height == 1u && width >= 1u && width < rts.width && rts.height == 1u && rts.width <= w_gob);
                                    bool need_lin_pitch = false;
                                    if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                                        const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                                        const uint32_t min_row = rts.width * bpp;
                                        if (lin_pitch >= min_row && min_row > 0u && rts.linear_pitch != lin_pitch) {
                                            need_lin_pitch = true;
                                        }
                                    }
                                    const bool cs_img_ro = b.is_read && !b.is_written;
                                    const bool need_ro_seed =
                                        (cs_img_ro && rts.cpu_seeded_storage &&
                                         (rts.cpu_seed_dirty || rts.cpu_seed_frame != cx->cur_cs_seq));
                                    if (need_1d_shrink || need_lin_pitch || need_ro_seed) {
                                        img_defer = true;
                                    } else {
                                        const CachedTexture* reg_tex = self->ResolveRegistryMatch(sm, cx->cur_cs_seq);
                                        if (reg_tex != nullptr) {
                                            res_tex = reg_tex;
                                            res_rt = static_cast<int16_t>(sm.slot);
                                            if (is_wr_u8) {
                                                res_tkind = 0u;
                                                img_touches.push_back({sm.slot, 0u, 1u, 0u, 0u});
                                            }
                                            cacheable_tic = !rts.cpu_seeded_storage;
                                            img_matched = true;
                                        } else {
                                            img_defer = true;
                                        }
                                    }
                                } else if (b.type == 2u) {
                                    const bool is_cpu_seeded_rt =
                                        (sm.kind == SurfaceKind::Rt && sm.slot < self->rt_pool_active_ &&
                                         self->rt_pool_[sm.slot].cpu_seeded_storage);
                                    const bool need_sampled_seed =
                                        is_cpu_seeded_rt &&
                                        (self->rt_pool_[sm.slot].cpu_seed_dirty ||
                                         self->rt_pool_[sm.slot].cpu_seed_frame != cx->cur_cs_seq);
                                    const bool is_rt_subcrop =
                                        (sm.kind == SurfaceKind::Rt && sm.slot < kMaxRtSlots &&
                                         (tex_type == 1u || tex_type == 7u) && width >= 16u && height >= 16u &&
                                         width <= self->rt_pool_[sm.slot].width &&
                                         height <= self->rt_pool_[sm.slot].height &&
                                         (width < self->rt_pool_[sm.slot].width ||
                                          height < self->rt_pool_[sm.slot].height));
                                    if (is_rt_subcrop || need_sampled_seed) {
                                        img_defer = true;
                                    } else {
                                        const uint32_t cs_reg_ct = (sm.kind == SurfaceKind::Depth)
                                                                       ? tegra::TicSampledCompType(tic[0]) : comp_type;
                                        uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                                        DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                                        const CachedTexture* reg_tex = self->ResolveRegistryMatchSwizzled(
                                            sm, cs_swizzle_bits, tic_fmt, cs_reg_ct, cx->cur_cs_seq,
                                            /*allow_create=*/false, b.tex_type == 3u, UINT32_MAX, want_cs_vk,
                                            tic_base_mip, tic_mip_count);
                                        if (reg_tex != nullptr) {
                                            res_tex = reg_tex;
                                            if (sm.kind == SurfaceKind::Rt) res_rt = static_cast<int16_t>(sm.slot);
                                            else if (sm.kind == SurfaceKind::Vol) res_vol = static_cast<int16_t>(sm.slot);
                                            cacheable_tic = !is_cpu_seeded_rt;
                                            img_matched = true;
                                        } else {
                                            img_defer = true;
                                        }
                                    }
                                }
                            }
                            if (!img_matched && !img_defer && b.type == 3u) {
                                img_defer = true;
                            }
                        }

                        // 4) tex_cache_.Find read-only hit for b.type == 2u
                        if (!img_matched && !img_defer && b.type == 2u) {
                            if (!self->gpu_written_ssbo_indices_.empty() &&
                                self->OverlapsAllGwRanges(tex_gva, 4096ull)) {
                                img_defer = true;
                            } else if (self->HasGpuBakedBcCandidate(tex_gva, width, height, tic_fmt, tex_type)) {
                                img_defer = true;
                            } else if (tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u &&
                                       cs_block_linear && width >= 64u && width <= 2048u &&
                                       height >= 64u && height <= 2048u) {
                                img_defer = true;
                            } else {
                                const uint32_t min_mip = base_mip;
                                const uint32_t res_max_mip = cs_max_lod;
                                const bool maxwell_gob =
                                    (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) &&
                                    !self->IsNativeOrderRange(tex_gva, 1u);
                                const uint64_t vkey =
                                    (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                    ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                    ((cs_srgb ? 1ull : 0ull) << 10) |
                                    ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                    ((static_cast<uint64_t>(cs_swizzle_bits) & 0xFFFull) << 16) |
                                    ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                    ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                    ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                    ((maxwell_gob ? 1ull : 0ull) << 52);
                                const CachedTexture* cached = self->tex_cache_.Find(tex_gva, width, height, vkey);
                                if (cached == nullptr || cached->view == VK_NULL_HANDLE ||
                                    cached->track_cpu_dirty ||
                                    __atomic_load_n(&cached->cpu_dirty_pending, __ATOMIC_RELAXED) != 0u) {
                                    img_defer = true;
                                } else if ((cached->sparse_idx >= 0 || cached->sparse_vol_idx >= 0) &&
                                           self->tex_cache_.NeedsSparseRefresh(cached)) {
                                    img_defer = true;
                                } else if (b.tex_type == 3u && cached->view_is_2d &&
                                           cached->view_2d_array == VK_NULL_HANDLE) {
                                    img_defer = true;
                                } else {
                                    bool dirty_ok = true;
                                    if (cached->sparse_idx < 0 && cached->sparse_vol_idx < 0 &&
                                        cached->has_content_hash && cached->created_frame != cx->cur_tex_f) {
                                        const uint32_t ldc =
                                            __atomic_load_n(&cached->last_dirty_check_frame, __ATOMIC_RELAXED);
                                        if (ldc == UINT32_MAX || ldc + 1u < cx->cur_tex_f) {
                                            const uint32_t since_f = (ldc != UINT32_MAX) ? ldc : cached->created_frame;
                                            if (cx->has_dp && cx->use_dirty_ring &&
                                                cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20) &&
                                                !self->WasGvaRangeDirtySinceWorker(
                                                    tex_gva, cached->hash_bytes, since_f,
                                                    cx->translate_span_ts, widx, cx->user)) {
                                                __atomic_store_n(&cached->last_dirty_check_frame, cx->cur_tex_f,
                                                                 __ATOMIC_RELAXED);
                                            } else {
                                                dirty_ok = false;
                                            }
                                        } else if (cx->has_dp && cached->hash_bytes > 0u &&
                                                   cached->hash_bytes <= 32u * 1024u * 1024u) {
                                            uint64_t c_contig = 0ull;
                                            const uint64_t c_cpu = cx->translate_span_ts(tex_gva, &c_contig, widx, cx->user);
                                            if (c_cpu >= 0x100000ull && c_cpu < 0x4000000000ull &&
                                                self->IsDirtyPageRange(
                                                    c_cpu,
                                                    (c_contig > 0ull && c_contig < cached->hash_bytes)
                                                        ? c_contig
                                                        : static_cast<uint64_t>(cached->hash_bytes))) {
                                                if (!self->tex_cache_.CheckDemotedDirtyFast(
                                                        cached, cx->cur_tex_f, cx->fastmem_base, cx->tlb_ep)) {
                                                    dirty_ok = false;
                                                }
                                            }
                                        }
                                    }
                                    if (!dirty_ok || !apply_par_min_lod_clamp(cached, &par_sampler)) {
                                        img_defer = true;
                                    } else {
                                        res_tex = cached;
                                        cacheable_tic = true;
                                        img_matched = true;
                                    }
                                }
                            }
                        }

                        if (img_matched && !img_defer && res_tex != nullptr) {
                            if (b.type == 2u && !apply_par_min_lod_clamp(res_tex, &par_sampler)) {
                                all_done = false;
                                continue;
                            }
                            c.bound_tex[bi] = res_tex;
                            c.bound_sampler[bi] = par_sampler;
                            c.bound_rt_slot[bi] = res_rt;
                            c.bound_vol_slot[bi] = res_vol;
                            if (cacheable_tic) {
                                w_tic[cs_tslot] = {w_tic_pool_key, cs_tic_key, res_tex, res_rt, res_vol,
                                                   res_tkind, res_tmip, res_tface};
                            }
                            any_par_img = true;
                            mark_res(bi_u8);
                        } else {
                            all_done = false;
                        }
                        continue;
                    }
                    if (b.type != 1u || shader::IsHandleProgramSsboBinding(b) ||
                        shader::IsBdaBufferTableBinding(b) ||
                        shader::IsBdaSpanTableBinding(b) ||
                        (!is_fixed_va && b.cbuf_index >= 8u)) {
                        all_done = false;
                        continue;
                    }
                    const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                    const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                    const bool has_indirect = shader::IsIndirectSsboBinding(b);
                    uint64_t ssbo_gva = 0ull, ssbo_sz_raw = 0ull;
                    if (is_fixed_va) {
                        ssbo_gva = shader::FixedGpuVaOf(b);
                    } else if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                        ssbo_gva = c.guest_cbuf_va[b.cbuf_index];
                        ssbo_sz_raw = c.cbuf_size[b.cbuf_index];
                    } else if (c.cbuf_gpu_va[b.cbuf_index] >= cx->ring_base && c.cbuf_gpu_va[b.cbuf_index] < cx->ring_end &&
                        b.cbuf_offset + 8u <= c.cbuf_size[b.cbuf_index] &&
                        (c.cbuf_gpu_va[b.cbuf_index] - cx->ring_base) + b.cbuf_offset + 8u <= cx->ubo_cap) {
                        const uint64_t roff = c.cbuf_gpu_va[b.cbuf_index] - cx->ring_base;
                        std::memcpy(&ssbo_gva, cx->ring_cpu + roff + b.cbuf_offset, 8);
                        if (!is_bindless_cbuf && b.cbuf_offset + 16u <= c.cbuf_size[b.cbuf_index] &&
                            roff + b.cbuf_offset + 16u <= cx->ubo_cap) {
                            std::memcpy(&ssbo_sz_raw, cx->ring_cpu + roff + b.cbuf_offset + 8u, 8);
                        }
                    } else if (c.guest_cbuf_va[b.cbuf_index] != 0ull) {
                        const uint64_t gva = c.guest_cbuf_va[b.cbuf_index];
                        if (cb_tr_gva[b.cbuf_index] != gva) {
                            cb_tr_gva[b.cbuf_index] = gva;
                            cb_tr_contig[b.cbuf_index] = 0ull;
                            cb_tr_cpu[b.cbuf_index] = cx->translate_span_ts(gva, &cb_tr_contig[b.cbuf_index], widx, cx->user);
                        }
                        const uint64_t need_bytes = is_bindless_cbuf ? 8ull : 16ull;
                        if (cb_tr_cpu[b.cbuf_index] >= 0x100000ull && cb_tr_cpu[b.cbuf_index] < 0x4000000000ull &&
                            static_cast<uint64_t>(b.cbuf_offset) + need_bytes <= cb_tr_contig[b.cbuf_index]) {
                            std::memcpy(&ssbo_gva, cx->fastmem_base + cb_tr_cpu[b.cbuf_index] + b.cbuf_offset, 8);
                            if (!is_bindless_cbuf) {
                                std::memcpy(&ssbo_sz_raw, cx->fastmem_base + cb_tr_cpu[b.cbuf_index] + b.cbuf_offset + 8u, 8);
                            }
                        } else {
                            uint64_t cg0 = 0ull;
                            const uint64_t cb_cpu = cx->translate_span_ts(gva + b.cbuf_offset, &cg0, widx, cx->user);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull && cg0 >= need_bytes) {
                                std::memcpy(&ssbo_gva, cx->fastmem_base + cb_cpu, 8);
                                if (!is_bindless_cbuf) {
                                    std::memcpy(&ssbo_sz_raw, cx->fastmem_base + cb_cpu + 8u, 8);
                                }
                            } else {
                                all_done = false;
                                continue;
                            }
                        }
                    }
                    if (is_bindless_cbuf && !(is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset)) {
                        shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
                    }
                    ssbo_gva &= 0xFFFFFFFFFFull;
                    if (is_bindless_table) {
                        uint64_t hb = 0ull;
                        uint32_t hsz = 0u;
                        if (cx->self->ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, cx->fastmem_base,
                                                                   nullptr, nullptr, cx->translate_span_ts,
                                                                   widx, cx->user, &hb, &hsz)) {
                            ssbo_gva = hb;
                            ssbo_sz_raw = hsz;
                            for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                                const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                                if (tb.cbuf_index == b.cbuf_index && tb.cbuf_offset == b.cbuf_offset &&
                                    (ci * 2u + k) < cx->self->comp_bindless_table_bases_.size()) {
                                    cx->self->comp_bindless_table_bases_[ci * 2u + k] = hb;
                                }
                            }
                        } else {
                            ssbo_gva = 0ull;
                            ssbo_sz_raw = 0ull;
                        }
                    } else if (ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                        const uint64_t ind_gva = is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset);
                        const uint64_t ind_pg = ind_gva & ~0xFFFull;
                        const uint32_t ind_poff = static_cast<uint32_t>(ind_gva & 0xFFFu);
                        uint64_t h_cpu = 0ull;
                        if (ind_pg == last_ind_pg && ind_poff <= 0xFF8u) {
                            h_cpu = last_ind_cpu + ind_poff;
                        } else {
                            uint64_t icg = 0ull;
                            h_cpu = cx->translate_span_ts(ind_gva, &icg, widx, cx->user);
                            if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull &&
                                ind_poff <= 0xFF8u && icg >= 8ull) {
                                last_ind_pg = ind_pg;
                                last_ind_cpu = h_cpu - ind_poff;
                            } else if (icg < 8ull) {
                                h_cpu = 0ull;
                            }
                        }
                        uint64_t ind_val = 0ull;
                        if (h_cpu >= 0x100000ull && h_cpu <= 0x4000000000ull - 8ull) {
                            std::memcpy(&ind_val, cx->fastmem_base + h_cpu, 8);
                            ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                            ssbo_sz_raw = 0ull;
                        } else if (ReadGuestBytesSpan(cx->fastmem_base, ind_gva, &ind_val, 8u,
                                                      [&](uint64_t g, uint64_t* cg) {
                                                          return cx->translate_span_ts(g, cg, widx, cx->user);
                                                      })) {
                            ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                            ssbo_sz_raw = 0ull;
                        } else {
                            ssbo_gva = 0ull;
                        }
                    }
                    ssbo_gva &= ~15ull;
                    if (ssbo_gva < 0x100000ull) {
                        mark_res(bi_u8);
                        continue;
                    }
                    const uint32_t min_ir_ext = (!has_indirect && !is_fixed_va && !is_bindless_cbuf) ? b.sec_shift_left : 0u;
                    const bool sz_smaller_than_ir = (min_ir_ext != 0u && ssbo_sz_raw < min_ir_ext);
                    const bool is_bare_cs = (is_fixed_va && !is_fixed_indirect) || (!has_indirect && !is_fixed_indirect && !is_bindless_cbuf && (b.is_bare_pointer || sz_smaller_than_ir));
                    const bool is_scalar_wr =
                        (b.is_written && c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u &&
                         c.grid[2] == 1u && c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                    const uint32_t bare_cap = (is_fixed_va && !is_fixed_indirect) ? (256u * 1024u) : (is_scalar_wr ? (64u * 1024u) : (32u * 1024u * 1024u));
                    const bool has_valid_sz_word =
                        (!has_indirect && !is_fixed_va && (ssbo_sz_raw >> 32) == 0ull &&
                         ((!is_bare_cs && ssbo_sz_raw >= 4ull && (ssbo_sz_raw & 3ull) == 0ull) ||
                          (is_bare_cs && ssbo_sz_raw >= 16ull)) &&
                         ssbo_sz_raw <= 256ull * 1024u * 1024u);
                    const bool bare_has_nvn_size =
                        (is_bare_cs && has_valid_sz_word && ssbo_sz_raw >= 0x10000ull &&
                         (ssbo_sz_raw & 0xFFFu) == 0ull && !b.has_adj_cbuf_binding);
                    const uint32_t explicit_sz =
                        (has_valid_sz_word && (!is_bare_cs || bare_has_nvn_size ||
                                               (!b.is_written && ssbo_sz_raw > bare_cap)))
                            ? static_cast<uint32_t>(ssbo_sz_raw > (64u * 1024u * 1024u) ? (64u * 1024u * 1024u)
                                                                                        : ssbo_sz_raw)
                            : 0u;
                    const uint32_t wset = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull) >> 55) & (kWSets - 1u));
                    const uint8_t need_wr = b.is_written ? 1u : 0u;
                    bool hit_w = false;
                    for (uint32_t way = 0u; way < 2u; ++way) {
                        auto& ws = w_ssbo[wset][way];
                        const uint32_t w_req_sz = (explicit_sz != 0u) ? explicit_sz : 65536u;
                        const uint32_t ws_valid_sz = ws.is_gw ? ws.hsz :
                            (ws.explicit_sz != 0u ? ws.explicit_sz : 65536u);
                        if (ws.gva == ssbo_gva && ws_valid_sz >= w_req_sz && ws.wr >= need_wr) {
                            c.bound_ssbo_va[bi] = ws.hva;
                            c.bound_ssbo_sz[bi] = ws.hsz;
                            if (ws.is_gw && ws.entry_idx >= 0) {
                                const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                          !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                const uint64_t g0 = self->ssbo_entries_[static_cast<size_t>(ws.entry_idx)].guest_va;
                                const uint32_t eend = (trusted_exp && ssbo_gva >= g0)
                                    ? static_cast<uint32_t>(std::min<uint64_t>(
                                          (ssbo_gva - g0) + explicit_sz,
                                          self->ssbo_entries_[static_cast<size_t>(ws.entry_idx)].size))
                                    : 0u;
                                const uint8_t unb = trusted_exp ? 0u : 1u;
                                if (ws.touch_pos >= 0 && static_cast<size_t>(ws.touch_pos) < touches.size()) {
                                    auto& pt = touches[static_cast<size_t>(ws.touch_pos)];
                                    if (b.is_written) {
                                        if (ci < pt.first_ci) pt.first_ci = ci;
                                        if (ci > pt.ci) pt.ci = ci;
                                        pt.is_written = 1u;
                                    }
                                    if (eend > pt.explicit_end) pt.explicit_end = eend;
                                    pt.has_unbounded |= unb;
                                } else {
                                    ws.touch_pos = static_cast<int32_t>(touches.size());
                                    touches.push_back({static_cast<uint32_t>(ws.entry_idx), ci,
                                                       b.is_written ? ci : UINT32_MAX, eend,
                                                       static_cast<uint8_t>(b.is_written ? 1u : 0u), 1u, unb});
                                }
                            } else {
                                // Record every non-GW worker cache hit so post-serial GW creation/promotion
                                // re-binds all subsequent dispatches instead of leaving stale ubo_ring_/RO copies.
                                const uint32_t e_exp = (explicit_sz != 0u) ? explicit_sz : ws.explicit_sz;
                                ephems.push_back({ci, static_cast<uint16_t>(bi), ws.hsz, e_exp, ssbo_gva});
                            }
                            hit_w = true;
                            break;
                        }
                    }
                    if (hit_w) {
                        mark_res(bi_u8);
                        continue;
                    }
                    bool found_persistent = false;
                    bool resolved_this = false;
                    uint64_t gw_next_gva = 0ull;
                    bool gw_point_bloom_miss = false;
                    const uint32_t min_req = (explicit_sz != 0u) ? explicit_sz : 65536u;
                    if (cx->defer_gw_sync && !self->all_gw_ranges_.empty()) {
                        if (ssbo_gva >= self->all_gw_max_e_) {
                            gw_next_gva = UINT64_MAX;
                        } else if (ssbo_gva < self->all_gw_min_g_) {
                            gw_next_gva = self->all_gw_min_g_;
                        } else if (!self->AllGwBloomMayContainPoint(ssbo_gva)) {
                            gw_point_bloom_miss = true;
                        } else {
                            size_t lo = 0u, hi = self->all_gw_ranges_.size();
                            while (lo < hi) {
                                const size_t mid = (lo + hi) >> 1;
                                if (self->all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                else hi = mid;
                            }
                            size_t ri = lo;
                            size_t best_ri = SIZE_MAX;
                            uint64_t best_span = UINT64_MAX;
                            bool best_exact = false;
                            for (; ri < self->all_gw_ranges_.size(); ++ri) {
                                const auto& r = self->all_gw_ranges_[ri];
                                if (r.gva > ssbo_gva) break;
                                if (ssbo_gva < r.end && r.entry_idx < self->ssbo_entries_.size()) {
                                    const auto& ge = self->ssbo_entries_[r.entry_idx];
                                    if (!ge.gpu_written || ge.host_va[0] == 0ull) continue;
                                    found_persistent = true;
                                    const uint64_t off = ssbo_gva - r.gva;
                                    const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                    const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                         ge.probed_compute_span;
                                    const uint32_t shadow_req =
                                        (explicit_sz == 0u && b.is_written && ge.UsesLargeShadow() &&
                                         ge.size <= kLargeShadowFullRangeMaxBytes)
                                            ? ((avail < kLargeShadowFullRangeMaxBytes) ? avail : kLargeShadowFullRangeMaxBytes)
                                            : min_req;
                                    const uint32_t chk_sz = (shadow_req <= kLargeShadowFullRangeMaxBytes)
                                                                ? ((shadow_req < avail) ? shadow_req : avail)
                                                                : (is_bare_cs ? ((65536u < avail) ? 65536u : avail) : 4u);
                                    const bool large_ok = !ge.UsesLargeShadow() ||
                                        (ge.large_shadow != nullptr && ge.large_shadow->HasRange(off, chk_sz, ge.size));
                                    if (bare_ok && large_ok &&
                                        (avail >= min_req || (explicit_sz == 0u && off < 4096u && avail >= 256u))) {
                                        const uint64_t span = r.end - r.gva;
                                        const bool exact = (r.gva == ssbo_gva);
                                        if (best_ri == SIZE_MAX ||
                                            (exact && !best_exact) ||
                                            (exact == best_exact && span < best_span)) {
                                            best_ri = ri;
                                            best_span = span;
                                            best_exact = exact;
                                        }
                                    }
                                }
                            }
                            if (best_ri != SIZE_MAX) {
                                const auto& r = self->all_gw_ranges_[best_ri];
                                const auto& ge = self->ssbo_entries_[r.entry_idx];
                                const uint64_t off = ssbo_gva - r.gva;
                                const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                const uint64_t fhva = r.hva + off;
                                c.bound_ssbo_va[bi] = fhva;
                                c.bound_ssbo_sz[bi] = avail;
                                const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                          !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                const uint32_t eend = trusted_exp
                                    ? static_cast<uint32_t>(std::min<uint64_t>(off + explicit_sz, ge.size))
                                    : 0u;
                                const uint8_t unb = trusted_exp ? 0u : 1u;
                                const int32_t tpos = static_cast<int32_t>(touches.size());
                                touches.push_back({r.entry_idx, ci, need_wr ? ci : UINT32_MAX, eend, need_wr, 1u, unb});
                                w_store(wset, {ssbo_gva, fhva, avail, explicit_sz, static_cast<int32_t>(r.entry_idx), tpos, 1u, 1u});
                                resolved_this = true;
                            }
                            if (!found_persistent) {
                                gw_next_gva = (ri < self->all_gw_ranges_.size()) ? self->all_gw_ranges_[ri].gva : UINT64_MAX;
                            }
                        }
                    } else if (self->gpu_written_ssbo_indices_.empty()) {
                        gw_next_gva = UINT64_MAX;
                    }
                    const uint32_t ro_gw_chk = (min_req > 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : min_req;
                    const bool ro_overlaps_gw = (!resolved_this && !b.is_written &&
                                                 !self->all_gw_ranges_.empty() &&
                                                 self->OverlapsAllGwRanges(ssbo_gva, ro_gw_chk));
                    if (!resolved_this && !b.is_written && !ro_overlaps_gw && !self->ssbo_hash_.empty()) {
                        uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                        hh ^= hh >> 33;
                        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                        for (size_t pr = 0u; pr < 64u; ++pr) {
                            const int32_t idx = self->ssbo_hash_[sl];
                            if (idx < 0) break;
                            const auto& re = self->ssbo_entries_[static_cast<size_t>(idx)];
                            if (re.guest_va == ssbo_gva) {
                                found_persistent = true;
                                const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                     re.probed_compute_span;
                                const bool ro_clean =
                                    (re.last_checked_frame == cx->cur_cs_frame32) ||
                                    (cx->has_dp && cx->tlb_ep != 0ull && re.cached_tlb_epoch == cx->tlb_ep &&
                                     re.cached_cpu_va >= 0x100000ull && re.cached_contig >= re.size &&
                                     !self->IsCpuDirtyPageRange(re.cached_cpu_va, re.size));
                                if (!re.gpu_written && bare_ok && ro_clean && re.size >= min_req) {
                                    const uint32_t ret_s = (re.host_va[re.active_slot] != 0ull) ? re.active_slot : 0u;
                                    const uint64_t fhva = re.host_va[ret_s];
                                    if (fhva != 0ull) {
                                        c.bound_ssbo_va[bi] = fhva;
                                        c.bound_ssbo_sz[bi] = re.size;
                                        const int32_t tpos = static_cast<int32_t>(touches.size());
                                        touches.push_back({static_cast<uint32_t>(idx), ci, UINT32_MAX, 0u, 0u, 0u, 0u});
                                        w_store(wset, {ssbo_gva, fhva, re.size, explicit_sz, idx, tpos, 0u, 0u});
                                        ephems.push_back({ci, static_cast<uint16_t>(bi), re.size, explicit_sz, ssbo_gva});
                                        resolved_this = true;
                                    }
                                }
                                break;
                            }
                            sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                        }
                    }
                    if (!resolved_this && !b.is_written && !ro_overlaps_gw && !found_persistent) {
                        for (const uint32_t ridx : self->large_ro_ssbo_indices_) {
                            const auto& le = self->ssbo_entries_[ridx];
                            if (le.gpu_written || le.size < 4u * 1024u * 1024u) continue;
                            if (ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                                const uint64_t off = ssbo_gva - le.guest_va;
                                const uint32_t avail = static_cast<uint32_t>(le.size - off);
                                if (avail >= min_req) {
                                    found_persistent = true;
                                    const bool ro_clean =
                                        (le.last_checked_frame == cx->cur_cs_frame32) ||
                                        (cx->has_dp && cx->tlb_ep != 0ull && le.cached_tlb_epoch == cx->tlb_ep &&
                                         le.cached_cpu_va >= 0x100000ull && le.cached_contig >= le.size &&
                                         !self->IsCpuDirtyPageRange(le.cached_cpu_va, le.size));
                                    if (ro_clean && (has_indirect || explicit_sz != 0u)) {
                                        const uint32_t ret_s = (le.host_va[le.active_slot] != 0ull) ? le.active_slot : 0u;
                                        const uint64_t fhva = le.host_va[ret_s] + off;
                                        if (fhva != 0ull) {
                                            c.bound_ssbo_va[bi] = fhva;
                                            c.bound_ssbo_sz[bi] = avail;
                                            const int32_t tpos = static_cast<int32_t>(touches.size());
                                            touches.push_back({ridx, ci, UINT32_MAX, 0u, 0u});
                                            w_store(wset, {ssbo_gva, fhva, avail, explicit_sz, static_cast<int32_t>(ridx), tpos, 0u, 0u});
                                            ephems.push_back({ci, static_cast<uint16_t>(bi), avail, explicit_sz, ssbo_gva});
                                            resolved_this = true;
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                    if (!resolved_this && !b.is_written && !found_persistent && !is_bare_cs &&
                        explicit_sz >= 4u && explicit_sz <= 131072u) {
                        const uint32_t alloc_sz = ((explicit_sz < 256u ? 256u : explicit_sz) + 63u) & ~63u;
                        bool ovl_gw = false;
                        if (gw_next_gva != 0ull) {
                            ovl_gw = (ssbo_gva + alloc_sz > gw_next_gva);
                        } else if (gw_point_bloom_miss &&
                                   ((ssbo_gva + alloc_sz - 1ull) >> 16) == (ssbo_gva >> 16)) {
                            ovl_gw = false;
                        } else {
                            ovl_gw = self->OverlapsAllGwRanges(ssbo_gva, alloc_sz);
                        }
                        if (!ovl_gw && !self->OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                            uint64_t first_cg = 0ull;
                            const uint64_t first_cva = cx->translate_span_ts(ssbo_gva, &first_cg, widx, cx->user);
                            if (first_cva >= 0x100000ull && first_cva < 0x4000000000ull && first_cg > 0ull) {
                                void* dcpu = nullptr;
                                uint64_t dhva = 0ull;
                                if (w_alloc_ephem(alloc_sz, &dcpu, &dhva) && dcpu != nullptr) {
                                    auto* dst = static_cast<uint8_t*>(dcpu);
                                    size_t copied = 0u;
                                    while (copied < explicit_sz) {
                                        uint64_t cg = 0ull;
                                        const uint64_t cva = (copied == 0u)
                                                                 ? (cg = first_cg, first_cva)
                                                                 : cx->translate_span_ts(ssbo_gva + copied, &cg, widx, cx->user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0ull) break;
                                        const size_t rem = explicit_sz - copied;
                                        const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                        std::memcpy(dst + copied, cx->fastmem_base + cva, take);
                                        copied += take;
                                    }
                                    if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                    c.bound_ssbo_va[bi] = dhva;
                                    c.bound_ssbo_sz[bi] = alloc_sz;
                                    w_store(wset, {ssbo_gva, dhva, alloc_sz, explicit_sz, -1, -1, 0u, 0u});
                                    ephems.push_back({ci, static_cast<uint16_t>(bi), alloc_sz, explicit_sz, ssbo_gva});
                                    resolved_this = true;
                                }
                            }
                        }
                    }
                    if (resolved_this) {
                        mark_res(bi_u8);
                    } else {
                        all_done = false;
                    }
                }
                self->cs_par_slots_[ci] = {res_lo, res_hi, chosen_pid,
                                           static_cast<uint8_t>(all_done ? 2u : 1u),
                                           static_cast<uint8_t>(any_par_img ? 1u : 0u)};
            }
        },
        &rctx);
    for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
        for (const auto& t : cs_par_touches_[w]) {
            if (t.entry_idx >= ssbo_entries_.size()) continue;
            auto& ge = ssbo_entries_[t.entry_idx];
            ge.last_used_frame = cur_cs_frame32;
            if (t.is_gw) {
                if (ge.frame_explicit_frame != cur_cs_frame32) {
                    ge.frame_explicit_frame = cur_cs_frame32;
                    ge.frame_max_explicit_sz = 0u;
                    ge.frame_had_unbounded = 0u;
                }
                if (t.explicit_end > ge.frame_max_explicit_sz) ge.frame_max_explicit_sz = t.explicit_end;
                if (t.has_unbounded) ge.frame_had_unbounded = 1u;
                if (ge.gw_active_size > 0u &&
                    (t.has_unbounded || t.explicit_end > ge.gw_active_size)) {
                    ge.gw_active_size = 0u;
                    ge.shrink_streak = 0u;
                    all_gw_ranges_dirty_ = true;
                }
                if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                if (t.is_written) {
                    if (t.first_ci != UINT32_MAX && t.first_ci < t.ci) {
                        ApplyComputeWriter(frame, ge, t.entry_idx, t.first_ci);
                    }
                    ApplyComputeWriter(frame, ge, t.entry_idx, t.ci);
                }
            } else {
                ge.last_checked_frame = cur_cs_frame32;
            }
        }
        for (const auto& it : cs_par_img_touches_[w]) {
            if (it.kind == 0u) {
                if (it.slot < rt_pool_active_) {
                    auto& rts = rt_pool_[it.slot];
                    rts.last_used_frame = cur_cs_seq;
                    if (it.is_write) {
                        rts.cpu_seeded_storage = false;
                        rts.cpu_seed_dirty = false;
                    }
                }
            } else if (it.slot < vol_pool_active_) {
                auto& vl = vol_pool_[it.slot];
                vl.last_used_frame = cur_cs_seq;
                if (it.kind == 1u) {
                    if (it.mip < vl.mip_levels && it.mip < 8u) {
                        vl.MarkAllLayersMipWritten(it.mip);
                    }
                    if (it.is_write) vl.last_write_frame = cur_cs_seq;
                } else if (it.kind == 2u) {
                    vl.layer_used_mask |= static_cast<uint16_t>(1u << (it.face < 16u ? it.face : 15u));
                    vl.MarkLayerMipWritten(it.face, it.mip);
                    if (it.is_write) vl.last_write_frame = cur_cs_seq;
                } else if (it.kind == 3u) {
                    if (it.mip < vl.mip_levels && it.mip < 8u) {
                        vl.MarkLayerRangeMipWritten(6u, 6u, it.mip);
                    }
                    vl.last_write_frame = cur_cs_seq;
                }
            }
        }
    }
    if (rctx.cold_pipe_misses.load(std::memory_order_relaxed) >= 2u && precompiled_cs.empty()) {
        for (size_t ci_p = 0u; ci_p < computes.size(); ++ci_p) {
            if (cs_par_slots_[ci_p].mode != 0u) continue;
            const auto& c = computes[ci_p];
            if (c.code_va < 0x100000ull || c.grid[0] == 0u || c.grid[1] == 0u || c.grid[2] == 0u) continue;
            const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                    (static_cast<uint64_t>(c.block[1]) << 16) |
                                    (static_cast<uint64_t>(c.block[2]) << 32);
            uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
            ch ^= ch >> 33; ch *= 0xff51afd7ed558ccdull; ch ^= ch >> 33;
            const size_t cmask = sw2_compute_pipe_hash_.size() - 1u;
            size_t cslot = static_cast<size_t>(ch) & cmask;
            bool cached = false;
            for (size_t pr = 0u; pr < sw2_compute_pipe_hash_.size(); ++pr) {
                const int32_t ei = sw2_compute_pipe_hash_[cslot];
                if (ei < 0) break;
                const auto& e = sw2_compute_pipes_[static_cast<size_t>(ei)];
                if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) { cached = true; break; }
                cslot = (cslot + 1u) & cmask;
            }
            if (cached) continue;
            bool dup = false;
            for (const auto& p : precompiled_cs) {
                if (p.code_va == c.code_va && p.wg_key == wg_key && p.shared_mem == c.shared_mem) { dup = true; break; }
            }
            if (dup) continue;
            PrecompiledCs pc{};
            pc.code_va = c.code_va; pc.wg_key = wg_key; pc.shared_mem = c.shared_mem;
            pc.cs_cpu = translate_va(c.code_va, user);
            const uint64_t tic_cpu = (c.tic_pool_va != 0ull) ? translate_va(c.tic_pool_va, user) : 0ull;
            pc.env_ctx.fastmem_base = fastmem_base;
            pc.env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull) ? (fastmem_base + tic_cpu) : nullptr;
            pc.env_ctx.tic_pool_gpu_va = c.tic_pool_va;
            pc.env_ctx.workgroup_size[0] = c.block[0]; pc.env_ctx.workgroup_size[1] = c.block[1]; pc.env_ctx.workgroup_size[2] = c.block[2];
            pc.env_ctx.shared_mem_size = c.shared_mem; pc.env_ctx.local_mem_size = c.local_mem;
            for (uint32_t cb = 0u; cb < 8u; ++cb) {
                if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0u &&
                    (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_cap_cs) {
                    pc.env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                    pc.env_ctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                } else if (c.guest_cbuf_va[cb] != 0ull) {
                    const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                    if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                        pc.env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                        pc.env_ctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0u) ? c.cbuf_size[cb] : 0x10000u;
                    }
                }
            }
            pc.env_ctx.is_proprietary_driver = (c.qmd_major < 3u);
            pc.env_ctx.is_maxwell_sass = c.is_maxwell_sass;
            if (c.is_maxwell_sass && c.tex_cb_slot < 18u) { pc.env_ctx.tex_cb_slot = c.tex_cb_slot; pc.env_ctx.has_tex_cb_slot = true; }
            precompiled_cs.push_back(std::move(pc));
        }
        if (precompiled_cs.size() >= 2u) {
            struct CsParCtx2 {
                const uint8_t* fastmem_base;
                TranslateSpanWorkerFn translate_span_ts;
                void* user;
                PrecompiledCs* items;
                uint32_t count;
                std::atomic<uint32_t> next{0u};
            } pctx2{fastmem_base, translate_span_ts, user, precompiled_cs.data(),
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
            sched::ScopedBlockingCompile pre_cs2_compile_guard(&sched::g_deadline_budget);
            RunParallelExact(
                pctx2.count, max_w,
                [](uint32_t, uint32_t, uint32_t wid, void* u) {
                    auto* ctx = static_cast<CsParCtx2*>(u);
                    struct LocalTrans { TranslateSpanWorkerFn fn; void* user; uint32_t wid; } lt{ctx->translate_span_ts, ctx->user, wid};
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
                &pctx2);
        } else {
            precompiled_cs.clear();
        }
    }
    if (prof_comp) {
        pc_par_ns = TexProfNowNs() - t_par0;
        for (const auto& ps : cs_par_slots_) {
            if (ps.mode == 2u) ++pn_par_full;
            else if (ps.mode == 1u) ++pn_par_part;
        }
    }
}

} // namespace mariachii::gpu
