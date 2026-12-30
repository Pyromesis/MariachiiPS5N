// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_resolve_internal.h"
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
    auto ensure_cb = [&]() {
        if (cb_open) return;
        ctx_->BeginOneShot(upload_pool_, upload_cb_);
        cb_open = true;
    };
    auto flush_cb = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &upload_cb_;
        ctx_->LockQueue();
        const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
        ctx_->WaitFence(fence_);
        cb_open = false;
        tex_cache_.ResetStagingForSlot(cur_slot_);
    };

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            const auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) {
                return e.probed_compute_span ? e.size : 0u;
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            const auto& e = ssbo_entries_[ridx];
            if (!e.gpu_written && e.size >= 4u * 1024u * 1024u &&
                gva >= e.guest_va && gva < e.guest_va + e.size) {
                return static_cast<uint32_t>((e.guest_va + e.size) - gva);
            }
        }
        return 0u;
    };
    auto mark_probed_ssbo = [&](uint64_t gva) {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };
    uint64_t last_cs_tic_va = 0, last_cs_tic_cpu = 0, last_cs_tic_contig = 0;
    uint64_t last_cs_tsc_va = 0, last_cs_tsc_cpu = 0, last_cs_tsc_contig = 0;
    const uint64_t ring_base = ubo_ring_.GpuBase();
    const uint64_t ring_end = ring_base + ubo_ring_.Capacity();
    const uint8_t* ring_cpu = ubo_ring_.MappedBase();
    uint32_t last_cs_pid = 0;
    const shader::CompiledPipeline* last_cs_cp = nullptr;
    struct CsTscSlot { uint64_t pool_va; uint32_t idx; uint32_t epoch; uint64_t sampler; };
    // A pooled reader can expose more host bytes than the range checked for writers.
    struct CsSsboSlot {
        uint64_t gva, hva;
        uint32_t hsz, epoch, pool_epoch, gw_add_epoch, entry_gen;
        uint8_t wr;
        int32_t entry_idx;
        uint32_t checked_sz;
    };
    struct CsTicSlot { uint64_t pool_va; uint32_t idx; uint32_t epoch; const CachedTexture* tex; int16_t rt_slot; int16_t vol_slot; };
    static CsTscSlot s_cs_tsc[1024];
    static constexpr uint32_t kCsSsboSets = 4096u;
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
    auto store_cs_ssbo = [&](uint32_t set, CsSsboSlot val) {
        // Cache the intersection once. A subview of a pooled reader can
        // expose more bytes than were checked for overlapping writers.
        val.checked_sz = val.wr ? val.hsz : std::min(val.checked_sz, val.hsz);
        if (s_cs_ssbo[set][0].gva == val.gva || s_cs_ssbo[set][0].epoch != s_cs_epoch) {
            s_cs_ssbo[set][0] = val;
        } else if (s_cs_ssbo[set][1].gva == val.gva || s_cs_ssbo[set][1].epoch != s_cs_epoch) {
            s_cs_ssbo[set][1] = val;
        } else {
            const uint32_t way = s_cs_ssbo_rr[set] & 1u;
            s_cs_ssbo_rr[set] = static_cast<uint8_t>(way ^ 1u);
            s_cs_ssbo[set][way] = val;
        }
    };
    if (++s_cs_tic_epoch == 0u) {
        std::memset(s_cs_tic, 0, sizeof(s_cs_tic));
        s_cs_tic_epoch = 1u;
    }

    struct CsSpanProbeSlot {
        uint64_t gva;
        uint64_t tlb_ep;
        const uint8_t* fastmem;
        uint64_t total_c;
        uint8_t is_wr;
    };
    static constexpr uint32_t kCsSpanProbeSlots = 4096u;
    static CsSpanProbeSlot s_cs_span_probe[kCsSpanProbeSlots];
    const uint64_t cs_tlb_ep = cur_tlb_epoch_;
    auto probe_cs_span_cached = [&](uint64_t base_gva, uint64_t max_probe, bool is_wr) -> uint64_t {
        const uint32_t slot = static_cast<uint32_t>((((base_gva >> 6) * 0x9e3779b97f4a7c15ull) >> 52) & (kCsSpanProbeSlots - 1u));
        if (cs_tlb_ep != 0ull) {
            const auto& sp = s_cs_span_probe[slot];
            if (sp.gva == base_gva && sp.tlb_ep == cs_tlb_ep && sp.fastmem == fastmem_base &&
                sp.is_wr == (is_wr ? 1u : 0u)) {
                return sp.total_c;
            }
        }
        ++storage_timing_.probes;
        uint64_t total_c = 0;
        while (total_c < max_probe) {
            ++storage_timing_.probe_spans;
            uint64_t cg = 0;
            const uint64_t cva = translate_span(base_gva + total_c, &cg, user);
            if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
            total_c += cg;
        }
        if (cs_tlb_ep != 0ull) {
            s_cs_span_probe[slot] = {base_gva, cs_tlb_ep, fastmem_base, total_c, static_cast<uint8_t>(is_wr ? 1u : 0u)};
        }
        return total_c;
    };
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
    auto apply_cs_meta = [&](PersistentSsboEntry& ge, uint32_t gidx, uint32_t cs_idx) {
        const uint32_t cs_write_pass = (cs_idx < computes.size()) ? computes[cs_idx].before_pass_index : 0u;
        MarkGwWrittenThisFrame(gidx, cur_cs_frame32, cs_write_pass);
        if (cs_idx < ge.first_gpu_write_cs_idx) ge.first_gpu_write_cs_idx = cs_idx;
        if (ge.last_gpu_write_cs_idx == UINT32_MAX || cs_idx > ge.last_gpu_write_cs_idx) {
            ge.last_gpu_write_cs_idx = cs_idx;
        }
        const uint64_t cs_va = (cs_idx < computes.size()) ? computes[cs_idx].code_va : 0ull;
        if (cs_va != 0ull) {
            ge.last_writer_cs_va = cs_va;
            if (!ge.feedback_osc_locked && !ge.UsesLargeShadow() && ge.size <= 16384u &&
                IsFeedbackOscCsVa(cs_va, ge.size)) {
                uint32_t total_writer_entries = 0u;
                for (const uint32_t si : gpu_written_ssbo_indices_) {
                    if (si >= ssbo_entries_.size()) continue;
                    const auto& sib = ssbo_entries_[si];
                    if (sib.gpu_written && sib.host_va[0] != 0 && !sib.UsesLargeShadow() &&
                        sib.size <= 16384u && sib.last_writer_cs_va == cs_va) {
                        ++total_writer_entries;
                    }
                }
                if (total_writer_entries > 16u) {
                    RevokeFeedbackOscCsVa(cs_va, ge.size);
                    uint32_t unlocked = 0u;
                    for (const uint32_t si : gpu_written_ssbo_indices_) {
                        if (si >= ssbo_entries_.size()) continue;
                        auto& sib = ssbo_entries_[si];
                        if (sib.feedback_osc_locked && sib.last_writer_cs_va == cs_va &&
                            sib.cpu_read_tier == 0u) {
                            sib.feedback_osc_locked = false;
                            ++unlocked;
                        }
                    }
                    platform::Log("gpu_read_watch: REVOKED period-2 lock on cs=0x%llx (%u entries > 16, unlocked %u non-CPU-read siblings)",
                                  static_cast<unsigned long long>(cs_va), total_writer_entries, unlocked);
                } else {
                    ge.feedback_osc_locked = true;
                }
            }
        }
    };
    auto mark_cs_gw_write = [&](uint64_t gva, uint32_t cs_idx, int32_t hint_idx) -> int32_t {
        if (hint_idx >= 0 && static_cast<size_t>(hint_idx) < ssbo_entries_.size()) {
            auto& ge = ssbo_entries_[static_cast<size_t>(hint_idx)];
            if (ge.gpu_written && ge.host_va[0] != 0 && GwPointInRange(gva, ge.guest_va, ge.size)) {
                apply_cs_meta(ge, static_cast<uint32_t>(hint_idx), cs_idx);
                return hint_idx;
            }
        }
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && gva >= all_gw_min_g_ && gva < all_gw_max_e_ &&
            AllGwBloomMayContainPoint(gva)) {
            size_t lo = 0u, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva > gva) break;
                if (gva < r.end && r.entry_idx < ssbo_entries_.size()) {
                    auto& ge = ssbo_entries_[r.entry_idx];
                    if (ge.gpu_written && ge.host_va[0] != 0) {
                        apply_cs_meta(ge, r.entry_idx, cs_idx);
                        return static_cast<int32_t>(r.entry_idx);
                    }
                }
            }
        }
        return -1;
    };
    BuildGpuCopyDstRanges(gpu_copies, cur_cs_seq);
    RefreshAllGwRanges();
    // Layer 3A: Pre-scan cold unique compute shaders and translate SM86 SASS -> SPIR-V in parallel
    // across CCX-1 workers whenever >= 2 cold compute shaders arrive in the same frame.
    struct PrecompiledCs {
        uint64_t code_va = 0;
        uint64_t wg_key = 0;
        uint32_t shared_mem = 0;
        uint64_t cs_cpu = 0;
        shader::ShaderEnvContext env_ctx{};
        shader::Switch2SpirvOutput out{};
        bool consumed = false;
    };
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
    auto alloc_cs_ephem_ssbo = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
        const uint32_t al = (sz + 63u) & ~63u;
        if (al <= cs_ephem_rem) {
            *out_cpu = cs_ephem_cpu;
            *out_gpu = cs_ephem_gpu;
            cs_ephem_cpu += al;
            cs_ephem_gpu += al;
            cs_ephem_rem -= al;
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
            cs_ephem_cpu = static_cast<uint8_t*>(c_ptr) + al;
            cs_ephem_gpu = g_va + al;
            cs_ephem_rem = kChunk - al;
            return true;
        }
        return ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, al, 64u, out_cpu, out_gpu);
    };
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
                            apply_cs_meta(ge, t.entry_idx, t.first_ci);
                        }
                        apply_cs_meta(ge, t.entry_idx, t.ci);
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
                    (void)mark_cs_gw_write(op.dst_va, ci, -1);
                }
                if (!uops.empty()) {
                    if (staged_any_cpu) {
                        vtx_ring_.FlushCpuFence();
                        vtx_ring_.FlushWritten();
                    }
                    ensure_cb();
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
                    (void)mark_cs_gw_write(op.dst_va, ci, -1);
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

        uint64_t cs_ssbo_gva[kMaxShaderBindings];
        const bool need_cs_ssbo_gva = !cp->handle_programs.empty();
        uint32_t cs_ssbo_cnt = 0;
        // An SSBO descriptor can straddle disjoint mappings. Fall back to
        // fragment reads on a span miss. A hole invalidates both words.
        auto read_split = [&](uint64_t base, uint32_t nbytes, uint64_t& address,
                              uint64_t& size) __attribute__((noinline)) {
            uint64_t pair[2]{};
            uint32_t copied = 0;
            while (copied < nbytes) {
                const uint64_t at = base + copied;
                uint64_t available = 0x1000ull - (at & 0xfffull);
                const uint64_t cpu = translate_span ? translate_span(at, &available, user) : translate_va(at, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || !available) return;
                const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(nbytes - copied, available));
                if (take > 0x4000000000ull - cpu) return;
                std::memcpy(reinterpret_cast<uint8_t*>(pair) + copied, fastmem_base + cpu, take);
                copied += take;
            }
            address = pair[0];
            size = pair[1];
        };
        auto read_cs_guest_cbuf = [&](uint32_t cidx, uint32_t coff, bool address_only,
                                      uint64_t& address, uint64_t& size) {
            const uint32_t nbytes = address_only ? 8u : 16u;
            const uint64_t gva = c.guest_cbuf_va[cidx];
            if (gva == 0ull) return;
            if (cb_tr_gva[cidx] != gva) {
                cb_tr_gva[cidx] = gva;
                cb_tr_contig[cidx] = 0ull;
                cb_tr_cpu[cidx] = translate_span ? translate_span(gva, &cb_tr_contig[cidx], user)
                                                 : translate_va(gva, user);
                if (!translate_span && cb_tr_cpu[cidx] != 0ull) {
                    cb_tr_contig[cidx] = 0x1000ull - (gva & 0xFFFull);
                }
            }
            const uint64_t offset = coff;
            if (cb_tr_cpu[cidx] >= 0x100000ull && cb_tr_cpu[cidx] < 0x4000000000ull &&
                offset + nbytes <= cb_tr_contig[cidx] &&
                offset + nbytes <= 0x4000000000ull - cb_tr_cpu[cidx]) {
                const uint8_t* p = fastmem_base + cb_tr_cpu[cidx] + offset;
                std::memcpy(&address, p, 8);
                if (!address_only) std::memcpy(&size, p + 8, 8);
                return;
            }
            read_split(gva + coff, nbytes, address, size);
        };
        if (prof_comp) pc_pipe += TexProfNowNs() - t_c0;
        // Serial bindings see all preceding dispatches. Only readers in this
        // dispatch (including cache hits) can still be invalidated by its writers.
        struct SerialRead { uint64_t gva; uint32_t size; uint8_t bi; };
        SerialRead serial_reads[kMaxShaderBindings];
        uint32_t serial_read_count = 0;
        const uint32_t ci_gw_ep_before = ssbo_gw_add_epoch_;
        const uint64_t ci_img_rev_before = image_registry_revision_;
        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
            if (par_mode == 1u) {
                const bool done_b = (bi_u8 < 64u) ? ((par_res_lo & (1ull << bi_u8)) != 0ull)
                                                  : ((bi_u8 < 128u) && ((par_res_hi & (1ull << (bi_u8 - 64u))) != 0ull));
                if (done_b) continue;
            }
            const uint64_t t_b0 = prof_comp ? TexProfNowNs() : 0ull;
            const size_t bi = bi_u8;
            const auto& b = cp->bindings[bi];
            const bool is_fixed_va = shader::IsFixedGpuVaBinding(b);
            const bool is_fixed_indirect = shader::IsFixedGpuVaIndirect(b);
            const bool is_hp_indirect = shader::IsHandleProgramSsboBinding(b);
            if (b.type == 1u && shader::IsBdaSpanTableBinding(b)) {
                bda_span_targets.emplace_back(ci, bi_u8);
                c.bound_ssbo_va[bi] = 0ull;
                c.bound_ssbo_sz[bi] = 0u;
                continue;
            }
            if (b.type == 1u && (is_fixed_va || is_hp_indirect || b.cbuf_index < 8u)) { // SSBO
                const bool is_bindless_cbuf = shader::IsBindlessCbufBinding(b);
                const bool is_bindless_table = shader::IsBindlessCbufTableBinding(b);
                const bool is_bda_table = shader::IsBdaBufferTableBinding(b);
                const bool has_indirect = shader::IsIndirectSsboBinding(b) || is_hp_indirect;
                uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                if (is_hp_indirect) {
                    if (b.handle_program < cp->handle_programs.size() && fastmem_base != nullptr) {
                        struct CsSsboHpCtx {
                            const ParallelRecorder* self;
                            const ComputeDispatchPacket* c;
                            const uint8_t* ring_cpu;
                            uint64_t ring_base;
                            uint64_t ring_end;
                            size_t ubo_cap;
                            const uint8_t* fm;
                            uint64_t (*tva)(uint64_t, void*);
                            void* u;
                        } hctx{this, &c, ring_cpu, ring_base, ring_end, ubo_ring_.Capacity(),
                               fastmem_base, translate_va, user};
                        const uint64_t ptr_va = shader::descriptor::ResolveAddress64(
                            cp->handle_programs[b.handle_program],
                            [](uint32_t ci_hp, uint32_t co_hp, void* u) -> uint32_t {
                                const auto* cx = static_cast<CsSsboHpCtx*>(u);
                                uint32_t v = 0u;
                                if (ci_hp < 8u) {
                                    const uint64_t cv = cx->c->cbuf_gpu_va[ci_hp];
                                    if (cv >= cx->ring_base && cv < cx->ring_end &&
                                        co_hp + 4u <= cx->c->cbuf_size[ci_hp] &&
                                        (cv - cx->ring_base) + co_hp + 4u <= cx->ubo_cap) {
                                        std::memcpy(&v, cx->ring_cpu + (cv - cx->ring_base) + co_hp, 4);
                                        return v;
                                    }
                                    if (const uint8_t* p = cx->self->TryMapCbufHostPtr(cv, co_hp, 4u)) {
                                        if (co_hp + 4u <= cx->c->cbuf_size[ci_hp]) {
                                            std::memcpy(&v, p, 4);
                                            return v;
                                        }
                                    }
                                    if (cx->c->guest_cbuf_va[ci_hp] != 0ull) {
                                        const uint64_t cpu = cx->tva(cx->c->guest_cbuf_va[ci_hp] + co_hp, cx->u);
                                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                                            std::memcpy(&v, cx->fm + cpu, 4);
                                        }
                                    }
                                }
                                return v;
                            },
                            &hctx, fastmem_base, [&](uint64_t address) { return translate_va(address, user); });
                        if (ptr_va >= 0x100000ull) {
                            uint64_t ind_val = 0ull;
                            if (ReadGuestBytesVa(fastmem_base, ptr_va, &ind_val, 8u,
                                                 [&](uint64_t g) { return translate_va(g, user); })) {
                                ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                                ssbo_sz_raw = 0ull;
                            }
                        }
                    }
                } else if (is_fixed_va) {
                    ssbo_gva = shader::FixedGpuVaOf(b);
                } else if (is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset) {
                    ssbo_gva = c.guest_cbuf_va[b.cbuf_index];
                    ssbo_sz_raw = c.cbuf_size[b.cbuf_index];
                } else if (c.cbuf_gpu_va[b.cbuf_index] >= ring_base && c.cbuf_gpu_va[b.cbuf_index] < ring_end &&
                    b.cbuf_offset + 8u <= c.cbuf_size[b.cbuf_index] &&
                    (c.cbuf_gpu_va[b.cbuf_index] - ring_base) + b.cbuf_offset + 8u <= ubo_ring_.Capacity()) {
                    const uint64_t roff = c.cbuf_gpu_va[b.cbuf_index] - ring_base;
                    std::memcpy(&ssbo_gva, ring_cpu + roff + b.cbuf_offset, 8);
                    if (!is_bindless_cbuf && b.cbuf_offset + 16u <= c.cbuf_size[b.cbuf_index] &&
                        roff + b.cbuf_offset + 16u <= ubo_ring_.Capacity()) {
                        std::memcpy(&ssbo_sz_raw, ring_cpu + roff + b.cbuf_offset + 8u, 8);
                    }
                } else if (c.guest_cbuf_va[b.cbuf_index] != 0) {
                    read_cs_guest_cbuf(b.cbuf_index, b.cbuf_offset, is_bindless_cbuf, ssbo_gva, ssbo_sz_raw);
                }
                if (is_bindless_cbuf && !(is_bindless_table && b.cbuf_offset == shader::kBindlessCbufSelfTableOffset)) {
                    shader::DecodeBindlessCbufDesc(ssbo_gva, &ssbo_gva, &ssbo_sz_raw);
                }
                ssbo_gva &= 0xFFFFFFFFFFull;
                if (is_bda_table) {
                    const uint32_t bda_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
                    uint64_t shva = 0ull;
                    uint32_t ssz = 0u;
                    if (!LookupBdaBufferTable(this, ssbo_gva, bda_frame, &shva, &ssz) &&
                        ssbo_gva >= 0x100000ull && fastmem_base != nullptr) {
                        uint64_t scan_bytes = 65536ull;
                        const uint32_t hint_lo = static_cast<uint32_t>(ssbo_sz_raw & 0xFFFFFFFFull);
                        if (hint_lo >= 16u && hint_lo <= 4u * 1024u * 1024u && (hint_lo & 15u) == 0u) {
                            scan_bytes = hint_lo;
                        }
                        const size_t shadow_bytes = static_cast<size_t>(scan_bytes & ~15ull);
                        void* dcpu = nullptr;
                        uint64_t dhva = 0ull;
                        uint32_t doff = 0u;
                        if (shadow_bytes >= 16u &&
                            ubo_ring_.AllocateAtomicSlot(cur_ubo_slot_, shadow_bytes, 16u, &dcpu, &dhva, &doff) &&
                            dcpu != nullptr) {
                            uint8_t* dst = static_cast<uint8_t*>(dcpu);
                            std::memset(dst, 0, shadow_bytes);
                            uint64_t off = 0ull;
                            while (off < shadow_bytes) {
                                uint64_t cg = 0ull;
                                const uint64_t tcpu = translate_span
                                                          ? translate_span(ssbo_gva + off, &cg, user)
                                                          : translate_va(ssbo_gva + off, user);
                                if (!translate_span) cg = 0x1000ull - ((ssbo_gva + off) & 0xFFFull);
                                if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull || cg < 16ull) break;
                                const uint64_t take = std::min<uint64_t>(shadow_bytes - off, cg) & ~15ull;
                                if (capture_reads_) capture_reads_->Observe(tcpu, take);
                                for (uint64_t k = 0ull; k < take; k += 16ull) {
                                    uint64_t egva = 0ull;
                                    uint32_t esz = 0u, epad = 0u;
                                    std::memcpy(&egva, fastmem_base + tcpu + k, 8u);
                                    std::memcpy(&esz, fastmem_base + tcpu + k + 8u, 4u);
                                    std::memcpy(&epad, fastmem_base + tcpu + k + 12u, 4u);
                                    egva &= 0xFFFFFFFFFFull;
                                    uint64_t ehva = 0ull;
                                    uint32_t out_sz = 0u;
                                    if (egva >= 0x100000ull && esz > 0u) {
                                        const uint32_t req = std::min<uint32_t>(esz, 64u * 1024u * 1024u);
                                        const uint64_t g_al = egva & ~15ull;
                                        const uint64_t delta = egva - g_al;
                                        uint32_t hsz = 0u;
                                        const uint64_t raw_h = ResolvePersistentSsbo(
                                            fastmem_base, g_al, req + static_cast<uint32_t>(delta), false,
                                            translate_va, user, &hsz, translate_span,
                                            false, false, false, false, esz > 64u * 1024u * 1024u);
                                        if (raw_h != 0ull && hsz > delta) {
                                            ehva = raw_h + delta;
                                            out_sz = std::min<uint32_t>(req, hsz - static_cast<uint32_t>(delta));
                                        }
                                    }
                                    std::memcpy(dst + off + k, &ehva, 8u);
                                    std::memcpy(dst + off + k + 8u, &out_sz, 4u);
                                    std::memcpy(dst + off + k + 12u, &epad, 4u);
                                }
                                off += take;
                            }
                            ubo_ring_.FlushCpuRange(doff, shadow_bytes);
                            shva = dhva;
                            ssz = static_cast<uint32_t>(shadow_bytes);
                            StoreBdaTableCache(this, ssbo_gva, ssbo_sz_raw, shva, ssz, bda_frame);
                        }
                    }
                    if (shva != 0ull) { c.bound_ssbo_va[bi] = shva; c.bound_ssbo_sz[bi] = ssz; }
                    continue;
                }
                if (is_bindless_table) {
                    uint64_t hb = 0ull;
                    uint32_t hsz = 0u;
                    if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                     translate_va, nullptr, 0u, user, &hb, &hsz)) {
                        ssbo_gva = hb;
                        ssbo_sz_raw = hsz;
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.cbuf_index == b.cbuf_index && tb.cbuf_offset == b.cbuf_offset &&
                                (ci * 2u + k) < comp_bindless_table_bases_.size()) {
                                comp_bindless_table_bases_[ci * 2u + k] = hb;
                            }
                        }
                    } else {
                        ssbo_gva = 0ull;
                        ssbo_sz_raw = 0ull;
                    }
                } else if (!is_hp_indirect && ssbo_gva >= 0x100000ull && (has_indirect || is_fixed_indirect)) {
                    const uint64_t ind_gva = is_fixed_indirect ? ssbo_gva : (ssbo_gva + b.indirect_offset);
                    const uint64_t ind_pg = ind_gva & ~0xFFFull;
                    const uint32_t ind_poff = static_cast<uint32_t>(ind_gva & 0xFFFu);
                    uint64_t h_cpu = 0ull;
                    if (ind_pg == last_ind_pg && ind_poff <= 0xFF8u) {
                        h_cpu = last_ind_cpu + ind_poff;
                    } else {
                        h_cpu = translate_va(ind_gva, user);
                        if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull && ind_poff <= 0xFF8u) {
                            last_ind_pg = ind_pg;
                            last_ind_cpu = h_cpu - ind_poff;
                        } else if (ind_poff > 0xFF8u) {
                            h_cpu = 0ull;
                        }
                    }
                    uint64_t ind_val = 0ull;
                    if (h_cpu >= 0x100000ull && h_cpu <= 0x4000000000ull - 8ull) {
                        std::memcpy(&ind_val, fastmem_base + h_cpu, 8);
                        ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else if (ReadGuestBytesVa(fastmem_base, ind_gva, &ind_val, 8u,
                                                [&](uint64_t g) { return translate_va(g, user); })) {
                        ssbo_gva = ind_val & 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else {
                        ssbo_gva = 0;
                    }
                }
                ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
                if (need_cs_ssbo_gva && cs_ssbo_cnt < kMaxShaderBindings) cs_ssbo_gva[cs_ssbo_cnt++] = ssbo_gva;
                if (ssbo_gva >= 0x100000ull) {
                    const uint32_t cs_ss = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull) >> 52) & (kCsSsboSets - 1u));
                    const uint32_t min_ir_ext = (!has_indirect && !is_fixed_va && !is_bindless_cbuf && !is_bindless_table) ? b.sec_shift_left : 0u;
                    const bool sz_smaller_than_ir = (min_ir_ext != 0u && ssbo_sz_raw < min_ir_ext);
                    const bool is_bare_cs = (is_fixed_va && !is_fixed_indirect) || (!has_indirect && !is_fixed_indirect && !is_bindless_cbuf && !is_bindless_table && (b.is_bare_pointer || sz_smaller_than_ir));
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
                    uint32_t explicit_sz =
                        (has_valid_sz_word && (!is_bare_cs || bare_has_nvn_size ||
                                               (!b.is_written && ssbo_sz_raw > bare_cap)))
                            ? static_cast<uint32_t>(ssbo_sz_raw > (64u * 1024u * 1024u) ? (64u * 1024u * 1024u)
                                                                                        : ssbo_sz_raw)
                            : 0u;
                    if (!is_bindless_table && !is_fixed_va && !has_indirect && cp->bindless_table_count > 0u) {
                        for (uint8_t k = 0u; k < cp->bindless_table_count; ++k) {
                            const auto& tb = cp->bindings[cp->bindless_table_ssbo_bi[k]];
                            if (tb.cbuf_index == b.cbuf_index && tb.cbuf_offset == b.cbuf_offset) {
                                uint64_t dummy_hb = 0ull;
                                uint32_t dummy_hsz = 0u, tbl_sz = 0u;
                                if (ResolveBindlessCbufTableSpan(ssbo_gva, ssbo_sz_raw, fastmem_base, translate_span,
                                                                 translate_va, nullptr, 0u, user,
                                                                 &dummy_hb, &dummy_hsz, &tbl_sz) &&
                                    tbl_sz > explicit_sz) {
                                    explicit_sz = tbl_sz;
                                }
                                break;
                            }
                        }
                    }
                    if (!b.is_written && cp->has_wr_ssbo) {
                        serial_reads[serial_read_count++] = {ssbo_gva, explicit_sz, bi_u8};
                    }
                    // Keep the cross-frame entry lookup off the same-frame hit path.
                    auto refresh_cs_ssbo = [&](CsSsboSlot& sl, uint32_t req_sz) -> bool {
                        if (sl.entry_idx >= 0 && sl.entry_gen != 0u &&
                            static_cast<size_t>(sl.entry_idx) < ssbo_entries_.size()) {
                            auto& ge = ssbo_entries_[static_cast<size_t>(sl.entry_idx)];
                            if (ge.entry_gen == sl.entry_gen && ge.gpu_written && ge.host_va[0] != 0 &&
                                GwPointInRange(ssbo_gva, ge.guest_va, ge.size)) {
                                if (defer_gw_sync) {
                                    const uint64_t off = ssbo_gva - ge.guest_va;
                                    const uint32_t avail = static_cast<uint32_t>((ge.guest_va + ge.size) - ssbo_gva);
                                    const uint32_t min_req = (req_sz != 0u) ? req_sz : 65536u;
                                    const uint32_t shadow_req =
                                        (req_sz == 0u && b.is_written && ge.UsesLargeShadow() &&
                                         ge.size <= kLargeShadowFullRangeMaxBytes)
                                            ? ((avail < kLargeShadowFullRangeMaxBytes) ? avail : kLargeShadowFullRangeMaxBytes)
                                            : min_req;
                                    const bool bare_ok = has_indirect || (req_sz != 0u) ||
                                                         ge.probed_compute_span;
                                    const uint32_t chk_sz = (shadow_req <= kLargeShadowFullRangeMaxBytes)
                                                                ? ((shadow_req < avail) ? shadow_req : avail)
                                                                : (is_bare_cs ? ((65536u < avail) ? 65536u : avail) : 4u);
                                    const bool large_ok = !ge.UsesLargeShadow() ||
                                        (ge.large_shadow != nullptr && ge.large_shadow->HasRange(off, chk_sz, ge.size));
                                    if (bare_ok && large_ok &&
                                        (avail >= min_req || (req_sz == 0u && ((off < 4096u && avail >= 256u) || (ge.probed_compute_span && avail >= 16u))))) {
                                        ge.last_used_frame = cur_cs_frame32;
                                        if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                                        sl.hva = ge.host_va[0] + off;
                                        sl.hsz = avail;
                                        sl.checked_sz = avail;
                                        sl.epoch = s_cs_epoch;
                                        sl.pool_epoch = ssbo_pool_epoch_;
                                        sl.wr = 1u;
                                        return true;
                                    }
                                }
                                return false;
                            }
                            if (ge.entry_gen == sl.entry_gen && !ge.gpu_written && !b.is_written &&
                                ge.host_va[0] != 0 && GwPointInRange(ssbo_gva, ge.guest_va, ge.size)) {
                                const uint64_t off = ssbo_gva - ge.guest_va;
                                const uint32_t avail = static_cast<uint32_t>(ge.size - off);
                                const uint32_t min_req = (req_sz != 0u) ? req_sz : 65536u;
                                const bool bare_ok = has_indirect || (req_sz != 0u) ||
                                                     ge.probed_compute_span;
                                if (bare_ok && avail >= min_req &&
                                    !OverlapsRecentGwOrAll(sl.gw_add_epoch, ssbo_gva, avail)) {
                                    const bool ro_clean =
                                        (ge.last_checked_frame == cur_cs_frame32) ||
                                        (HasDirtyPageTracking() && cur_tlb_epoch_ != 0ull &&
                                         ge.cached_tlb_epoch == cur_tlb_epoch_ &&
                                         ge.cached_cpu_va >= 0x100000ull &&
                                         ge.cached_contig >= ge.size &&
                                         !IsCpuDirtyPageRange(ge.cached_cpu_va, ge.size));
                                    if (ro_clean) {
                                        ge.last_checked_frame = cur_cs_frame32;
                                        ge.last_used_frame = cur_cs_frame32;
                                        const uint32_t ret_s = (ge.host_va[ge.active_slot] != 0) ? ge.active_slot : 0u;
                                        const uint64_t rhva = ge.host_va[ret_s];
                                        if (rhva != 0) {
                                            sl.hva = rhva + off;
                                            sl.hsz = avail;
                                            sl.checked_sz = std::min(sl.checked_sz, avail);
                                            sl.epoch = s_cs_epoch;
                                            sl.pool_epoch = ssbo_ro_evict_epoch_;
                                            sl.gw_add_epoch = ssbo_gw_add_epoch_;
                                            sl.wr = 0u;
                                            return true;
                                        }
                                    }
                                }
                                return false;
                            }
                        }
                        return false;
                    };
                    auto cs_ssbo_hit = [&](CsSsboSlot& sl, uint32_t req_sz) -> bool {
                        const uint32_t eff_req_sz = (req_sz != 0u) ? req_sz : 65536u;
                        if (sl.gva != ssbo_gva || sl.checked_sz < eff_req_sz) {
                            return false;
                        }
                        // Fast L1-only same-frame hit FIRST (avoids random L3 deref into ssbo_entries_!).
                        if (__builtin_expect(sl.epoch == s_cs_epoch, 1)) {
                            const uint32_t want_ep = (sl.wr == 0u) ? ssbo_ro_evict_epoch_ : ssbo_pool_epoch_;
                            if (sl.pool_epoch != want_ep) return false;
                            if (sl.wr < (b.is_written ? 1u : 0u)) return false;
                            if (sl.wr == 0u && sl.gw_add_epoch != ssbo_gw_add_epoch_) {
                                if (OverlapsRecentGwOrAll(sl.gw_add_epoch, ssbo_gva, sl.hsz)) return false;
                                sl.gw_add_epoch = ssbo_gw_add_epoch_;
                            }
                            return true;
                        }
                        return refresh_cs_ssbo(sl, req_sz);
                    };
                    bool hit_2way = false;
                    for (uint32_t way = 0u; way < 2u; ++way) {
                        auto& sl = s_cs_ssbo[cs_ss][way];
                        if (cs_ssbo_hit(sl, explicit_sz)) {
                            c.bound_ssbo_va[bi] = sl.hva;
                            c.bound_ssbo_sz[bi] = sl.hsz;
                            if (sl.entry_idx >= 0 && static_cast<size_t>(sl.entry_idx) < ssbo_entries_.size()) {
                                auto& ge_h = ssbo_entries_[static_cast<size_t>(sl.entry_idx)];
                                if (ge_h.gpu_written && ssbo_gva >= ge_h.guest_va) {
                                    const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                              !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                    if (ge_h.frame_explicit_frame != cur_cs_frame32) {
                                        ge_h.frame_explicit_frame = cur_cs_frame32;
                                        ge_h.frame_max_explicit_sz = 0u;
                                        ge_h.frame_had_unbounded = 0u;
                                    }
                                    if (trusted_exp) {
                                        const uint64_t eoff = (ssbo_gva - ge_h.guest_va) + explicit_sz;
                                        const uint32_t e32 = (eoff > ge_h.size) ? ge_h.size : static_cast<uint32_t>(eoff);
                                        if (e32 > ge_h.frame_max_explicit_sz) ge_h.frame_max_explicit_sz = e32;
                                        if (ge_h.gw_active_size > 0u && e32 > ge_h.gw_active_size) {
                                            ge_h.gw_active_size = 0u;
                                            ge_h.shrink_streak = 0u;
                                            all_gw_ranges_dirty_ = true;
                                        }
                                    } else {
                                        ge_h.frame_had_unbounded = 1u;
                                        if (ge_h.gw_active_size > 0u) {
                                            ge_h.gw_active_size = 0u;
                                            ge_h.shrink_streak = 0u;
                                            all_gw_ranges_dirty_ = true;
                                        }
                                    }
                                }
                            }
                            if (b.is_written) {
                                sl.entry_idx = mark_cs_gw_write(ssbo_gva, ci, sl.entry_idx);
                            }
                            hit_2way = true;
                            break;
                        }
                    }
                    if (hit_2way) {
                        if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                        continue;
                    }
                    // O(log N) fast-path for compute SSBOs hitting an already-resident GPU-written range
                    // or an already-checked large RO pool (avoids per-frame 32-256 MiB GMMU span walks!).
                    bool found_persistent = false;
                    uint32_t found_probed_sz = 0u;
                    int32_t gw_hit_idx = -1;
                    uint64_t gw_next_gva = 0ull;
                    bool gw_point_bloom_miss = false;
                    {
                        const uint32_t min_req = (explicit_sz != 0u) ? explicit_sz : 65536u;
                        bool fast_resolved = false;
                        if (defer_gw_sync && !gpu_written_ssbo_indices_.empty()) {
                            RefreshAllGwRanges();
                            if (all_gw_ranges_.empty() || ssbo_gva >= all_gw_max_e_) {
                                gw_next_gva = UINT64_MAX;
                            } else if (ssbo_gva < all_gw_min_g_) {
                                gw_next_gva = all_gw_min_g_;
                            } else if (!AllGwBloomMayContainPoint(ssbo_gva)) {
                                gw_point_bloom_miss = true;
                            } else {
                                size_t lo = 0, hi = all_gw_ranges_.size();
                                while (lo < hi) {
                                    const size_t mid = (lo + hi) >> 1;
                                    if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                    else hi = mid;
                                }
                                size_t ri = lo;
                                size_t best_ri = SIZE_MAX;
                                uint64_t best_span = UINT64_MAX;
                                bool best_exact = false;
                                uint64_t best_hit_span = UINT64_MAX;
                                bool best_hit_exact = false;
                                for (; ri < all_gw_ranges_.size(); ++ri) {
                                    const auto& r = all_gw_ranges_[ri];
                                    if (r.gva > ssbo_gva) break;
                                    if (ssbo_gva < r.end && r.entry_idx < ssbo_entries_.size()) {
                                        const auto& ge = ssbo_entries_[r.entry_idx];
                                        if (!ge.gpu_written || ge.host_va[0] == 0) continue;
                                        found_persistent = true;
                                        const uint64_t span = r.end - r.gva;
                                        const bool exact = (r.gva == ssbo_gva);
                                        if (gw_hit_idx < 0 ||
                                            (exact && !best_hit_exact) ||
                                            (exact == best_hit_exact && span < best_hit_span)) {
                                            gw_hit_idx = static_cast<int32_t>(r.entry_idx);
                                            best_hit_span = span;
                                            best_hit_exact = exact;
                                        }
                                        const uint64_t off = ssbo_gva - r.gva;
                                        const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                        const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                             ge.probed_compute_span;
                                        if (bare_ok &&
                                            (avail >= min_req || (explicit_sz == 0u && off < 4096u && avail >= 256u))) {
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
                                    const auto& r = all_gw_ranges_[best_ri];
                                    auto& ge = ssbo_entries_[r.entry_idx];
                                    gw_hit_idx = static_cast<int32_t>(r.entry_idx);
                                    const uint64_t off = ssbo_gva - r.gva;
                                    const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                    ge.last_used_frame = cur_cs_frame32;
                                    if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                                    if (ge.UsesLargeShadow()) {
                                        bool any_created = false;
                                        const uint32_t shadow_req =
                                            (explicit_sz == 0u && b.is_written && ge.size <= kLargeShadowFullRangeMaxBytes)
                                                ? ((avail < kLargeShadowFullRangeMaxBytes) ? avail : kLargeShadowFullRangeMaxBytes)
                                                : min_req;
                                        const uint32_t chk_sz = (shadow_req < avail) ? shadow_req : avail;
                                        if (shadow_req <= kLargeShadowFullRangeMaxBytes) {
                                            any_created = EnsureLargeShadowRangeSafe(
                                                r.entry_idx, off, chk_sz, cur_cs_frame32,
                                                fastmem_base, translate_va, user, translate_span);
                                        } else {
                                            any_created = EnsureLargeShadowPageSafe(
                                                r.entry_idx, static_cast<uint32_t>(off >> kLargeSsboPageShift),
                                                cur_cs_frame32, fastmem_base, translate_va, user, translate_span);
                                        }
                                        if (!b.is_written && any_created && chk_sz <= 65536u &&
                                            ge.last_presync_frame != cur_cs_frame32) {
                                            SyncLargeShadowSubRange(r.entry_idx, off, chk_sz, fastmem_base,
                                                                    translate_va, user, translate_span,
                                                                    cur_cs_frame32);
                                        }
                                    }
                                    if (b.is_written) {
                                        apply_cs_meta(ge, r.entry_idx, ci);
                                    }
                                    const bool trusted_exp = (!is_bare_cs && !b.is_bare_pointer &&
                                                              !b.has_adj_cbuf_binding && explicit_sz >= 4096u);
                                    if (ge.frame_explicit_frame != cur_cs_frame32) {
                                        ge.frame_explicit_frame = cur_cs_frame32;
                                        ge.frame_max_explicit_sz = 0u;
                                        ge.frame_had_unbounded = 0u;
                                    }
                                    if (trusted_exp) {
                                        const uint64_t eoff = off + explicit_sz;
                                        const uint32_t e32 = (eoff > ge.size) ? ge.size : static_cast<uint32_t>(eoff);
                                        if (e32 > ge.frame_max_explicit_sz) ge.frame_max_explicit_sz = e32;
                                        if (ge.gw_active_size > 0u && e32 > ge.gw_active_size) {
                                            ge.gw_active_size = 0u;
                                            ge.shrink_streak = 0u;
                                            all_gw_ranges_dirty_ = true;
                                        }
                                    } else {
                                        ge.frame_had_unbounded = 1u;
                                        if (ge.gw_active_size > 0u) {
                                            ge.gw_active_size = 0u;
                                            ge.shrink_streak = 0u;
                                            all_gw_ranges_dirty_ = true;
                                        }
                                    }
                                    const uint64_t fhva = r.hva + off;
                                    c.bound_ssbo_va[bi] = fhva;
                                    c.bound_ssbo_sz[bi] = avail;
                                    store_cs_ssbo(cs_ss, {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_pool_epoch_,
                                                        ssbo_gw_add_epoch_, ge.entry_gen,
                                                        static_cast<uint8_t>(b.is_written ? 1u : 0u),
                                                        static_cast<int32_t>(r.entry_idx), avail});
                                    fast_resolved = true;
                                }
                                if (!found_persistent) {
                                    gw_next_gva = (ri < all_gw_ranges_.size()) ? all_gw_ranges_[ri].gva : UINT64_MAX;
                                }
                            }
                        } else if (gpu_written_ssbo_indices_.empty()) {
                            gw_next_gva = UINT64_MAX;
                        }
                        // A writer from an earlier dispatch may overlap just
                        // one end of a cached reader. Its creation need not
                        // evict this entry or change the current frame tag.
                        // Check only actual RO hits against the existing index.
                        const auto can_reuse_ro = [&] {
                            return gpu_written_ssbo_indices_.empty() ||
                                   (!all_gw_ranges_dirty_ && !OverlapsAllGwRanges(ssbo_gva, min_req));
                        };
                        if (!fast_resolved && !b.is_written) {
                            uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                            hh ^= hh >> 33;
                            size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                            for (size_t pr = 0; pr < 64u; ++pr) {
                                const int32_t idx = ssbo_hash_[sl];
                                if (idx < 0) break;
                                auto& re = ssbo_entries_[static_cast<size_t>(idx)];
                                if (re.guest_va == ssbo_gva) {
                                    found_persistent = true;
                                    if (re.probed_compute_span) found_probed_sz = re.size;
                                    const bool bare_ok = has_indirect || (explicit_sz != 0u) ||
                                                         re.probed_compute_span;
                                    if (!re.gpu_written && bare_ok &&
                                        re.last_checked_frame == cur_cs_frame32 && re.size >= min_req && can_reuse_ro()) {
                                        re.last_used_frame = cur_cs_frame32;
                                        const uint32_t ret_s = (re.host_va[re.active_slot] != 0) ? re.active_slot : 0u;
                                        const uint64_t fhva = re.host_va[ret_s];
                                        if (fhva != 0) {
                                            c.bound_ssbo_va[bi] = fhva;
                                            c.bound_ssbo_sz[bi] = re.size;
                                            store_cs_ssbo(cs_ss, {ssbo_gva, fhva, re.size, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                                ssbo_gw_add_epoch_, re.entry_gen, 0u, idx, min_req});
                                            fast_resolved = true;
                                        }
                                    }
                                    break;
                                }
                                sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                            }
                        }
                        if (!fast_resolved && !b.is_written && !found_persistent) {
                            for (const uint32_t ridx : large_ro_ssbo_indices_) {
                                auto& le = ssbo_entries_[ridx];
                                if (le.gpu_written || le.size < 4u * 1024u * 1024u) continue;
                                if (ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                                    const uint64_t off = ssbo_gva - le.guest_va;
                                    const uint32_t avail = static_cast<uint32_t>(le.size - off);
                                    if (avail >= min_req) {
                                        found_persistent = true;
                                        found_probed_sz = avail;
                                        if (le.last_checked_frame == cur_cs_frame32 &&
                                            (has_indirect || explicit_sz != 0u) && can_reuse_ro()) {
                                            le.last_used_frame = cur_cs_frame32;
                                            const uint32_t ret_s = (le.host_va[le.active_slot] != 0) ? le.active_slot : 0u;
                                            const uint64_t fhva = le.host_va[ret_s] + off;
                                            c.bound_ssbo_va[bi] = fhva;
                                            c.bound_ssbo_sz[bi] = avail;
                                            store_cs_ssbo(cs_ss, {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                                ssbo_gw_add_epoch_, le.entry_gen, 0u, static_cast<int32_t>(ridx), min_req});
                                            fast_resolved = true;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        if (fast_resolved) {
                            if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                            continue;
                        }
                    }
                    uint32_t want_sz = 65536u;
                    bool did_span_probe = false;
                    const uint32_t existing_sz =
                        (explicit_sz != 0u) ? 0u
                                            : (found_probed_sz != 0u
                                                   ? found_probed_sz
                                                   : (b.is_written ? find_probed_ssbo_sz(ssbo_gva) : 0u));
                    if (explicit_sz != 0u) {
                        want_sz = explicit_sz;
                    } else if (existing_sz != 0u) {
                        // Steady-state already-probed hit in ssbo_hash_: skip 16-256 MiB GMMU span probe!
                        want_sz = existing_sz;
                    } else if (has_indirect && !b.is_written && translate_span != nullptr) {
                        uint32_t covered_ro_avail = 0u;
                        for (const uint32_t ridx : large_ro_ssbo_indices_) {
                            const auto& le = ssbo_entries_[ridx];
                            if (!le.gpu_written && le.size >= 4u * 1024u * 1024u &&
                                ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                                covered_ro_avail = static_cast<uint32_t>((le.guest_va + le.size) - ssbo_gva);
                                break;
                            }
                        }
                        if (covered_ro_avail >= 65536u) {
                            want_sz = covered_ro_avail;
                        } else {
                        did_span_probe = true;
                        // Bounded pools (< 256 MiB) keep exact full size; unbounded general heaps (>= 256 MiB)
                        // anchor down to a 4 MiB boundary with a 48 MiB window so dynamic pointers coalesce.
                        constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                        constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                        const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxProbe, false);
                        if (total_c >= kMaxProbe) {
                            uint64_t anchor_gva = ssbo_gva;
                            const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                            bool anchor_ok = (cand_anchor >= 0x100000ull);
                            uint64_t pos = cand_anchor;
                            while (anchor_ok && pos < ssbo_gva) {
                                uint64_t cg = 0;
                                const uint64_t cva = translate_span(pos, &cg, user);
                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                    anchor_ok = false;
                                    break;
                                }
                                pos += cg;
                            }
                            if (anchor_ok) anchor_gva = cand_anchor;
                            const uint64_t aoff = ssbo_gva - anchor_gva;
                            uint32_t ahsz = 0;
                            const uint64_t ahva = ResolvePersistentSsbo(
                                fastmem_base, anchor_gva, kUnboundedWindow, false, translate_va, user, &ahsz, translate_span);
                            if (ahva != 0 && ahsz > aoff) {
                                mark_probed_ssbo(anchor_gva);
                                const uint64_t bhva = ahva + aoff;
                                const uint32_t bhsz = static_cast<uint32_t>(ahsz - aoff);
                                c.bound_ssbo_va[bi] = bhva;
                                c.bound_ssbo_sz[bi] = bhsz;
                                store_cs_ssbo(cs_ss, {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                    ssbo_gw_add_epoch_, 0u, 0u, -1, 65536u});
                            }
                            continue;
                        }
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c);
                        }
                        }
                    } else if (has_indirect && b.is_written && translate_span != nullptr) {
                        // GPU-written table pointer with no size word. The 64 KiB default truncates it, so the
                        // writer spills into the next ssbo_pool_ slice (e.g. ~1.4 MiB vegetation instance tables).
                        // A pointer into an existing GPU-written entry keeps the default so it still aliases it.
                        // If a payload shader binds a small intra-page offset (e.g. +0x40 past the indirect header
                        // at +0x00) before the header is bound, include the page base so header and payload stay
                        // unified in one coherent ssbo_pool_ entry across both even and odd double-buffered frames.
                        bool covered = false;
                        RefreshAllGwRanges();
                        if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
                            AllGwBloomMayContainPoint(ssbo_gva)) {
                            size_t lo = 0, hi = all_gw_ranges_.size();
                            while (lo < hi) {
                                const size_t mid = (lo + hi) >> 1;
                                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                else hi = mid;
                            }
                            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                const auto& r = all_gw_ranges_[ri];
                                if (r.gva > ssbo_gva) break;
                                if (ssbo_gva < r.end) { covered = true; break; }
                            }
                        }
                        uint64_t alloc_gva = ssbo_gva;
                        uint64_t sub_off = 0;
                        if (!covered && (ssbo_gva & 0xFFFu) != 0 && (ssbo_gva & 0xFFFu) <= 0x200u) {
                            const uint64_t base_gva = ssbo_gva & ~0xFFFull;
                            uint64_t base_cg = 0;
                            const uint64_t base_cva = translate_span(base_gva, &base_cg, user);
                            if (base_cva >= 0x100000ull && base_cva < 0x4000000000ull &&
                                base_cg >= (ssbo_gva - base_gva)) {
                                bool base_overlap = false;
                                if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && base_gva < all_gw_max_e_ &&
                                    AllGwBloomMayContainPoint(base_gva)) {
                                    size_t lo = 0, hi = all_gw_ranges_.size();
                                    while (lo < hi) {
                                        const size_t mid = (lo + hi) >> 1;
                                        if (all_gw_ranges_[mid].prefix_max_end <= base_gva) lo = mid + 1u;
                                        else hi = mid;
                                    }
                                    for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                        const auto& r = all_gw_ranges_[ri];
                                        if (r.gva > ssbo_gva) break;
                                        if (base_gva < r.end) { base_overlap = true; break; }
                                    }
                                }
                                if (!base_overlap) {
                                    alloc_gva = base_gva;
                                    sub_off = ssbo_gva - base_gva;
                                }
                            }
                        }
                        const bool is_scalar_dispatch =
                            (c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u && c.grid[2] == 1u &&
                             c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                        const uint64_t kMaxWr = is_scalar_dispatch ? (64ull * 1024) : (32ull * 1024 * 1024);
                        const uint64_t total_c = covered ? 0ull : probe_cs_span_cached(alloc_gva, kMaxWr, true);
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c > kMaxWr ? kMaxWr : total_c);
                        }
                        if (sub_off != 0) {
                            uint32_t hsz = 0;
                            const uint64_t hva = ResolvePersistentSsbo(
                                fastmem_base, alloc_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span, defer_gw_sync,
                                false, false, false, false, c.before_pass_index);
                            if (hva != 0 && hsz > sub_off) {
                                mark_probed_ssbo(alloc_gva);
                                const int32_t wr_idx = b.is_written ? mark_cs_gw_write(alloc_gva, ci, -1) : -1;
                                const uint64_t bhva = hva + sub_off;
                                const uint32_t bhsz = static_cast<uint32_t>(hsz - sub_off);
                                c.bound_ssbo_va[bi] = bhva;
                                c.bound_ssbo_sz[bi] = bhsz;
                                const uint32_t wr_gen = (wr_idx >= 0 && static_cast<size_t>(wr_idx) < ssbo_entries_.size())
                                                            ? ssbo_entries_[static_cast<size_t>(wr_idx)].entry_gen : 0u;
                                store_cs_ssbo(cs_ss, {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_pool_epoch_,
                                                    ssbo_gw_add_epoch_, wr_gen,
                                                    static_cast<uint8_t>(b.is_written ? 1u : 0u), wr_idx, bhsz});
                            }
                            continue;
                        }
                        if (!covered) did_span_probe = true;
                    } else if (!has_indirect && translate_span != nullptr) {
                        did_span_probe = true;
                        // Bare compute pointer: probe contiguous mapping up to 32 MiB
                        // (capped to 64 KiB for 1x1x1/1x1x1 scalar GPU->CPU feedback writes so they never swallow
                        // neighboring CPU dynamic UBO heaps into gpu_written aliasing!).
                        const uint64_t kMaxBare = static_cast<uint64_t>(bare_cap);
                        const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxBare, b.is_written);
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c > kMaxBare ? kMaxBare : total_c);
                        }
                    }
                    const uint64_t t_sr0 = prof_comp ? TexProfNowNs() : 0ull;
                    if (prof_comp) { pc_ssbo_probe += t_sr0 - t_b0; ++pn_ssbo_probe; }
                    // Small transient read-only NVN SSBO misses that do not overlap any GPU-written
                    // range or GPU copy destination are snapshotted straight into ubo_ring_ (ephemeral
                    // per-frame bump), avoiding persistent ssbo_pool_ allocations and RO LRU churn!
                    if (!b.is_written && !found_persistent && !is_bare_cs &&
                        explicit_sz >= 4u && explicit_sz <= 131072u && fastmem_base != nullptr) {
                        const uint32_t alloc_sz = ((explicit_sz < 256u ? 256u : explicit_sz) + 63u) & ~63u;
                        bool ovl_gw = false;
                        if (gw_next_gva != 0ull) {
                            ovl_gw = (ssbo_gva + alloc_sz > gw_next_gva);
                        } else if (gw_point_bloom_miss &&
                                   ((ssbo_gva + alloc_sz - 1ull) >> 16) == (ssbo_gva >> 16)) {
                            ovl_gw = false;
                        } else {
                            RefreshAllGwRanges();
                            ovl_gw = OverlapsAllGwRanges(ssbo_gva, alloc_sz);
                        }
                        if (!ovl_gw && !OverlapsGpuCopyDstFast(ssbo_gva, alloc_sz)) {
                            uint64_t first_cg = 0u;
                            const uint64_t first_cva = translate_span
                                                           ? translate_span(ssbo_gva, &first_cg, user)
                                                           : translate_va(ssbo_gva, user);
                            if (first_cva >= 0x100000ull && first_cva < 0x4000000000ull) {
                                void* dcpu = nullptr;
                                uint64_t dhva = 0ull;
                                if (alloc_cs_ephem_ssbo(alloc_sz, &dcpu, &dhva) && dcpu != nullptr) {
                                    uint8_t* dst = static_cast<uint8_t*>(dcpu);
                                    size_t copied = 0u;
                                    if (translate_span != nullptr) {
                                        while (copied < explicit_sz) {
                                            uint64_t cg = 0u;
                                            const uint64_t cva = (copied == 0u)
                                                                     ? (cg = first_cg, first_cva)
                                                                     : translate_span(ssbo_gva + copied, &cg, user);
                                            if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0u) break;
                                            const size_t rem = explicit_sz - copied;
                                            const size_t take = (cg < rem) ? static_cast<size_t>(cg) : rem;
                                            std::memcpy(dst + copied, fastmem_base + cva, take);
                                            if (capture_reads_) capture_reads_->Observe(cva, take);
                                            copied += take;
                                        }
                                    } else {
                                        while (copied < explicit_sz) {
                                            const uint64_t g = ssbo_gva + copied;
                                            const uint64_t cva = (copied == 0u) ? first_cva : translate_va(g, user);
                                            if (cva < 0x100000ull || cva >= 0x4000000000ull) break;
                                            const size_t pg_rem = 0x1000u - static_cast<size_t>(g & 0xFFFu);
                                            const size_t rem = explicit_sz - copied;
                                            const size_t take = (pg_rem < rem) ? pg_rem : rem;
                                            std::memcpy(dst + copied, fastmem_base + cva, take);
                                            if (capture_reads_) capture_reads_->Observe(cva, take);
                                            copied += take;
                                        }
                                    }
                                    if (copied < alloc_sz) std::memset(dst + copied, 0, alloc_sz - copied);
                                    if (prof_comp) { pc_ssbo_res += TexProfNowNs() - t_sr0; ++pn_ssbo_res; }
                                    c.bound_ssbo_va[bi] = dhva;
                                    c.bound_ssbo_sz[bi] = alloc_sz;
                                    cs_par_ephem_[0].push_back({ci, static_cast<uint16_t>(bi), alloc_sz, explicit_sz, ssbo_gva});
                                    if (explicit_sz == alloc_sz) {
                                        store_cs_ssbo(cs_ss, {ssbo_gva, dhva, alloc_sz, s_cs_epoch, ssbo_ro_evict_epoch_,
                                                            ssbo_gw_add_epoch_, 0u, 0u, -1, explicit_sz});
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    uint32_t hsz = 0;
                    const uint64_t hva = ResolvePersistentSsbo(
                        fastmem_base, ssbo_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span,
                        defer_gw_sync, /*exact_size=*/false, /*is_xfb=*/false,
                        /*explicit_nvn=*/explicit_sz != 0u, false, c.before_pass_index);
                    if (prof_comp) { pc_ssbo_res += TexProfNowNs() - t_sr0; ++pn_ssbo_res; }
                    if (hva != 0) {
                        if (did_span_probe) {
                            if (gw_hit_idx >= 0 && static_cast<size_t>(gw_hit_idx) < ssbo_entries_.size()) {
                                ssbo_entries_[static_cast<size_t>(gw_hit_idx)].probed_compute_span = true;
                            }
                            if (hsz >= want_sz) mark_probed_ssbo(ssbo_gva);
                        }
                        const int32_t wr_idx = b.is_written ? mark_cs_gw_write(ssbo_gva, ci, gw_hit_idx) : gw_hit_idx;
                        const uint32_t wr_gen = (wr_idx >= 0 && static_cast<size_t>(wr_idx) < ssbo_entries_.size() &&
                                                 ssbo_entries_[static_cast<size_t>(wr_idx)].gpu_written)
                                                    ? ssbo_entries_[static_cast<size_t>(wr_idx)].entry_gen : 0u;
                        const bool slot_is_wr = (b.is_written || wr_gen != 0u);
                        int32_t slot_eidx = (wr_gen != 0u) ? wr_idx : -1;
                        uint32_t slot_egen = wr_gen;
                        if (!slot_is_wr && !ssbo_hash_.empty()) {
                            uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                            hh ^= hh >> 33;
                            size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                            for (size_t pr = 0; pr < 64u; ++pr) {
                                const int32_t idx = ssbo_hash_[sl];
                                if (idx < 0) break;
                                const auto& re = ssbo_entries_[static_cast<size_t>(idx)];
                                if (re.guest_va == ssbo_gva && !re.gpu_written) {
                                    slot_eidx = idx;
                                    slot_egen = re.entry_gen;
                                    break;
                                }
                                sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                            }
                        }
                        c.bound_ssbo_va[bi] = hva;
                        c.bound_ssbo_sz[bi] = hsz;
                        store_cs_ssbo(cs_ss, {ssbo_gva, hva, hsz, s_cs_epoch,
                                            slot_is_wr ? ssbo_pool_epoch_ : ssbo_ro_evict_epoch_,
                                            ssbo_gw_add_epoch_, slot_egen,
                                            static_cast<uint8_t>(slot_is_wr ? 1u : 0u),
                                            slot_eidx, explicit_sz ? explicit_sz : 65536u});
                    }
                }
            } else if ((b.type == 2u || b.type == 3u || b.type == 4u || b.type == 5u) && has_tic) {
                auto read_cs_cbuf_u32 = [&](uint32_t cidx, uint32_t coff) -> uint32_t {
                    uint32_t v = 0;
                    const uint8_t* cp =
                        (cidx < 8u && coff + 4u <= c.cbuf_size[cidx])
                            ? TryMapCbufHostPtr(c.cbuf_gpu_va[cidx], coff, 4u)
                            : nullptr;
                    if (cp != nullptr) {
                        std::memcpy(&v, cp, 4);
                    } else if (cidx < 8u && c.guest_cbuf_va[cidx] != 0) {
                        ReadGuestBytesVa(fastmem_base, c.guest_cbuf_va[cidx] + coff, &v, 4u,
                                         [&](uint64_t g) { return translate_va(g, user); });
                    }
                    return v;
                };
                const uint32_t arr_cnt =
                    ((b.type == 2u || b.type == 3u) && b.count > 1u)
                        ? ((b.count <= 256u) ? b.count : 256u)
                        : 1u;
                uint32_t arr_base_off = 0u;
                if (arr_cnt > 1u) {
                    arr_base_off = static_cast<uint32_t>(cs_array_elems_.size());
                    cs_array_elems_.resize(arr_base_off + (arr_cnt - 1u));
                    cs_array_spans_.push_back(
                        {ci, static_cast<uint16_t>(bi), static_cast<uint16_t>(arr_cnt - 1u), arr_base_off});
                }
                for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
                const void*& out_tex = (ai == 0u) ? c.bound_tex[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].tex;
                uint64_t& out_sampler = (ai == 0u) ? c.bound_sampler[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].sampler;
                int16_t& out_rt_slot = (ai == 0u) ? c.bound_rt_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].rt_slot;
                int16_t& out_vol_slot = (ai == 0u) ? c.bound_vol_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].vol_slot;
                uint32_t handle = 0;
                if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                    struct CsHpCtx {
                        const decltype(read_cs_cbuf_u32)* rc;
                        const uint64_t* ssbos;
                        uint32_t ssbo_cnt;
                        const uint8_t* fastmem;
                        uint64_t (*tva)(uint64_t, void*);
                        void* tuser;
                    } hctx{&read_cs_cbuf_u32, cs_ssbo_gva, cs_ssbo_cnt, fastmem_base, translate_va, user};
                    handle = shader::descriptor::Resolve(
                        cp->handle_programs[b.handle_program],
                        [](uint32_t ci_hp, uint32_t co_hp, void* u) -> uint32_t {
                            return (*static_cast<CsHpCtx*>(u)->rc)(ci_hp, co_hp);
                        },
                        [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                            const auto* cx = static_cast<CsHpCtx*>(u);
                            if (sb >= cx->ssbo_cnt || cx->ssbos[sb] < 0x100000ull) return 0u;
                            const uint64_t cpu = cx->tva(cx->ssbos[sb] + off, cx->tuser);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                            uint32_t v = 0;
                            std::memcpy(&v, cx->fastmem + cpu, 4);
                            return v;
                        },
                        &hctx, ai, fastmem_base, [&](uint64_t address) { return translate_va(address,user); });
                } else if (b.cbuf_index < 8u) {
                    const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                    handle = read_cs_cbuf_u32(b.cbuf_index, elem_off) << b.shift_left;
                    if (b.has_secondary) {
                        handle |= (read_cs_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset) << b.sec_shift_left);
                    }
                }
                const uint32_t tic_idx = handle & 0xFFFFFu;
                if (tic_idx >= 1048576u) continue;
                const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
                if (has_tsc) {
                    const uint32_t tslot = tsc_idx & 1023u;
                    if (s_cs_tsc[tslot].epoch == s_cs_epoch && s_cs_tsc[tslot].pool_va == cs_tsc_pool_key &&
                        s_cs_tsc[tslot].idx == tsc_idx) {
                        out_sampler = s_cs_tsc[tslot].sampler;
                    } else {
                        uint32_t tsc[8]{};
                        bool got_tsc = false;
                        if (cs_tsc_snap_id != 0u) {
                            if (const uint8_t* sp = cs_snap_view->ReadEntry(true, cs_tsc_snap_id, c.tsc_pool_va, tsc_idx)) {
                                std::memcpy(tsc, sp, 32);
                                got_tsc = true;
                            }
                        }
                        if (!got_tsc) {
                            const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                            if (tsc_off + 32ull <= last_cs_tsc_contig &&
                                tsc_pool_cpu >= 0x100000ull && tsc_off + 32ull <= 0x4000000000ull - tsc_pool_cpu) {
                                std::memcpy(tsc, fastmem_base + tsc_pool_cpu + tsc_off, 32);
                                got_tsc = true;
                            } else if (c.tsc_pool_va != 0ull) {
                                got_tsc = ReadGuestBytesFlex(
                                    fastmem_base, c.tsc_pool_va + tsc_off, tsc, 32u, translate_span != nullptr,
                                    [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                                    [&](uint64_t g) { return translate_va(g, user); });
                            }
                        }
                        if (got_tsc && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                            const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                            out_sampler = sh;
                            s_cs_tsc[tslot] = {cs_tsc_pool_key, tsc_idx, s_cs_epoch, sh};
                        }
                    }
                }
                auto apply_cs_min_lod_clamp = [&](const CachedTexture* eff) {
                    if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                    VkSampler cs = VK_NULL_HANDLE;
                    if (has_tsc) {
                        uint32_t tsc[8]{};
                        bool got_tsc = false;
                        if (cs_tsc_snap_id != 0u) {
                            if (const uint8_t* sp = cs_snap_view->ReadEntry(true, cs_tsc_snap_id, c.tsc_pool_va, tsc_idx)) {
                                std::memcpy(tsc, sp, 32);
                                got_tsc = true;
                            }
                        }
                        if (!got_tsc) {
                            const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                            if (tsc_off + 32ull <= last_cs_tsc_contig &&
                                tsc_pool_cpu >= 0x100000ull && tsc_off + 32ull <= 0x4000000000ull - tsc_pool_cpu) {
                                std::memcpy(tsc, fastmem_base + tsc_pool_cpu + tsc_off, 32);
                                got_tsc = true;
                            } else if (c.tsc_pool_va != 0ull) {
                                got_tsc = ReadGuestBytesFlex(
                                    fastmem_base, c.tsc_pool_va + tsc_off, tsc, 32u, translate_span != nullptr,
                                    [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                                    [&](uint64_t g) { return translate_va(g, user); });
                            }
                        }
                        if (got_tsc && (tsc_idx > 0u || (tsc[0] | tsc[1]) != 0u)) {
                            cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                        }
                    }
                    if (cs == VK_NULL_HANDLE) {
                        cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                    }
                    out_sampler = reinterpret_cast<uint64_t>(cs);
                };
                const uint32_t cs_tic_key =
                    tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u) |
                    ((b.type == 3u) ? (1u << 21) : 0u) | (c.is_maxwell_sass ? (1u << 22) : 0u);
                const uint32_t cs_tslot =
                    (tic_idx ^ ((b.tex_type == 3u) ? 1024u : 0u) ^ ((b.type == 3u) ? 512u : 0u) ^
                     (c.is_maxwell_sass ? 256u : 0u)) & 2047u;
                if ((b.type == 2u || b.type == 3u) &&
                    s_cs_tic[cs_tslot].epoch == s_cs_tic_epoch &&
                    s_cs_tic[cs_tslot].pool_va == cs_tic_pool_key &&
                    s_cs_tic[cs_tslot].idx == cs_tic_key &&
                    s_cs_tic[cs_tslot].tex != nullptr) {
                    const auto& ct = s_cs_tic[cs_tslot];
                    const bool st_rt_needs_seed =
                        (b.type == 3u && ct.rt_slot >= 0 && static_cast<uint32_t>(ct.rt_slot) < rt_pool_active_ &&
                         rt_pool_[ct.rt_slot].cpu_seeded_storage);
                    if (!st_rt_needs_seed) {
                        if (b.type == 2u) {
                            if (b.tex_type == 3u && ct.tex->view_is_2d && ct.tex->view_2d_array == VK_NULL_HANDLE) {
                                tex_cache_.Ensure2dArrayView(ct.tex);
                            }
                            apply_cs_min_lod_clamp(ct.tex);
                        }
                        out_tex = ct.tex;
                        out_rt_slot = ct.rt_slot;
                        out_vol_slot = ct.vol_slot;
                        if (ct.vol_slot >= 0 && static_cast<uint32_t>(ct.vol_slot) < vol_pool_active_) {
                            vol_pool_[ct.vol_slot].last_used_frame = gpu_submit_seq_ + 1ull;
                            if (b.type == 3u && (b.is_written || !b.is_read)) {
                                vol_pool_[ct.vol_slot].last_write_frame = gpu_submit_seq_ + 1ull;
                            }
                        } else if (ct.rt_slot >= 0 && static_cast<uint32_t>(ct.rt_slot) < rt_pool_active_) {
                            rt_pool_[ct.rt_slot].last_used_frame = gpu_submit_seq_ + 1ull;
                            if (b.type == 3u && (b.is_written || !b.is_read)) {
                                rt_pool_[ct.rt_slot].cpu_seeded_storage = false;
                                rt_pool_[ct.rt_slot].cpu_seed_dirty = false;
                            }
                        }
                        continue;
                    }
                }
                uint32_t tic[8]{};
                bool got_tic = false;
                if (cs_tic_snap_id != 0u) {
                    if (const uint8_t* sp = cs_snap_view->ReadEntry(false, cs_tic_snap_id, c.tic_pool_va, tic_idx)) {
                        std::memcpy(tic, sp, 32);
                        got_tic = true;
                    }
                }
                if (!got_tic) {
                    const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ull;
                    if (tic_off + 32ull <= last_cs_tic_contig &&
                        tic_pool_cpu >= 0x100000ull && tic_off + 32ull <= 0x4000000000ull - tic_pool_cpu) {
                        const uint64_t tic_entry_cpu = tic_pool_cpu + tic_off;
                        if (capture_reads_) capture_reads_->Observe(tic_entry_cpu, 32);
                        std::memcpy(tic, fastmem_base + tic_entry_cpu, 32);
                    } else if (c.tic_pool_va != 0ull &&
                               ReadGuestBytesFlex(
                                   fastmem_base, c.tic_pool_va + tic_off, tic, 32u, translate_span != nullptr,
                                   [&](uint64_t g, uint64_t* cg) { return translate_span ? translate_span(g, cg, user) : 0ull; },
                                   [&](uint64_t g) { return translate_va(g, user); },
                                   [&](uint64_t cpu, size_t n) { if (capture_reads_) capture_reads_->Observe(cpu, n); })) {
                        got_tic = true;
                    } else {
                        continue;
                    }
                }
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
                const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
                const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
                if (b.type == 4u || b.type == 5u) {
                    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u,
                                                                    b.type == 4u && b.tex_type != 0u);
                    uint32_t hsz = 0;
                    const uint64_t hva = ResolvePersistentSsbo(
                        fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span, defer_gw_sync,
                        false, false, false, false, c.before_pass_index);
                    if (hva != 0) {
                        if (b.type == 5u) (void)mark_cs_gw_write(tb.gva, ci, -1);
                        c.bound_ssbo_va[bi] = hva;
                        c.bound_ssbo_sz[bi] = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                        c.bound_sampler[bi] = static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt));
                    }
                    continue;
                }
                if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > kMaxRtDimW || height > kMaxRtDimH) continue;

                bool matched = false;
                const uint32_t tic_fmt = tic[0] & 0x7Fu;
                const uint32_t comp_type = (tic[0] >> 7) & 7u;
                const uint32_t cs_swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                auto pick_storage_fmt = [&]() -> VkFormat {
                    const VkFormat mapped = TicFormatToStorageVk(tic_fmt, comp_type, cs_swizzle_bits);
                    return (mapped != VK_FORMAT_UNDEFINED) ? mapped : VK_FORMAT_R16G16B16A16_SFLOAT;
                };
                const bool is_2d_storage = (tex_type == 1u || tex_type == 7u);
                const VkFormat want_storage_fmt = pick_storage_fmt();
                const uint32_t cs_hdr_ver = (tic[2] >> 21) & 7u;
                const bool cs_block_linear = (cs_hdr_ver == 3u || cs_hdr_ver == 4u);
                // 2D face+mip views into a compute-generated cubemap (Tegra encodes tt=1, depth=6,
                // gva = cube_base + face * face_stride, min_mip = max_mip = mip) must route directly
                // into vol_pool_'s 6-layer cubemap cube_face_mip_views[face][mip], not disconnected 2D RTs.
                const uint32_t cs_cube_side = (tex_type == 1u && cs_block_linear)
                                                  ? CubeSide(width, height, SurfaceFormatBpp(want_storage_fmt))
                                                  : 0u;
                const bool has_cube_vol = !vol_cube_slots_.empty();
                if (tex_type == 1u && cs_block_linear && cs_cube_side >= 1u && cs_cube_side <= 512u &&
                    has_cube_vol) {
                    const uint32_t base_mip = tic[7] & 0xFu;
                    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_g = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_g = SurfaceFormatBpp(want_storage_fmt);
                    TegraMipLevelInfo cmi[16]{};
                    size_t tic_stride = 0u;
                    if (bpp_g > 0u) {
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, cmi, &tic_stride);
                    }
                    auto bind_cube_face_mip = [&](uint32_t vs, uint32_t face, uint32_t mip) -> bool {
                        auto& vl = vol_pool_[vs];
                        if (face >= 24u || face >= vl.array_layers || mip >= 8u || mip >= vl.mip_levels ||
                            vl.cube_face_mip_table == nullptr || vl.cube_face_mip_views[face][mip] == VK_NULL_HANDLE) {
                            return false;
                        }
                        out_tex = &vl.cube_face_mip_table->tex[face][mip];
                        out_vol_slot = static_cast<int16_t>(vs);
                        vl.last_used_frame = gpu_submit_seq_ + 1ull;
                        if (b.type == 3u) {
#ifndef MARIACHII_PUBLIC_BUILD
                            if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && mip >= 2u) {
                                static uint32_t s_cube_cfm_log = 0u;
                                if (s_cube_cfm_log < 64u) {
                                    ++s_cube_cfm_log;
                                    platform::Log("cube_wr: [BIND_CUBE_FACE_MIP] slot=%u va=0x%llx tt=%u w=%u face=%u mip=%u cs=0x%llx",
                                                  vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                                  vl.width, face, mip, static_cast<unsigned long long>(c.code_va));
                                }
                            }
#endif
                            vl.layer_used_mask |= static_cast<uint16_t>(1u << (face < 16u ? face : 15u));
                            vl.MarkLayerMipWritten(face, mip);
                        } else {
                            s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                                  static_cast<const CachedTexture*>(out_tex),
                                                  out_rt_slot, out_vol_slot};
                        }
                        matched = true;
                        return true;
                    };
                    for (const uint32_t vs : vol_cube_slots_) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image == VK_NULL_HANDLE || vl.gpu_va == 0ull || vl.cube_face_mip_table == nullptr) continue;
                        if (vl.format != want_storage_fmt) continue;
                        if (vl.layer_stride == 0ull && tex_gva == vl.gpu_va && base_mip == 0u &&
                            vl.width == cs_cube_side && vl.height == cs_cube_side && tic_stride > 0u) {
                            vl.layer_stride = tic_stride;
                        }
                        const uint64_t eff_stride = (vl.layer_stride != 0ull) ? vl.layer_stride : static_cast<uint64_t>(tic_stride);
                        if (eff_stride == 0ull || tex_gva < vl.gpu_va) continue;
                        const uint64_t rel = tex_gva - vl.gpu_va;
                        if (rel >= static_cast<uint64_t>(vl.array_layers) * eff_stride) continue;
                        const uint32_t face = static_cast<uint32_t>(rel / eff_stride);
                        const uint64_t in_face = rel % eff_stride;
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
                        if (target_mip != UINT32_MAX && bind_cube_face_mip(vs, face, target_mip)) {
                            if (vl.layer_stride == 0ull) vl.layer_stride = eff_stride;
                            break;
                        }
                    }
                    if (!matched && b.type == 3u && width == height && width >= 4u &&
                        (depth == 6u || depth == 12u) && tic_stride > 0u) {
                        const uint32_t cube_tt = (depth == 12u) ? 8u : 3u;
                        const uint32_t cube_d = (depth == 12u) ? 2u : 1u;
                        const int vs = FindOrAllocVolSlot(tex_gva, width, height, cube_d, cube_tt, want_storage_fmt, tic_stride, nmip_g);
                        if (vs >= 0) {
                            auto& vl = vol_pool_[vs];
                            vl.layer_stride = tic_stride;
                            const uint32_t nm_copy = std::min({vl.mip_levels, nmip_g, 8u});
                            for (uint32_t m = 0u; m < nm_copy; ++m) vl.cube_offsets[m] = static_cast<uint32_t>(cmi[m].src_offset);
                            uint64_t fb = cmi[nm_copy - 1u].src_offset + cmi[nm_copy - 1u].src_bytes;
                            if (fb > tic_stride) fb = tic_stride;
                            vl.face_bytes = fb;
                            BloomInsert(vol_va_bloom_, tex_gva);
                            const uint64_t cube_end = tex_gva + static_cast<uint64_t>(vl.array_layers) * tic_stride;
                            bool retired_rt = false;
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                if (rts.width != width || rts.height != height) continue;
                                if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                                RetireRtSlot(rs, gpu_submit_seq_ + 1ull);
                                retired_rt = true;
                            }
                            if (retired_rt) {
                                std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                rt_live_count_ = 0;
                                for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                    if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                        BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                        if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                    }
                                }
                            }
                            RebuildImageRegistry();
                            bind_cube_face_mip(static_cast<uint32_t>(vs), 0u, base_mip);
                        }
                    }
                    if (matched) continue;
                }
                const bool cs_srgb = ((tic[4] >> 22) & 1u) != 0;
                const VkFormat want_cs_vk = (b.type == 3u)
                                                ? ((b.img_format == 8u && ctx_->has_image_atomic_int64)
                                                       ? VK_FORMAT_R64_UINT
                                                       : want_storage_fmt)
                                                : TicFormatToRtVk(tic_fmt, comp_type, cs_srgb);
                const uint32_t cs_max_mip = (tic[3] >> 28) & 0xFu;
                const uint32_t cs_max_lod = (tic[7] >> 4) & 0xFu;
                const bool is_2d_mip_vol =
                    (tex_type == 1u || tex_type == 7u) && cs_max_mip > 0u &&
                    width >= 2u && height >= 2u && width <= 4096u && height <= 4096u;
                const bool use_vol_pool =
                    (tex_type == 2u || tex_type == 3u || tex_type == 5u || tex_type == 8u) ||
                    (is_2d_mip_vol && (b.type == 3u || BloomMayContain(vol_va_bloom_, tex_gva))) ||
                    ((tex_type == 1u || tex_type == 7u) && (b.type == 2u || b.type == 3u) &&
                     (BloomMayContain(vol_va_bloom_, tex_gva) || (depth == 1u && vol_pool_active_ > 0u)));
                (void)is_2d_storage;
                if (use_vol_pool) {
                    const uint32_t base_mip = tic[7] & 0xFu;
                    auto bind_vol = [&](uint32_t vs) {
                        if (b.type == 3u) {
                            const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                                vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE)
                                                   ? base_mip : 0u;
                            if (m < vol_pool_[vs].mip_levels && m < 8u) {
#ifndef MARIACHII_PUBLIC_BUILD
                                if ((vol_pool_[vs].tex_type == 3u || vol_pool_[vs].tex_type == 8u) &&
                                    vol_pool_[vs].width == 256u && m >= 2u) {
                                    static uint32_t s_cube_bv_log = 0u;
                                    if (s_cube_bv_log < 64u) {
                                        ++s_cube_bv_log;
                                        platform::Log("cube_wr: [BIND_VOL] slot=%u va=0x%llx tt=%u w=%u mip=%u cs=0x%llx",
                                                      vs, static_cast<unsigned long long>(vol_pool_[vs].gpu_va),
                                                      vol_pool_[vs].tex_type, vol_pool_[vs].width, m,
                                                      static_cast<unsigned long long>(c.code_va));
                                    }
                                }
#endif
                                vol_pool_[vs].MarkAllLayersMipWritten(m);
                            }
                            const VkFormat v_unorm = tegra::SrgbToUnormAlias(vol_pool_[vs].format);
                            if (v_unorm != VK_FORMAT_UNDEFINED && v_unorm != vol_pool_[vs].format && vol_pool_[vs].supports_storage) {
                                const CachedTexture* st_tex = GetVolSwizzledView(
                                    vol_pool_[vs],
                                    (vol_pool_[vs].mip_views[m] != VK_NULL_HANDLE) ? SurfaceViewVariant::VolMip
                                                                                   : SurfaceViewVariant::Default,
                                    m, false, 0u, tic_fmt, true, v_unorm, 0u, 0u, /*for_storage=*/true);
                                out_tex = (st_tex != nullptr) ? st_tex : fallback_tex_;
                            } else if (!vol_pool_[vs].supports_storage) {
                                out_tex = fallback_tex_;
                            } else {
                                out_tex = (vol_pool_[vs].mip_views[m] != VK_NULL_HANDLE)
                                              ? &vol_pool_[vs].mip_tex[m] : &vol_pool_[vs].tex;
                            }
                        } else {
                            const bool single_mip_2d =
                                (tex_type == 1u || tex_type == 7u) && vol_pool_[vs].mip_levels > 1u &&
                                base_mip == cs_max_lod && base_mip < vol_pool_[vs].mip_levels &&
                                base_mip < 8u && vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE;
                            const SurfaceViewVariant vv =
                                single_mip_2d
                                    ? SurfaceViewVariant::VolMip
                                    : ((tex_type == 8u && vol_pool_[vs].cube_array_view != VK_NULL_HANDLE)
                                           ? SurfaceViewVariant::CubeArray
                                           : ((tex_type == 3u && vol_pool_[vs].cube_view != VK_NULL_HANDLE)
                                                  ? SurfaceViewVariant::Cube
                                                  : SurfaceViewVariant::Default));
                            const uint32_t vmip = single_mip_2d ? base_mip : 0u;
                            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                            const CachedTexture* vtex = GetVolSwizzledView(
                                vol_pool_[vs], vv, vmip, false, cs_swizzle_bits, tic_fmt, true, want_cs_vk,
                                tic_base_mip, tic_mip_count);
                            out_tex = (vtex != nullptr) ? vtex : &vol_pool_[vs].tex;
                        }
                        vol_pool_[vs].last_used_frame = gpu_submit_seq_ + 1ull;
                        if (b.type == 3u && (b.is_written || !b.is_read)) {
                            vol_pool_[vs].last_write_frame = gpu_submit_seq_ + 1ull;
                        }
                        out_vol_slot = static_cast<int16_t>(vs);
                        matched = true;
                    };
                    if (b.type == 2u && tex_type == 3u) {
                        const uint64_t cube_cva = (image_registry_.HasAnyCpuVa() && translate_va != nullptr)
                                                      ? translate_va(tex_gva, user)
                                                      : 0ull;
                        out_tex = ResolveSingleCubeMip(
                            tic, gpu_submit_seq_ + 1ull, &out_vol_slot, true, nullptr,
                            (cube_cva >= 0x100000ull && cube_cva < 0x4000000000ull) ? cube_cva : 0ull);
                        matched = out_tex != nullptr;
                    }
                    if (!matched && BloomMayContain(vol_va_bloom_, tex_gva)) {
                        uint32_t best_vs = UINT32_MAX;
                        uint64_t best_frame = 0ull;
                        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                            if (vol_pool_[vs].image == VK_NULL_HANDLE) continue;
                            if (vol_pool_[vs].gpu_va == tex_gva &&
                                ImageRegistry::VolSlotMatchesComputeTic(
                                    vol_pool_[vs].tex_type, vol_pool_[vs].width, vol_pool_[vs].height,
                                    vol_pool_[vs].depth, tex_type, width, height, depth,
                                    vol_pool_[vs].format, want_cs_vk, tic_fmt, b.type == 3u,
                                    vol_pool_[vs].is_4bpp_mutable)) {
                                if (best_vs == UINT32_MAX || vol_pool_[vs].last_used_frame >= best_frame) {
                                    best_vs = vs;
                                    best_frame = vol_pool_[vs].last_used_frame;
                                }
                                continue;
                            }
                            if (best_vs == UINT32_MAX &&
                                vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u &&
                                vol_pool_[vs].width == 128u && vol_pool_[vs].height == 128u &&
                                tex_gva == vol_pool_[vs].gpu_va + 0x84000ull && b.type == 3u) {
                                const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                                    vol_pool_[vs].mip_views_hi[base_mip] != VK_NULL_HANDLE)
                                                       ? base_mip : 0u;
                                if (vol_pool_[vs].mip_views_hi[m] != VK_NULL_HANDLE) {
                                    if (m < vol_pool_[vs].mip_levels && m < 8u) {
                                        vol_pool_[vs].MarkLayerRangeMipWritten(6u, 6u, m);
                                    }
                                    vol_pool_[vs].last_used_frame = gpu_submit_seq_ + 1ull;
                                    vol_pool_[vs].last_write_frame = gpu_submit_seq_ + 1ull;
                                    out_tex = &vol_pool_[vs].mip_tex_hi[m];
                                    out_vol_slot = static_cast<int16_t>(vs);
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        if (!matched && best_vs != UINT32_MAX) {
                            if (tex_type == 2u && cs_block_linear) {
                                auto& v3d = vol_pool_[best_vs];
                                if (v3d.z_block_depth == 0u || v3d.z_slab_stride == 0ull) {
                                    v3d.z_block_depth = std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u);
                                }
                            }
                            bind_vol(best_vs);
                        }
                    }
                    // Route single-slice compute reads/writes targeting a layer inside an already-promoted
                    // multi-layer 2D-Array vol_pool_ target directly into that layer (zero duplicate slices).
                    if (!matched && (tex_type == 5u || tex_type == 1u) && depth == 1u && vol_pool_active_ > 0u) {
                        for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                            auto& vl = vol_pool_[vs];
                            if (vl.image == VK_NULL_HANDLE || vl.tex_type != 5u ||
                                vl.array_layers < 2u || vl.layer_stride == 0ull) continue;
                            if (vl.width != width || vl.height != height || vl.format != want_storage_fmt) continue;
                            if (tex_gva < vl.gpu_va) continue;
                            const uint64_t rel = tex_gva - vl.gpu_va;
                            if (rel >= static_cast<uint64_t>(vl.array_layers) * vl.layer_stride) continue;
                            if ((rel % vl.layer_stride) != 0ull) continue;
                            const uint32_t lyr = static_cast<uint32_t>(rel / vl.layer_stride);
                            bool allow_sub = (base_mip < vl.mip_levels);
                            if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResolvePolicy)) {
                                bool hot_ok = false;
                                uint32_t hot_dec = 0u;
                                MARIACHII_HOT_CALL_GUARDED(
                                    hot::HotSlot::ResolvePolicy, hot::HotResolveOps,
                                    hot::HotReaderId::RenderThread, should_route_vol_subslice,
                                    hot_ok, hot_dec, tex_gva, vl.gpu_va, width, height,
                                    lyr, base_mip, vl.mip_levels, (b.type == 3u) ? 1u : 0u);
                                if (hot_ok && hot_dec == 2u) allow_sub = false;
                            }
                            if (!allow_sub) continue;
                            const uint32_t m = base_mip;
                            const uint32_t mc = (b.type == 3u)
                                ? 1u
                                : ((base_mip == 0u && cs_max_lod > 0u) ? vl.mip_levels : 1u);
                            const bool as_arr = (tex_type == 5u) || (b.tex_type == 3u);
                            const CachedTexture* sv = GetOrCreateVolSubSliceView(vl, lyr, m, mc, as_arr);
                            if (sv != nullptr) {
                                vl.last_used_frame = gpu_submit_seq_ + 1ull;
                                if (b.type == 3u && m < 8u && m < vl.mip_levels) {
                                    vl.layer_used_mask |= static_cast<uint16_t>(1u << (lyr < 16u ? lyr : 15u));
                                    vl.MarkLayerMipWritten(lyr, m);
                                }
                                out_tex = sv;
                                out_vol_slot = static_cast<int16_t>(vs);
                                matched = true;
                                break;
                            }
                        }
                    }
                    // Promote multi-face cubemaps whose 2D faces live in rt_pool_ (e.g. restored history
                    // or prior render-target faces) into a vol_pool_ cubemap when sampled by compute.
                    if (!matched && b.type == 2u && (tex_type == 3u || tex_type == 8u) &&
                        width == height && width >= 4u && width <= 512u && depth >= 1u && depth <= 4u) {
                        const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                        const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_g = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                        const bool cs_cube_srgb = ((tic[4] >> 22) & 1u) != 0;
                        const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, cs_cube_srgb);
                        const uint32_t bpp_g = SurfaceFormatBpp(tic_vk_fmt);
                        TegraMipLevelInfo tmi[16]{};
                        size_t tic_stride = 0u;
                        if (bpp_g > 0u) {
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
                        }
                        if (tic_stride > 0u) {
                            const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
                            VkFormat cube_fmt = tic_vk_fmt;
                            bool found_rt_cube = false;
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                const auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                if (rts.width != width || rts.height != height) continue;
                                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                                if (((rts.rt_va - tex_gva) % tic_stride) == 0ull) {
                                    cube_fmt = rts.vk_fmt;
                                    found_rt_cube = true;
                                    break;
                                }
                            }
                            if (found_rt_cube) {
                                const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, cube_fmt, tic_stride, nmip_g);
                                if (vs >= 0) {
                                    auto& vl = vol_pool_[vs];
                                    vl.layer_stride = tic_stride;
                                    const uint32_t nm_copy = std::min({vl.mip_levels, nmip_g, 8u});
                                    for (uint32_t m = 0u; m < nm_copy; ++m) vl.cube_offsets[m] = static_cast<uint32_t>(tmi[m].src_offset);
                                    uint64_t fb = tmi[nm_copy - 1u].src_offset + tmi[nm_copy - 1u].src_bytes;
                                    if (fb > tic_stride) fb = tic_stride;
                                    vl.face_bytes = fb;
                                    bool migrated_any = false;
                                    bool retired_any = false;
                                    for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                        auto& rts = rt_pool_[rs];
                                        if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                        if (rts.width != width || rts.height != height) continue;
                                        if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, cube_fmt, tic_fmt, false,
                                                                  rts.view_r32_uint != VK_NULL_HANDLE,
                                                                  rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                                        if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                                        const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - tex_gva) / tic_stride);
                                        if (face_idx < vl.array_layers && rts.ever_rendered &&
                                            rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                                            ensure_cb();
                                            if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                                                const VkImageSubresourceRange vrng = vl.FullRange();
                                                VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                            0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                                if (ctx_->CmdClearColorImage != nullptr) {
                                                    VkClearColorValue cv{};
                                                    ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                                                }
                                                vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                            }
                                            if (rts.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                                                const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                                                VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                                                            VK_ACCESS_TRANSFER_READ_BIT, rts.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts.image, rrng};
                                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                                                rts.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                            }
                                            VkImageCopy ic{};
                                            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, face_idx, 1u};
                                            ic.extent = {width, height, 1u};
                                            ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                               vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);
                                            vl.MarkLayerMipWritten(face_idx, 0u);
                                            migrated_any = true;
                                        }
                                        RetireRtSlot(rs, gpu_submit_seq_ + 1ull);
                                        retired_any = true;
                                    }
                                    if (migrated_any) {
                                        const VkImageSubresourceRange vrng = vl.FullRange();
                                        VkImageMemoryBarrier to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                                 0, 0, nullptr, 0, nullptr, 1, &to_ro);
                                        vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    }
                                    if (retired_any) {
                                        std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                        rt_live_count_ = 0;
                                        for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                            if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                                BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                                if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                            }
                                        }
                                    }
                                    BloomInsert(vol_va_bloom_, tex_gva);
                                    RebuildImageRegistry();
                                    bind_vol(static_cast<uint32_t>(vs));
                                }
                            }
                        }
                    }
                    if (!matched && b.type == 3u && ((tex_type != 1u && tex_type != 7u) || is_2d_mip_vol)) {
                        const VkFormat vfmt = pick_storage_fmt();
                        size_t arr_stride = 0u;
                        if (tex_type == 5u && cs_block_linear) {
                            const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                            const uint32_t tws_g = (tic[3] >> 10) & 7u;
                            const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                            const uint32_t bpp_g = SurfaceFormatBpp(vfmt);
                            TegraMipLevelInfo ami[16]{};
                            if (bpp_g > 0u) {
                                ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, ami, &arr_stride);
                            }
                        }
                        const uint32_t req_mips = is_2d_mip_vol
                                                      ? (cs_max_mip + 1u)
                                                      : ((tex_type == 3u || tex_type == 8u)
                                                             ? (cs_max_mip > 0u ? (cs_max_mip + 1u) : 0u)
                                                             : 1u);
                        const uint32_t tic_bd = (tex_type == 2u)
                                                    ? std::clamp<uint32_t>(1u << ((tic[3] >> 6) & 7u), 1u, 16u)
                                                    : 1u;
                        const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, vfmt, arr_stride, req_mips, tic_bd);
                        if (vs >= 0) {
                            const uint64_t tcva = (translate_va && tex_gva >= 0x100000ull) ? translate_va(tex_gva, user) : 0ull;
                            vol_pool_[vs].cpu_va = (tcva >= 0x100000ull && tcva < 0x4000000000ull) ? tcva : 0ull;
                            if (is_2d_mip_vol && BloomMayContain(rt_va_bloom_, tex_gva)) {
                                bool unlinked_rt = false;
                                const uint32_t vbpp = SurfaceFormatBpp(vfmt);
                                for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                    auto& rt = rt_pool_[rs];
                                    if (rt.image == VK_NULL_HANDLE || rt.rt_va != tex_gva) continue;
                                    if (GobPaddedDimScore(rt.width, rt.height, width, height, vbpp) >= 256u) continue;
                                    if (!SurfaceFmtCompatible(rt.vk_fmt, rt.is_srgb, vfmt, tic_fmt, true,
                                                              rt.view_r32_uint != VK_NULL_HANDLE,
                                                              rt.view_e5b9g9r9 != VK_NULL_HANDLE)) {
                                        continue;
                                    }
                                    rt.rt_va = 0ull;
                                    rt.tex.gpu_va = 0ull;
                                    rt.tex_unorm.gpu_va = 0ull;
                                    rt.tex_e5b9g9r9.gpu_va = 0ull;
                                    rt.tex_r32_uint.gpu_va = 0ull;
                                    rt.tex_r64_uint.gpu_va = 0ull;
                                    rt.tex_rgba_storage.gpu_va = 0ull;
                                    rt.tex_srgb.gpu_va = 0ull;
                                    unlinked_rt = true;
                                }
                                if (unlinked_rt) {
                                    ++rt_struct_epoch_;
                                    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                    rt_live_count_ = 0;
                                    for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                        if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                            BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                            if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                        }
                                    }
                                }
                            }
                            if (arr_stride > 0u && vol_pool_[vs].layer_stride == 0ull) {
                                vol_pool_[vs].layer_stride = static_cast<uint64_t>(arr_stride);
                            }
                            BloomInsert(vol_va_bloom_, tex_gva);
                            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                                BloomInsert(vol_va_bloom_, tex_gva + 0x84000ull);
                            }
                            RebuildImageRegistry();
                            if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                            bind_vol(static_cast<uint32_t>(vs));
                        }
                    }
                    if (matched) {
                        if (b.type == 2u && out_tex != nullptr) {
                            s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                                  static_cast<const CachedTexture*>(out_tex),
                                                  out_rt_slot, out_vol_slot};
                        }
                        continue;
                    }
                }
                if (b.type == 3u && tex_type != 1u && tex_type != 7u) continue;
                const bool cs_img_wr = (b.type == 3u) && (b.is_written || !b.is_read);
                const bool cs_img_ro = (b.type == 3u) && b.is_read && !b.is_written;
                auto upload_guest_storage_rt = [&](uint32_t s, uint64_t* out_src_bytes) -> bool {
                    if (s >= rt_pool_active_ || rt_pool_[s].image == VK_NULL_HANDLE || fastmem_base == nullptr) {
                        return false;
                    }
                    struct SpanWrap {
                        uint64_t (*fn)(uint64_t, void*);
                        void* u;
                    } wrap{translate_va, user};
                    auto fb_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                        const auto* w = static_cast<const SpanWrap*>(u);
                        if (out_c) *out_c = 0x1000ull - (gva & 0xFFFull);
                        return w->fn(gva, w->u);
                    };
                    const TextureMapping tmap{
                        fastmem_base,
                        translate_span ? translate_span : +fb_span,
                        translate_span ? user : static_cast<void*>(&wrap),
                        capture_reads_
                    };
                    const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws = (tic[3] >> 10) & 7u;
                    const uint32_t lin_pitch = (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u))
                                                   ? ((tic[3] & 0xFFFFu) << 5)
                                                   : 0u;
                    const bool maxwell_gob =
                        (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                    ensure_cb();
                    bool st_full = false;
                    bool ok = tex_cache_.UploadGuest2DToImage(
                        upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                        cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                        tmap, &st_full, out_src_bytes);
                    if (!ok && st_full && cb_open) {
                        flush_cb();
                        ensure_cb();
                        st_full = false;
                        ok = tex_cache_.UploadGuest2DToImage(
                            upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                            VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                            cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                            tmap, &st_full, out_src_bytes);
                    }
                    return ok;
                };
                auto guest_range_dirty = [&](uint64_t gva, uint64_t span_bytes) -> bool {
                    if (!HasDirtyPageTracking() || span_bytes == 0ull) return true;
                    uint64_t done = 0ull;
                    while (done < span_bytes) {
                        uint64_t contig = 0ull;
                        const uint64_t cpu = translate_span
                                                 ? translate_span(gva + done, &contig, user)
                                                 : translate_va(gva + done, user);
                        if (!translate_span) contig = 0x1000ull - ((gva + done) & 0xFFFull);
                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                            const uint64_t take = (span_bytes - done < contig) ? (span_bytes - done) : contig;
                            if (IsDirtyPageRange(cpu, take)) return true;
                            done += take;
                        } else {
                            const uint64_t step = 0x1000ull - ((gva + done) & 0xFFFull);
                            done += (span_bytes - done < step) ? (span_bytes - done) : step;
                        }
                    }
                    return false;
                };
                {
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
                    SurfaceMatch sm = image_registry_.Find(sq);
                    if (!sm.matched && image_registry_.HasAnyCpuVa() && translate_va != nullptr) {
                        const uint64_t tcva = translate_va(tex_gva, user);
                        if (tcva >= 0x100000ull && tcva < 0x4000000000ull) {
                            sm = image_registry_.FindByCpuVa(tcva, sq);
                        }
                    }
                    if (sm.matched && (b.type != 3u || sm.kind == SurfaceKind::Rt)) {
                        if (b.type == 3u && sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_) {
                            auto& rts = rt_pool_[sm.slot];
                            const uint32_t bpp = VkFormatTexelBpp(rts.vk_fmt);
                            const uint32_t align_px = (height == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : 16u;
                            const uint32_t w_gob = ((width + align_px - 1u) / align_px) * align_px;
                            if (height == 1u && width >= 1u && width < rts.width && rts.height == 1u &&
                                rts.width <= w_gob &&
                                EnsureRtSlotSize(sm.slot, width, height, rts.vk_fmt, /*allow_pool_evict=*/false)) {
                                rts.last_used_frame = gpu_submit_seq_ + 1ull;
                                rts.MarkRendered(gpu_submit_seq_ + 1ull);
                                RebuildImageRegistry();
                                if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                            }
                            if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                                const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                                const uint32_t min_row = rts.width * VkFormatTexelBpp(rts.vk_fmt);
                                if (lin_pitch >= min_row && min_row > 0u) {
                                    rts.linear_pitch = lin_pitch;
                                }
                            }
                            const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                            if (cs_img_wr) {
                                rts.cpu_seeded_storage = false;
                                rts.cpu_seed_dirty = false;
                            } else if (cs_img_ro && rts.cpu_seeded_storage &&
                                       (rts.cpu_seed_dirty || rts.cpu_seed_frame != cur_cs_frame)) {
                                const uint64_t check_bytes = (rts.cpu_seed_bytes > 0ull)
                                                                 ? rts.cpu_seed_bytes
                                                                 : rts.PayloadBytes();
                                const uint64_t dp_win = use_dirty_ring_ ? 2ull : 1ull;
                                const bool dp_valid = HasDirtyPageTracking() &&
                                                      rts.cpu_seed_frame != 0ull &&
                                                      (rts.cpu_seed_frame + dp_win >= cur_cs_frame);
                                if (rts.cpu_seed_dirty || !dp_valid || guest_range_dirty(tex_gva, check_bytes)) {
                                    uint64_t src_bytes = rts.cpu_seed_bytes;
                                    if (upload_guest_storage_rt(sm.slot, &src_bytes)) {
                                        rts.cpu_seed_bytes = src_bytes;
                                        rts.cpu_seed_frame = cur_cs_frame;
                                        rts.cpu_seed_dirty = false;
                                    }
                                } else {
                                    rts.cpu_seed_frame = cur_cs_frame;
                                }
                            }
                        } else if (b.type == 2u && sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_) {
                            auto& rts = rt_pool_[sm.slot];
                            const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                            if (rts.cpu_seeded_storage &&
                                (rts.cpu_seed_dirty || rts.cpu_seed_frame != cur_cs_frame)) {
                                const uint64_t check_bytes = (rts.cpu_seed_bytes > 0ull)
                                                                 ? rts.cpu_seed_bytes
                                                                 : rts.PayloadBytes();
                                const uint64_t dp_win = use_dirty_ring_ ? 2ull : 1ull;
                                const bool dp_valid = HasDirtyPageTracking() &&
                                                      rts.cpu_seed_frame != 0ull &&
                                                      (rts.cpu_seed_frame + dp_win >= cur_cs_frame);
                                if (rts.cpu_seed_dirty || !dp_valid || guest_range_dirty(tex_gva, check_bytes)) {
                                    uint64_t src_bytes = rts.cpu_seed_bytes;
                                    if (upload_guest_storage_rt(sm.slot, &src_bytes)) {
                                        rts.cpu_seed_bytes = src_bytes;
                                        rts.cpu_seed_frame = cur_cs_frame;
                                        rts.cpu_seed_dirty = false;
                                    }
                                } else {
                                    rts.cpu_seed_frame = cur_cs_frame;
                                }
                            }
                        }
                        const CachedTexture* cs_crop_tex = nullptr;
                        if (b.type == 2u && sm.kind == SurfaceKind::Rt && sm.slot < kMaxRtSlots &&
                            (tex_type == 1u || tex_type == 7u) && width >= 16u && height >= 16u &&
                            width <= rt_pool_[sm.slot].width && height <= rt_pool_[sm.slot].height &&
                            (width < rt_pool_[sm.slot].width || height < rt_pool_[sm.slot].height)) {
                            cs_crop_tex = TryResolveRtSubCropTexture(
                                sm.slot, width, height, sm.view, cs_swizzle_bits, tic_fmt,
                                b.tex_type == 3u, gpu_submit_seq_ + 1ull, c.before_pass_index, passes);
                        }
                        if (cs_crop_tex != nullptr) {
                            out_tex = cs_crop_tex;
                            out_rt_slot = static_cast<int16_t>(sm.slot);
                            matched = true;
                        } else {
                            const uint32_t cs_reg_ct = (sm.kind == SurfaceKind::Depth)
                                                           ? tegra::TicSampledCompType(tic[0]) : comp_type;
                            uint32_t tic_base_mip = 0u, tic_mip_count = 0u;
                            DecodeTicMipRange(tic, tex_type, tic_base_mip, tic_mip_count);
                            const CachedTexture* reg_tex =
                                (b.type == 2u)
                                    ? ResolveRegistryMatchSwizzled(sm, cs_swizzle_bits, tic_fmt, cs_reg_ct,
                                                                   gpu_submit_seq_ + 1ull, /*allow_create=*/true,
                                                                   b.tex_type == 3u, UINT32_MAX, want_cs_vk,
                                                                   tic_base_mip, tic_mip_count)
                                    : ResolveRegistryMatch(sm, gpu_submit_seq_ + 1ull);
                            if (reg_tex != nullptr) {
                                out_tex = reg_tex;
                                if (sm.kind == SurfaceKind::Rt) out_rt_slot = static_cast<int16_t>(sm.slot);
                                else if (sm.kind == SurfaceKind::Vol) out_vol_slot = static_cast<int16_t>(sm.slot);
                                const bool is_seeded_rt =
                                    (sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_ &&
                                     rt_pool_[sm.slot].cpu_seeded_storage);
                                if ((b.type == 2u || b.type == 3u) && !is_seeded_rt) {
                                    s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch,
                                                          reg_tex, out_rt_slot, out_vol_slot};
                                }
                                matched = true;
                            }
                        }
                    }
                }
                if (!matched && b.type == 3u) {
                    uint32_t s = kMaxRtSlots;
                    for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                        if (rt_pool_[cand].rt_va == 0 && rt_pool_[cand].image == VK_NULL_HANDLE) {
                            s = cand;
                            break;
                        }
                    }
                    if (s == kMaxRtSlots && rt_pool_active_ < kMaxRtSlots - 11u) {
                        s = rt_pool_active_++;
                    }
                    if (s == kMaxRtSlots) {
                        // Pool full: evict oldest idle slot (prefer non-compact over compact baked GPU results).
                        uint64_t oldest = UINT64_MAX;
                        uint64_t compact_oldest = UINT64_MAX;
                        uint32_t compact = kMaxRtSlots;
                        const uint64_t cur_cs_f = gpu_submit_seq_ + 1ull;
                        for (uint32_t cand = 1u; cand < kMaxRtSlots - 11u; ++cand) {
                            if (rt_pool_[cand].last_used_frame == cur_cs_f) continue;
                            if (rt_pool_[cand].CompactGpuResult()) {
                                if (rt_pool_[cand].last_used_frame < compact_oldest) {
                                    compact_oldest = rt_pool_[cand].last_used_frame;
                                    compact = cand;
                                }
                            } else if (rt_pool_[cand].last_used_frame < oldest) {
                                oldest = rt_pool_[cand].last_used_frame;
                                s = cand;
                            }
                        }
                        if (s == kMaxRtSlots) s = compact;
                        if (s < kMaxRtSlots - 11u) {
                            RetireRtSlot(s, rt_pool_[s].last_used_frame);
                        } else {
                            static uint32_t s_cs_rt_drop_logs = 0u;
                            if (s_cs_rt_drop_logs < 8u) {
                                ++s_cs_rt_drop_logs;
                                platform::Log("gpu_rec: WARN compute storage RT pool full (active=%u/%u) dropping va=0x%llx %ux%u",
                                              rt_pool_active_, kMaxRtSlots - 11u,
                                              static_cast<unsigned long long>(tex_gva), width, height);
                            }
                        }
                    }
                    if (s < kMaxRtSlots - 11u &&
                        EnsureRtSlotSize(s, width, height, want_storage_fmt, /*allow_pool_evict=*/false)) {
                        const uint64_t cur_cs_frame = gpu_submit_seq_ + 1ull;
                        rt_pool_[s].rt_va = tex_gva;
                        const uint64_t cs_cva = (translate_va != nullptr && tex_gva >= 0x100000ull)
                                                    ? translate_va(tex_gva, user)
                                                    : 0ull;
                        rt_pool_[s].rt_cpu_va = (cs_cva >= 0x100000ull && cs_cva < 0x4000000000ull) ? cs_cva : 0ull;
                        rt_pool_[s].last_used_frame = cur_cs_frame;
                        rt_pool_[s].MarkRendered(cur_cs_frame);
                        rt_pool_[s].cpu_seeded_storage = false;
                        rt_pool_[s].cpu_seed_dirty = false;
                        rt_pool_[s].cpu_seed_frame = 0;
                        rt_pool_[s].cpu_seed_bytes = 0;
                        if (cs_block_linear) {
                            uint32_t cs_bh = 1u << std::min<uint32_t>((tic[3] >> 3) & 7u, 4u);
                            while (cs_bh > 1u && height <= (cs_bh >> 1) * 8u) cs_bh >>= 1;
                            rt_pool_[s].bl_bh_gobs = static_cast<uint8_t>(cs_bh);
                            rt_pool_[s].bl_maxwell_gob = (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u));
                        }
                        if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                            const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                            const uint32_t min_row = width * VkFormatTexelBpp(want_storage_fmt);
                            if (lin_pitch >= min_row && min_row > 0u) {
                                rt_pool_[s].linear_pitch = lin_pitch;
                            }
                        }
                        // Only seed fresh compute storage images from guest RAM when the shader
                        // actually reads them. Write-only images stay UNDEFINED and are cleared
                        // deterministically before dispatch so recycled heap bytes (e.g. stale
                        // FP16 NaNs) never leak into unwritten quadrants.
                        const bool want_seed = b.is_read;
                        if (want_seed) {
                            uint64_t src_bytes = 0ull;
                            if (upload_guest_storage_rt(s, &src_bytes) && cs_img_ro) {
                                rt_pool_[s].cpu_seeded_storage = true;
                                rt_pool_[s].cpu_seed_frame = cur_cs_frame;
                                rt_pool_[s].cpu_seed_bytes = src_bytes;
                            }
                        }
                        rt_pool_[s].tex.gpu_va = tex_gva;
                        rt_pool_[s].tex_unorm.gpu_va = tex_gva;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = tex_gva;
                        rt_pool_[s].tex_r32_uint.gpu_va = tex_gva;
                        rt_pool_[s].tex_r64_uint.gpu_va = tex_gva;
                        rt_pool_[s].tex_rgba_storage.gpu_va = tex_gva;
                        rt_pool_[s].tex_srgb.gpu_va = tex_gva;
                        out_tex = (b.img_format == 8u && rt_pool_[s].view_r64_uint != VK_NULL_HANDLE)
                                      ? &rt_pool_[s].tex_r64_uint
                                      : &rt_pool_[s].tex;
                        out_rt_slot = static_cast<int16_t>(s);
                        BloomInsert(rt_va_bloom_, tex_gva);
                        if (rt_live_count_ < kMaxRtSlots) {
                            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
                        }
                        RebuildImageRegistry();
                        if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                        matched = true;
                    }
                }
                if (!matched && b.type == 2u) {
                    const bool srgb = ((tic[4] >> 22) & 1u) != 0;
                    const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                    if (!gpu_written_ssbo_indices_.empty() && tex_gva >= 0x100000ull) {
                        MarkComputeTexAliasRange(tex_gva, 4096ull, fastmem_base, translate_va, user);
                    }
                    const uint32_t min_mip = tic[7] & 0xFu;
                    const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
                    const bool maxwell_gob =
                        (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                    const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                          ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                          ((srgb ? 1ull : 0ull) << 10) |
                                          ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                          ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                          ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                          ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                          ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                          ((maxwell_gob ? 1ull : 0ull) << 52);
                    const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
                    const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
                    const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
                    const uint32_t tws = (tic[3] >> 10) & 7u;
                    const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                               ? ((tic[3] & 0xFFFFu) << 5)
                                               : 0u;
                    const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
                    bool promoted_gpu_bc = false;
                    if (const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                            tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                            bh_gobs, tws, max_mip, gpu_submit_seq_ + 1ull, c.before_pass_index)) {
                        out_tex = bc_tex;
                        promoted_gpu_bc = true;
                    }
                    const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                                  (width > 4096u || height > 4096u ||
                                                   static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
                    bool promoted_gpu_z16 = false;
                    if (!promoted_gpu_bc && tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                        width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
                        uint64_t z0_contig = 0;
                        const uint64_t z0_cpu = translate_span(tex_gva, &z0_contig, user);
                        bool z0_zero = true;
                        if (z0_cpu >= 0x100000ull && z0_cpu < 0x4000000000ull && z0_contig >= 256u) {
                            const uint8_t* zp = fastmem_base + z0_cpu;
                            const size_t chk = z0_contig < 4096u ? static_cast<size_t>(z0_contig) : 4096u;
                            for (size_t k = 0; k < chk; ++k) {
                                if (zp[k] != 0u) { z0_zero = false; break; }
                            }
                        }
                        if (z0_zero) {
                            const uint32_t gm = (max_mip + 1u <= 8u) ? (max_mip + 1u) : 8u;
                            uint32_t moffs[8]{};
                            uint64_t cur_off = 0;
                            for (uint32_t m = 0; m < gm; ++m) {
                                moffs[m] = static_cast<uint32_t>(cur_off);
                                const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                                const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                                uint32_t mbh = bh_gobs;
                                while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
                                const uint64_t gx = (static_cast<uint64_t>(mw) * 2ull + 63ull) / 64ull;
                                const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
                                cur_off += gx * by * mbh * 512ull;
                            }
                            const uint64_t aln = 512ull * bh_gobs * (1ull << (tws & 7u));
                            const uint64_t lstride = (cur_off + aln - 1ull) & ~(aln - 1ull);
                            ensure_cb();
                            const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                            if (gds >= 0) {
                                depth_pool_[gds].last_used_frame = gpu_submit_seq_ + 1ull;
                                out_tex = &depth_pool_[gds].tex_array;
                                promoted_gpu_z16 = true;
                            }
                        }
                    }
                    const uint64_t t_tc0 = prof_comp ? TexProfNowNs() : 0ull;
                    if (promoted_gpu_bc || promoted_gpu_z16) {
                    } else if (is_sparse_array && translate_span != nullptr) {
                        if (prof_comp) ++pn_tex_sparse;
                        const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                        const CachedTexture* up = existing;
                        if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                            ensure_cb();
                            bool staging_full = false;
                            bool retried = false;
                            for (;;) {
                                const auto before = tex_cache_.GetFrameUploadStats().uploads;
                                up = tex_cache_.UploadSparseArrayFromTic(
                                    upload_cb_, tex_gva, fastmem_base, translate_span, user,
                                    width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                                    comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                                if (!staging_full || !cb_open) break;
                                if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                                    platform::Log("tex_cache: array layer exceeds staging capacity");
                                    break;
                                }
                                flush_cb();
                                ensure_cb();
                                retried = true;
                            }
                        }
                        const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                        const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                        if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                            tex_cache_.Ensure2dArrayView(eff);
                        }
                        apply_cs_min_lod_clamp(eff);
                        out_tex = eff;
                    } else {
                        const uint32_t cs_max_3d = (ctx_ && ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
                        const bool is_cs_bl_3d_cand =
                            (tex_type == 2u && depth >= 2u &&
                             width <= cs_max_3d && height <= cs_max_3d && depth <= cs_max_3d &&
                             block_linear && !TextureCache::IsAstcTicFormat(tic_fmt) &&
                             translate_span != nullptr);
                        const CachedTexture* cached = tex_cache_.Find(tex_gva, width, height, vkey);
                        bool handled_sparse_3d = false;
                        if (is_cs_bl_3d_cand) {
                            bool route_sparse_3d = false;
                            bool all_unmapped_3d = false;
                            if (cached != nullptr) {
                                route_sparse_3d = (cached->sparse_vol_idx >= 0);
                            } else {
                                uint64_t p0_contig = 0ull;
                                const uint64_t p0_cpu = translate_span(tex_gva, &p0_contig, user);
                                const bool p0_unmapped =
                                    (p0_cpu < 0x100000ull || p0_cpu >= 0x4000000000ull || p0_contig == 0ull);
                                uint64_t lin_b = 0ull, src_b = 0ull;
                                if (TextureCache::EstimateVolumeBytes(width, height, depth, tic_fmt, comp_type, srgb,
                                                                      bh_gobs, bd_gobs, tws, max_mip, &lin_b, &src_b)) {
                                    if (p0_unmapped) {
                                        if (TextureCache::ProbeGuestRangeMapped(tex_gva, src_b, translate_span, user)) {
                                            route_sparse_3d = true;
                                        } else {
                                            all_unmapped_3d = true;
                                        }
                                    } else if (lin_b > 8ull * 1024ull * 1024ull &&
                                               TextureCache::ProbeGuestRangeHasHole(tex_gva, src_b, p0_contig, translate_span, user)) {
                                        route_sparse_3d = true;
                                    }
                                } else if (p0_unmapped) {
                                    all_unmapped_3d = true;
                                }
                            }
                            if (all_unmapped_3d) {
                                handled_sparse_3d = true;
                            } else if (route_sparse_3d) {
                                if (prof_comp) ++pn_tex_sparse;
                                const CachedTexture* up = cached;
                                if (cached == nullptr || tex_cache_.NeedsSparseRefresh(cached)) {
                                    ensure_cb();
                                    bool staging_full = false;
                                    bool retried = false;
                                    for (;;) {
                                        const auto before = tex_cache_.GetFrameUploadStats().uploads;
                                        up = tex_cache_.UploadSparse3DFromTic(
                                            upload_cb_, tex_gva, fastmem_base, translate_span, user,
                                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, bd_gobs,
                                            swizzle_bits, comp_type, max_mip, min_mip, tws, res_max_mip,
                                            &staging_full, maxwell_gob, capture_reads_);
                                        if (!staging_full || !cb_open) break;
                                        if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                                            platform::Log("tex_cache: sparse 3D volume exceeds staging capacity");
                                            break;
                                        }
                                        flush_cb();
                                        ensure_cb();
                                        retried = true;
                                    }
                                }
                                const CachedTexture* fail_fb = (neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_;
                                const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                                apply_cs_min_lod_clamp(eff);
                                out_tex = eff;
                                if (b.type == 2u && up != nullptr && up->view != VK_NULL_HANDLE) {
                                    s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                                }
                                handled_sparse_3d = true;
                            }
                        }
                        if (!handled_sparse_3d && cached != nullptr) {
                            if (cached->track_cpu_dirty) {
                                const uint64_t fcpu = translate_va(tex_gva, user);
                                const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
                                const uint8_t* pitch_src = has_src ? (fastmem_base + fcpu) : nullptr;
                                uint32_t dy0 = 0, dy1 = 0;
                                if ((has_src || (cached->pitch_non_contig && translate_span != nullptr)) &&
                                    tex_cache_.CheckDirtyPitchR8(*cached, pitch_src, &dy0, &dy1, fastmem_base, translate_span, user)) {
                                    ensure_cb();
                                    bool st_full = false;
                                    if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                                       fastmem_base, translate_span, user) &&
                                        st_full && cb_open) {
                                        flush_cb();
                                        ensure_cb();
                                        tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, pitch_src, dy0, dy1, &st_full,
                                                                      fastmem_base, translate_span, user);
                                    }
                                }
                            } else {
                                const uint32_t cur_cs_f = static_cast<uint32_t>(gpu_submit_seq_);
                                if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                                    cached->created_frame != cur_cs_f) {
                                    // ResolveComputeDispatches runs BEFORE MarkCpuDirtyEntries for cur_cs_f,
                                    // so warm textures legitimately have last_dirty_check_frame == cur_cs_f - 1.
                                    // Only cold textures skipped by MarkCpuDirtyEntries have +1 < cur_cs_f.
                                    if (cached->last_dirty_check_frame == UINT32_MAX ||
                                        cached->last_dirty_check_frame + 1u < cur_cs_f) {
                                        const uint32_t since_f = (cached->last_dirty_check_frame != UINT32_MAX)
                                                                     ? cached->last_dirty_check_frame
                                                                     : cached->created_frame;
                                        if (HasDirtyPageTracking() && use_dirty_ring_ &&
                                            cached->hash_bytes > 0u && cached->hash_bytes <= (256u << 20) &&
                                            !WasGvaRangeDirtySince(tex_gva, cached->hash_bytes, since_f,
                                                                   translate_span, translate_va, user)) {
                                            cached->last_dirty_check_frame = cur_cs_f;
                                        } else {
                                            cached->cpu_dirty_pending = 1u;
                                        }
                                    } else if (HasDirtyPageTracking() &&
                                               cached->hash_bytes > 0u && cached->hash_bytes <= 32u * 1024u * 1024u) {
                                        uint64_t c_contig = 0ull;
                                        const uint64_t c_cpu = translate_span ? translate_span(tex_gva, &c_contig, user)
                                                                              : translate_va(tex_gva, user);
                                        if (c_cpu >= 0x100000ull && c_cpu < 0x4000000000ull &&
                                            IsDirtyPageRange(c_cpu, (c_contig > 0ull && c_contig < cached->hash_bytes)
                                                                        ? c_contig
                                                                        : static_cast<uint64_t>(cached->hash_bytes))) {
                                            if (!tex_cache_.CheckDemotedDirtyFast(cached, cur_cs_f, fastmem_base, cur_tlb_epoch_)) {
                                                cached->cpu_dirty_pending = 1u;
                                            }
                                        }
                                    }
                                }
                                if (cached->cpu_dirty_pending) {
                                    if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                                        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                                        cached = nullptr;
                                    } else {
                                        cached->last_dirty_check_frame = cur_cs_f;
                                    }
                                }
                            }
                        }
                        if (!handled_sparse_3d && cached != nullptr) {
                            const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                                tex_cache_.Ensure2dArrayView(eff);
                            }
                            apply_cs_min_lod_clamp(eff);
                            out_tex = eff;
                            if (b.type == 2u) {
                                s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                            }
                        } else if (!handled_sparse_3d) {
                        uint64_t tex_contig = 0;
                        const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                                : translate_va(tex_gva, user);
                        if (tex_cpu >= 0x100000ull && tex_cpu < 0x4000000000ull) {
                            ensure_cb();
                            bool staging_full = false;
                            const CachedTexture* up = tex_cache_.UploadFromTic(
                                upload_cb_, tex_gva, fastmem_base + tex_cpu,
                                width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                {fastmem_base, translate_span, user, capture_reads_});
                            if (up == nullptr && staging_full && cb_open) {
                                flush_cb();
                                ensure_cb();
                                up = tex_cache_.UploadFromTic(
                                    upload_cb_, tex_gva, fastmem_base + tex_cpu,
                                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                    {fastmem_base, translate_span, user, capture_reads_});
                            }
                            const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                                tex_cache_.Ensure2dArrayView(eff);
                            }
                            out_tex = eff;
                            if (b.type == 2u && up != nullptr && up->view != VK_NULL_HANDLE) {
                                s_cs_tic[cs_tslot] = {cs_tic_pool_key, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                            }
                        }
                        }
                    }
                    if (prof_comp) { pc_tex_cache += TexProfNowNs() - t_tc0; ++pn_tex_cache; }
                }
                } // end for (ai)
            }
        }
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
        flush_cb();
    }
}

} // namespace mariachii::gpu
