// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder_resolve_internal.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_surfaces_inl.h"
#include "platform/ps5/log.h"

namespace mariachii::gpu {

// Per-call inputs shared by compute preflight and the serial fallback.
// Neither the precompiled shaders nor the descriptor caches change ownership.
struct ParallelRecorder::ComputeResolveState {
    const uint8_t* fastmem_base;
    std::vector<ComputeDispatchPacket>& computes;
    uint64_t (*translate_va)(uint64_t, void*);
    void* user;
    bool defer_gw_sync;
    uint64_t ring_base;
    uint64_t ring_end;
    const uint8_t* ring_cpu;
    bool prof_comp;
    uint32_t cur_cs_frame32;
};

struct ParallelRecorder::ComputeWorkerBatch {
    struct PrecompiledCs {
        uint64_t code_va = 0;
        uint64_t wg_key = 0;
        uint32_t shared_mem = 0;
        uint64_t cs_cpu = 0;
        shader::ShaderEnvContext env_ctx{};
        shader::Switch2SpirvOutput out{};
        bool consumed = false;
    };

    TranslateSpanWorkerFn translate_span_ts;
    uint64_t cur_cs_seq;
    std::vector<PrecompiledCs>& precompiled_cs;
    uint64_t ubo_cap_cs;
    uint32_t& pn_par_full;
    uint32_t& pn_par_part;
    uint64_t& pc_par_ns;
};

// The original cache arrays stay function-static in the coordinator. Each
// dispatch borrows the same scratch and profiling counters on the serial thread.
struct ParallelRecorder::ComputeBindingState {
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
    static constexpr uint32_t kCsSsboSets = 4096u;
    struct CsSpanProbeSlot {
        uint64_t gva;
        uint64_t tlb_ep;
        const uint8_t* fastmem;
        uint64_t total_c;
        uint8_t is_wr;
    };
    static constexpr uint32_t kCsSpanProbeSlots = 4096u;

    struct Tables {
        CsTscSlot (&s_cs_tsc)[1024];
        CsSsboSlot (&s_cs_ssbo)[kCsSsboSets][2];
        uint8_t (&s_cs_ssbo_rr)[kCsSsboSets];
        CsTicSlot (&s_cs_tic)[2048];
        uint32_t& s_cs_epoch;
        uint32_t& s_cs_tic_epoch;
        CsSpanProbeSlot (&s_cs_span_probe)[kCsSpanProbeSlots];
    } tables;

    struct Profile {
        uint64_t& pc_ssbo_hit;
        uint64_t& pc_ssbo_probe;
        uint64_t& pc_ssbo_res;
        uint64_t& pc_tex_cache;
        uint32_t& pn_ssbo_hit;
        uint32_t& pn_ssbo_probe;
        uint32_t& pn_ssbo_res;
        uint32_t& pn_tex_cache;
        uint32_t& pn_tex_sparse;
    } profile;

    struct Scratch {
        uint8_t*& cs_ephem_cpu;
        uint64_t& cs_ephem_gpu;
        uint32_t& cs_ephem_rem;
        uint64_t& last_ind_pg;
        uint64_t& last_ind_cpu;
        uint64_t (&cb_tr_gva)[8];
        uint64_t (&cb_tr_cpu)[8];
        uint64_t (&cb_tr_contig)[8];
        std::vector<std::pair<uint32_t, uint8_t>>& bda_span_targets;
    } scratch;

    struct Translation {
        TranslateSpanFn translate_span;
        const std::vector<PassBatch>* passes;
        bool& cb_open;
        uint64_t& last_cs_tic_contig;
        uint64_t& last_cs_tsc_contig;
        uint64_t cs_tlb_ep;
    } translation;
};

struct ParallelRecorder::ComputeBindingPacket {
    struct SerialRead { uint64_t gva; uint32_t size; uint8_t bi; };

    ComputeDispatchPacket& c;
    uint32_t ci;
    uint8_t par_mode;
    const shader::CompiledPipeline* cp;
    uint64_t par_res_lo;
    uint64_t par_res_hi;
    bool has_tic;
    bool has_tsc;
    uint64_t tic_pool_cpu;
    uint64_t tsc_pool_cpu;
    const TicTscSnapView* cs_snap_view;
    uint16_t cs_tic_snap_id;
    uint16_t cs_tsc_snap_id;
    uint64_t cs_tic_pool_key;
    uint64_t cs_tsc_pool_key;
    SerialRead (&serial_reads)[kMaxShaderBindings];
    uint32_t& serial_read_count;
};

inline void ParallelRecorder::ApplyComputeWriter(ComputeResolveState& frame, PersistentSsboEntry& ge,
                                                 uint32_t gidx, uint32_t cs_idx) {
    auto& computes = frame.computes;
    const uint32_t cur_cs_frame32 = frame.cur_cs_frame32;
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
}

inline int32_t ParallelRecorder::MarkComputeWrite(ComputeResolveState& frame, uint64_t gva,
                                                  uint32_t cs_idx, int32_t hint_idx) {
    if (hint_idx >= 0 && static_cast<size_t>(hint_idx) < ssbo_entries_.size()) {
        auto& ge = ssbo_entries_[static_cast<size_t>(hint_idx)];
        if (ge.gpu_written && ge.host_va[0] != 0 && resolve_internal::GwPointInRange(gva, ge.guest_va, ge.size)) {
            ApplyComputeWriter(frame, ge, static_cast<uint32_t>(hint_idx), cs_idx);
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
                    ApplyComputeWriter(frame, ge, r.entry_idx, cs_idx);
                    return static_cast<int32_t>(r.entry_idx);
                }
            }
        }
    }
    return -1;
}

} // namespace mariachii::gpu
