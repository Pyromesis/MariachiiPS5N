// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/parallel_recorder.h"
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

void Stage1FrontEnd::QueueMacroWord(uint32_t method, uint32_t value, uint32_t subch, uint64_t param_gva, bool from_indirect) {
    if ((method & 1u) == 0 || (pending_macro_method_ != 0 && subch != pending_macro_subch_)) {
        if (pending_macro_method_ != 0) FlushPendingMacro();
        pending_macro_method_ = method;
        pending_macro_subch_ = subch;
        if (__builtin_expect(pending_macro_has_gva_, 0)) {
            pending_macro_p0_gva_ = 0;
            pending_macro_p1_gva_ = 0;
            pending_macro_p4_gva_ = 0;
            pending_macro_p5_gva_ = 0;
            pending_macro_p0_indirect_ = false;
            pending_macro_p1_indirect_ = false;
            pending_macro_p4_indirect_ = false;
            pending_macro_p5_indirect_ = false;
            pending_macro_has_gva_ = false;
        }
    }
    if (pending_macro_method_ != 0 && pending_macro_count_ < 4096u) {
        if (__builtin_expect(from_indirect && param_gva != 0, 0)) {
            pending_macro_has_gva_ = true;
            if (pending_macro_count_ == 0u) {
                pending_macro_p0_gva_ = param_gva;
                pending_macro_p0_indirect_ = from_indirect;
            } else if (pending_macro_count_ == 1u) {
                pending_macro_p1_gva_ = param_gva;
                pending_macro_p1_indirect_ = from_indirect;
            } else if (pending_macro_count_ == 4u && from_indirect) {
                pending_macro_p4_gva_ = param_gva;
                pending_macro_p4_indirect_ = true;
            } else if (pending_macro_count_ == 5u && from_indirect) {
                pending_macro_p5_gva_ = param_gva;
                pending_macro_p5_indirect_ = true;
            }
        }
        pending_macro_buf_[pending_macro_count_++] = value;
    }
}

void Stage1FrontEnd::QueueMacroWords(uint32_t method, const uint32_t* values, size_t count, uint32_t subch, uint64_t param_gva, bool from_indirect) {
    if ((method & 1u) == 0 || (pending_macro_method_ != 0 && subch != pending_macro_subch_)) {
        if (pending_macro_method_ != 0) FlushPendingMacro();
        pending_macro_method_ = method;
        pending_macro_subch_ = subch;
        if (__builtin_expect(pending_macro_has_gva_, 0)) {
            pending_macro_p0_gva_ = 0;
            pending_macro_p1_gva_ = 0;
            pending_macro_p4_gva_ = 0;
            pending_macro_p5_gva_ = 0;
            pending_macro_p0_indirect_ = false;
            pending_macro_p1_indirect_ = false;
            pending_macro_p4_indirect_ = false;
            pending_macro_p5_indirect_ = false;
            pending_macro_has_gva_ = false;
        }
    }
    if (pending_macro_method_ != 0 && count > 0) {
        const size_t avail = pending_macro_count_ < 4096u ? (4096u - pending_macro_count_) : 0u;
        const size_t take = count < avail ? count : avail;
        if (__builtin_expect(from_indirect && param_gva != 0 && take > 0u, 0)) {
            pending_macro_has_gva_ = true;
            const uint32_t start = pending_macro_count_;
            const uint32_t end = start + static_cast<uint32_t>(take);
            if (start == 0u) {
                pending_macro_p0_gva_ = param_gva;
                pending_macro_p0_indirect_ = from_indirect;
            }
            if (start <= 1u && 1u < end) {
                pending_macro_p1_gva_ = param_gva + static_cast<uint64_t>(1u - start) * 4ull;
                pending_macro_p1_indirect_ = from_indirect;
            }
            if (from_indirect && start <= 4u && 4u < end) {
                pending_macro_p4_gva_ = param_gva + static_cast<uint64_t>(4u - start) * 4ull;
                pending_macro_p4_indirect_ = true;
            }
            if (from_indirect && start <= 5u && 5u < end) {
                pending_macro_p5_gva_ = param_gva + static_cast<uint64_t>(5u - start) * 4ull;
                pending_macro_p5_indirect_ = true;
            }
        }
        if (take > 0) {
            std::memcpy(pending_macro_buf_ + pending_macro_count_, values, take * sizeof(uint32_t));
            pending_macro_count_ += static_cast<uint32_t>(take);
        }
    }
}

void Stage1FrontEnd::EnqueueComputeQmd(const uint32_t qmd[64], bool force_barrier) {
    if (ubo_ring_ == nullptr || gpu_va_fn_ == nullptr) return;
    channels_[cur_channel_].producer_mask |= kProdGpuSsboWrite;
    wfi_pending_ = false;
    const uint64_t tp_q0 = prof_frame_ ? platform::NowNs() : 0ull;
    struct QmdProfGuard {
        Stage1FrontEnd* s; uint64_t t0;
        ~QmdProfGuard() { if (t0 != 0ull) { s->prof_qmd_ns_ += platform::NowNs() - t0; ++s->prof_qmd_cnt_; } }
    } qmd_prof{this, tp_q0};
    const bool maxwell_comp = IsMaxwellCompute();
    uint64_t indirect_gpu_va = 0ull;
    uint32_t grid0 = 0u, grid1 = 0u, grid2 = 0u;
    if ((qmd[12] & 0xFFFF0000u) == 0x7E740000u) {
        indirect_gpu_va = comp_ind_gvas_[qmd[12] & 63u];
        grid0 = 1u;
        grid1 = 1u;
        grid2 = 1u;
    } else if (maxwell_comp) {
        grid0 = qmd[12] & 0x7FFFFFFFu;
        grid1 = qmd[13] & 0xFFFFu;
        grid2 = qmd[13] >> 16;
    } else {
        grid0 = qmd[12];
        grid1 = qmd[13] & 0xFFFFu;
        grid2 = qmd[14] & 0xFFFFu;
    }
    const uint32_t block0 = qmd[18] >> 16;
    const uint32_t block1 = qmd[19] & 0xFFFFu;
    const uint32_t block2 = qmd[19] >> 16;
    uint64_t code_va = 0ull;
    uint32_t local_mem = 0u;
    uint8_t qmd_major = 1u;
    if (maxwell_comp) {
        local_mem = (qmd[45] & 0xFFFFFu) + (qmd[46] & 0xFFFFFu) + (qmd[47] & 0xFFFFFu);
        const uint64_t code_loc =
            (static_cast<uint64_t>(compute_regs_[kM3dProgramRegionHi] & 0xFFu) << 32) |
            compute_regs_[kM3dProgramRegionLo];
        code_va = (code_loc >= 0x100000ull) ? (code_loc + static_cast<uint64_t>(qmd[8])) : 0ull;
    } else {
        qmd_major = static_cast<uint8_t>((qmd[18] >> 4) & 0xFu);
        local_mem = (qmd[23] & 0xFFFFFFu) + (qmd[50] & 0xFFFFFFu);
        code_va = (static_cast<uint64_t>(qmd[49] & 0x1FFFFu) << 32) | qmd[48];
    }
    // Ampere QMD V03_00 (clc6c0qmd.h): only data-cache invalidates (qmd[5] bits 29:28 =
    // INVALIDATE_SHADER_DATA_CACHE | INVALIDATE_TEXTURE_DATA_CACHE) or a non-zero QMD
    // DEPENDENCE_COUNTER (qmd[4] bits 29:14) indicate an embedded pre-launch barrier.
    // qmd[11] bits 17:16 is CWD_MEMBAR_TYPE (post-completion L1->L2 flush set on every QMD)
    // and qmd[5] bits 31:30 are I-cache / C-cache invalidates — neither is a compute RAW barrier.
    const bool qmd_emb_bar =
        !maxwell_comp &&
        (((qmd[5] & 0x30000000u) != 0u) || (((qmd[4] >> 14) & 0xFFFFu) != 0u));
    const bool has_bar = compute_barrier_pending_ || force_barrier || qmd_emb_bar;
    if (__builtin_expect(prof_frame_, 0)) {
        if (has_bar) {
            const uint8_t r = compute_barrier_pending_ ? compute_barrier_reason_ : 8u;
            ++prof_csbar_cnt_[r < 9u ? r : 9u];
        } else {
            ++prof_csbar_cnt_[9u]; // elided
        }
    }
    const bool valid_launch =
        code_va >= 0x100000ull && grid0 > 0u && grid1 > 0u && grid2 > 0u &&
        grid0 <= 65535u && grid1 <= 65535u && grid2 <= 65535u &&
        block0 > 0u && block1 > 0u && block2 > 0u;
    if (valid_launch) {
        if (__builtin_expect(computes_.size() < 16384u, 1)) {
            // Build directly in the frame arena only for valid launches (avoids 4.3 KiB zeroing on empty QMDs).
            auto& cpkt = computes_.emplace_back(ComputeDispatchPacket::Stage1UninitializedTag{});
            cpkt.barrier_flags = kCsBarrierTracked | (has_bar ? kCsBarrierBefore : 0u);
            cpkt.is_maxwell_sass = maxwell_comp;
            cpkt.tex_cb_slot = static_cast<uint8_t>(compute_tex_cb_index_ & 0x1Fu);
            cpkt.indirect_gpu_va = indirect_gpu_va;
            cpkt.grid[0] = grid0;
            cpkt.grid[1] = grid1;
            cpkt.grid[2] = grid2;
            cpkt.shared_mem = qmd[17] & 0x3FFFFu;
            cpkt.block[0] = block0;
            cpkt.block[1] = block1;
            cpkt.block[2] = block2;
            const uint32_t cbuf_mask = qmd[20] & 0xFFu;
            cpkt.cbuf_mask = cbuf_mask;
            cpkt.qmd_major = qmd_major;
            cpkt.local_mem = local_mem;
            cpkt.code_va = code_va;
            uint32_t cm = cbuf_mask;
            while (cm != 0u) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1u;
                uint64_t gva = 0;
                uint32_t sz = 0;
                if (maxwell_comp) {
                    const uint32_t hi = qmd[30 + sl * 2];
                    gva = (static_cast<uint64_t>(hi & 0xFFu) << 32) | qmd[29 + sl * 2];
                    sz = (hi >> 15) & 0x1FFFFu;
                } else {
                    const uint32_t hi = qmd[33 + sl * 2];
                    gva = (static_cast<uint64_t>(hi & 0xFFu) << 32) | qmd[32 + sl * 2];
                    sz = ((hi >> 19) & 0x1FFFu) << 4;
                }
                if (sz == 0) sz = 256u;
                if (sz > 65536u) sz = 65536u;
                cpkt.guest_cbuf_va[sl] = gva;
                if (gva >= 0x100000ull) {
                    uint64_t hva = 0;
                    if (LookupCbufFrameCache(gva, sz, &hva)) {
                        cpkt.cbuf_gpu_va[sl] = hva;
                        cpkt.cbuf_size[sl] = sz;
                    } else if (SnapshotGuestCbuf(gva, sz, &hva)) {
                        cpkt.cbuf_gpu_va[sl] = hva;
                        cpkt.cbuf_size[sl] = sz;
                        StoreCbufFrameCache(gva, hva, sz);
                    }
                }
            }
            const uint64_t ctic = (static_cast<uint64_t>(compute_regs_[kM3dTicPoolHi] & 0xFFu) << 32) |
                                  compute_regs_[kM3dTicPoolLo];
            const uint64_t ctsc = (static_cast<uint64_t>(compute_regs_[kM3dTscPoolHi] & 0xFFu) << 32) |
                                  compute_regs_[kM3dTscPoolLo];
            cpkt.tic_pool_va = (ctic >= 0x100000ull) ? ctic : tic_pool_va_;
            cpkt.tsc_pool_va = (ctsc >= 0x100000ull) ? ctsc : tsc_pool_va_;
            cpkt.before_pass_index = CurrentBeforePassIndex();
            if (has_bar) last_cs_bar_seq_ = cs_launch_seq_;
            ++cs_launch_seq_;
            compute_barrier_pending_ = false;
            if (!passes_.empty() && cpkt.before_pass_index == passes_.size()) {
                ForcePassBoundary(); // mid-pass compute runs before subsequent draws
            }
            ++stats_.dispatches;
        } else {
            static bool s_warned_cs_cap = false;
            if (!s_warned_cs_cap) {
                s_warned_cs_cap = true;
                platform::Log("stage1: WARNING compute dispatch cap (16384) reached; dropping excess dispatches");
            }
            compute_barrier_pending_ = false;
            if (!passes_.empty() && CurrentBeforePassIndex() == passes_.size()) {
                ForcePassBoundary();
            }
            ++stats_.dispatches;
        }
    }
    if (!maxwell_comp) {
        static constexpr uint32_t kRelSlots[3] = {24u, 28u, 52u};
        bool released_any = false;
        for (uint32_t base : kRelSlots) {
            const uint32_t fl = qmd[base + 1u];
            if ((fl & (1u << 23)) == 0) continue;
            const uint32_t sz_code = fl >> 30;
            if (sz_code > 2u) continue;
            const uint64_t dst = (static_cast<uint64_t>(fl & 0xFFu) << 32) | qmd[base];
            const bool four_w = (sz_code == 0u);
            const bool is_64b = ((fl & (1u << 29)) != 0u) || (sz_code == 2u);
            if (is_64b) {
                uint64_t pay64 = static_cast<uint64_t>(qmd[base + 2u]) |
                                 (static_cast<uint64_t>(qmd[base + 3u]) << 32);
                if ((fl & (1u << 26)) != 0u) {
                    uint32_t lo = 0, hi = 0;
                    if (SemaphoreWord(dst, &lo) && SemaphoreWord(dst + 4ull, &hi)) {
                        const uint64_t cur64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                        pay64 = ReduceSemaphoreValue64((fl >> 20) & 7u, ((fl >> 24) & 1u) != 0u, cur64, pay64);
                    }
                } else if (!four_w && (fl & (1u << 19)) != 0u) {
                    uint32_t lo = 0, hi = 0;
                    if (SemaphoreWord(dst, &lo) && SemaphoreWord(dst + 4ull, &hi)) {
                        const uint64_t cur64 = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                        if (cur64 > pay64) pay64 = cur64;
                    }
                }
                ReleaseSemaphore64(dst, pay64, four_w);
            } else {
                uint32_t pay = qmd[base + 2u];
                if ((fl & (1u << 26)) != 0u) {
                    uint32_t cur = 0;
                    if (SemaphoreWord(dst, &cur)) {
                        pay = ReduceSemaphoreValue((fl >> 20) & 7u, ((fl >> 24) & 1u) != 0u, cur, pay);
                    }
                } else if (!four_w && (fl & (1u << 19)) != 0u) {
                    uint32_t cur = 0;
                    if (SemaphoreWord(dst, &cur) && cur > pay) pay = cur;
                }
                ReleaseSemaphore(dst, pay, four_w);
            }
            released_any = true;
        }
        if (released_any) {
            // QMD completion semaphore releases notify the CPU/ring without stalling subsequent SKED dispatches.
        }
    }
}

namespace {
} // namespace

void Stage1FrontEnd::ClearQmdSched(uint32_t capacity) {
    if (qmd_sched_cap_ != capacity) {
        qmd_sched_.assign(capacity, QmdSchedEntry{});
        qmd_sched_cap_ = capacity;
    } else {
        std::fill(qmd_sched_.begin(), qmd_sched_.end(), QmdSchedEntry{});
    }
    if (qmd_sched_scratch_.capacity() > kInitialQmdSchedCap * 2u) {
        std::vector<QmdSchedEntry>().swap(qmd_sched_scratch_);
    } else {
        qmd_sched_scratch_.clear();
    }
    qmd_sched_used_ = 0u;
}

void Stage1FrontEnd::RehashQmdSched(uint32_t new_cap) {
    const uint32_t mask = new_cap - 1u;
    const uint32_t shift = 64u - static_cast<uint32_t>(__builtin_ctz(new_cap));
    if (qmd_sched_scratch_.size() != new_cap) {
        qmd_sched_scratch_.assign(new_cap, QmdSchedEntry{});
    } else {
        std::fill(qmd_sched_scratch_.begin(), qmd_sched_scratch_.end(), QmdSchedEntry{});
    }
    uint32_t live = 0u;
    for (const auto& e : qmd_sched_) {
        if (e.addr == 0ull || (e.completed && e.deferred == 0)) continue;
        const uint32_t h = static_cast<uint32_t>(((e.addr >> 8) * 11400714819323198485ull) >> shift);
        for (uint32_t p = 0u; p < new_cap; ++p) {
            QmdSchedEntry& dst = qmd_sched_scratch_[(h + p) & mask];
            if (dst.addr == 0ull) {
                dst = e;
                ++live;
                break;
            }
        }
    }
    qmd_sched_.swap(qmd_sched_scratch_);
    qmd_sched_cap_ = new_cap;
    qmd_sched_used_ = live;
}

Stage1FrontEnd::QmdSchedEntry* Stage1FrontEnd::FindOrAllocQmdSched(uint64_t a, bool restoring) {
    auto lookup = [&](uint64_t key, uint32_t* out_empty) -> QmdSchedEntry* {
        const uint32_t cap = qmd_sched_cap_;
        const uint32_t mask = cap - 1u;
        const uint32_t shift = 64u - static_cast<uint32_t>(__builtin_ctz(cap));
        const uint32_t h = static_cast<uint32_t>(((key >> 8) * 11400714819323198485ull) >> shift);
        for (uint32_t p = 0u; p < cap; ++p) {
            const uint32_t s = (h + p) & mask;
            const uint64_t cur = qmd_sched_[s].addr;
            if (cur == key) return &qmd_sched_[s];
            if (cur == 0ull) {
                if (out_empty) *out_empty = s;
                return nullptr;
            }
        }
        if (out_empty) *out_empty = UINT32_MAX;
        return nullptr;
    };

    uint32_t empty_s = UINT32_MAX;
    if (QmdSchedEntry* hit = lookup(a, &empty_s)) return hit;

    // Keep load factor strictly < 50% and eliminate tombstones by rehashing live entries.
    if (!restoring && (qmd_sched_used_ * 2u >= qmd_sched_cap_ || empty_s == UINT32_MAX)) {
        uint32_t live = 0u;
        for (const auto& e : qmd_sched_) {
            if (e.addr != 0ull && !(e.completed && e.deferred == 0)) ++live;
        }
        uint32_t target_cap = qmd_sched_cap_;
        while (live * 2u >= target_cap && target_cap < kMaxQmdSchedCap) {
            target_cap *= 2u;
        }
        RehashQmdSched(target_cap);
        empty_s = UINT32_MAX;
        if (QmdSchedEntry* hit = lookup(a, &empty_s)) return hit;
        if (empty_s == UINT32_MAX) return nullptr;
    }

    qmd_sched_[empty_s] = {};
    qmd_sched_[empty_s].addr = a;
    ++qmd_sched_used_;
    return &qmd_sched_[empty_s];
}

void Stage1FrontEnd::SignalComputeQmd(uint64_t qmd_addr, uint32_t arg, const uint32_t* preloaded_qmd) {
    if (qmd_addr < 0x100000ull || gpu_va_fn_ == nullptr) return;
    if (__builtin_expect(raw_capture_active_, 0)) NoteRawCaptureReadRange(qmd_addr, 256u);
    struct Pending { uint64_t addr; uint32_t action; uint32_t count; };
    Pending pending[256];
    uint32_t pcount = 1u;
    pending[0] = {qmd_addr, arg & 15u, ((arg >> 14) & 0x3FFu) + 1u};

    auto find_or_alloc = [&](uint64_t a) -> QmdSchedEntry* { return FindOrAllocQmdSched(a); };

    uint32_t qmd[64];
    for (uint32_t i = 0; i < pcount; ++i) {
        const Pending req = pending[i];
        if (req.addr < 0x100000ull) continue;
        if (req.action == 0u || req.action == 1u) continue;
        QmdSchedEntry* st = find_or_alloc(req.addr);
        if (st == nullptr) continue;

        const uint32_t* qmd_ptr = nullptr;
        if (req.action == 3u || req.action == 2u) {
            if (req.action == 3u || !st->loaded) {
                if (i == 0u && preloaded_qmd != nullptr) {
                    qmd_ptr = preloaded_qmd;
                } else {
                    const uint8_t* src = gpu_va_fn_(req.addr, gpu_va_user_);
                    if (!src) continue;
                    std::memcpy(qmd, src, sizeof(qmd));
                    if (__builtin_expect(HasDeferredInlineOverlay(req.addr, sizeof(qmd)), 0)) {
                        ApplyDeferredInlineOverlay(req.addr, reinterpret_cast<uint8_t*>(qmd), sizeof(qmd));
                    }
                    qmd_ptr = qmd;
                }
                const int32_t init_deps = static_cast<int32_t>((qmd_ptr[4] >> 14) & 0xFFFFu);
                st->waited_on_dep = (init_deps > 0);
                st->deps = init_deps + st->deferred;
                st->deferred = 0;
                st->loaded = true;
                st->completed = false;
            }
            st->scheduled = true;
        } else if (req.action == 7u || req.action == 12u) {
            const int32_t delta = (req.action == 7u) ? -static_cast<int32_t>(req.count)
                                                     : static_cast<int32_t>(req.count);
            if (req.action == 7u) st->waited_on_dep = true;
            if (!st->loaded || st->completed) {
                st->deferred += delta;
                continue;
            }
            st->deps += delta;
        } else {
            continue;
        }

        if (!st->loaded || !st->scheduled || st->completed || st->deps > 0) continue;
        if (st->deps < 0) st->deps = 0;
        if (qmd_ptr == nullptr) {
            if (i == 0u && preloaded_qmd != nullptr) {
                qmd_ptr = preloaded_qmd;
            } else {
                const uint8_t* src = gpu_va_fn_(req.addr, gpu_va_user_);
                if (!src) continue;
                std::memcpy(qmd, src, sizeof(qmd));
                if (__builtin_expect(HasDeferredInlineOverlay(req.addr, sizeof(qmd)), 0)) {
                    ApplyDeferredInlineOverlay(req.addr, reinterpret_cast<uint8_t*>(qmd), sizeof(qmd));
                }
                qmd_ptr = qmd;
            }
        }
        st->completed = true;
        const bool dep_bar = (i > 0u) || st->waited_on_dep;
        EnqueueComputeQmd(qmd_ptr, dep_bar);
        if ((qmd_ptr[16] & 1u) != 0u && pcount < 256u) {
            const uint32_t da = (qmd_ptr[16] >> 1) & 7u;
            if (da == 4u || da == 3u || da == 1u) {
                const uint64_t dep_addr = static_cast<uint64_t>(qmd_ptr[15]) << 8;
                pending[pcount++] = {dep_addr, da == 4u ? 7u : (da == 3u ? 3u : 2u), 1u};
            }
        }
    }
}

void Stage1FrontEnd::ExecuteMaxwellMme32(uint32_t slot, const uint32_t* params, size_t param_count) {
    if (slot >= 256u || mme_code_ram_.empty()) return;
    const uint32_t start_word = mme_positions_[slot];
    if (start_word >= mme_code_ram_.size()) return;
    ++stats_.macro_calls;

    uint32_t regs[8]{};
    if (param_count > 0u && params != nullptr) regs[1] = params[0];
    size_t next_param = 1u;
    bool carry = false;
    uint32_t meth_addr = 0u;
    uint32_t meth_inc = 0u;
    uint32_t pc = start_word;
    uint32_t delayed_pc = UINT32_MAX;
    uint32_t steps = 0u;
    constexpr uint32_t kMaxSteps = 65536u;

    auto set_reg = [&](uint32_t r, uint32_t v) {
        if ((r & 7u) != 0u) regs[r & 7u] = v;
    };
    auto fetch_param = [&]() -> uint32_t {
        if (next_param < param_count && params != nullptr) return params[next_param++];
        return 0u;
    };
    auto set_meth = [&](uint32_t v) {
        meth_addr = v & 0xFFFu;
        meth_inc = (v >> 12) & 0x3Fu;
    };
    auto send_val = [&](uint32_t v) {
        const uint32_t m = meth_addr;
        meth_addr = (meth_addr + meth_inc) & 0xFFFu;
        if (m < kNumRegs && !shadow_active_ && !method_needs_action_[m]) {
            regs_[m] = v;
            jit_ctx_.state_dirty_mask |= reg_dirty_bits_[m];
        } else {
            WriteMethod(m, v, 0u);
        }
    };
    auto process_res = [&](uint32_t rop, uint32_t dst, uint32_t result) {
        switch (rop) {
        case 0u: set_reg(dst, fetch_param()); break;                                  // IgnoreAndFetch
        case 1u: set_reg(dst, result); break;                                         // Move
        case 2u: set_reg(dst, result); set_meth(result); break;                       // MoveAndSetMethod
        case 3u: set_reg(dst, fetch_param()); send_val(result); break;                // FetchAndSend
        case 4u: set_reg(dst, result); send_val(result); break;                       // MoveAndSend
        case 5u: set_reg(dst, fetch_param()); set_meth(result); break;                // FetchAndSetMethod
        case 6u: set_reg(dst, result); set_meth(result); send_val(fetch_param()); break; // MoveAndSetMethodFetchAndSend
        case 7u: set_reg(dst, result); set_meth(result); send_val((result >> 12) & 0x3Fu); break; // MoveAndSetMethodSend
        default: break;
        }
    };
    auto step = [&](auto& self, bool is_delay) -> bool {
        if (++steps > kMaxSteps || pc >= mme_code_ram_.size()) return false;
        const uint32_t base_pc = pc;
        const uint32_t raw = mme_code_ram_[pc++];
        if (delayed_pc != UINT32_MAX) {
            pc = delayed_pc;
            delayed_pc = UINT32_MAX;
        }
        const uint32_t op = raw & 7u;
        const uint32_t rop = (raw >> 4) & 7u;
        const bool is_exit = ((raw >> 7) & 1u) != 0u;
        const uint32_t dst = (raw >> 8) & 7u;
        const uint32_t sa = regs[(raw >> 11) & 7u];
        const uint32_t sb = regs[(raw >> 14) & 7u];
        const int32_t imm = static_cast<int32_t>(raw) >> 14;
        const uint32_t bf_src = (raw >> 17) & 0x1Fu;
        const uint32_t bf_sz = (raw >> 22) & 0x1Fu;
        const uint32_t bf_dst = (raw >> 27) & 0x1Fu;
        const uint32_t bf_mask = (bf_sz == 0u) ? 0u : ((1u << bf_sz) - 1u);

        switch (op) {
        case 0u: { // ALU
            uint32_t res = 0u;
            switch ((raw >> 17) & 0x1Fu) {
            case 0u: { const uint64_t r = static_cast<uint64_t>(sa) + sb; carry = r > 0xFFFFFFFFull; res = static_cast<uint32_t>(r); break; }
            case 1u: { const uint64_t r = static_cast<uint64_t>(sa) + sb + (carry ? 1ull : 0ull); carry = r > 0xFFFFFFFFull; res = static_cast<uint32_t>(r); break; }
            case 2u: { const uint64_t r = static_cast<uint64_t>(sa) - sb; carry = r < 0x100000000ull; res = static_cast<uint32_t>(r); break; }
            case 3u: { const uint64_t r = static_cast<uint64_t>(sa) - sb - (carry ? 0ull : 1ull); carry = r < 0x100000000ull; res = static_cast<uint32_t>(r); break; }
            case 8u: res = sa ^ sb; break;
            case 9u: res = sa | sb; break;
            case 10u: res = sa & sb; break;
            case 11u: res = sa & ~sb; break;
            case 12u: res = ~(sa & sb); break;
            default: break;
            }
            process_res(rop, dst, res);
            break;
        }
        case 1u: // AddImmediate
            process_res(rop, dst, static_cast<uint32_t>(static_cast<int32_t>(sa) + imm));
            break;
        case 2u: { // ExtractInsert
            const uint32_t ext = (sb >> bf_src) & bf_mask;
            const uint32_t ins = (sa & ~(bf_mask << bf_dst)) | (ext << bf_dst);
            process_res(rop, dst, ins);
            break;
        }
        case 3u: { // ExtractShiftLeftImmediate
            const uint32_t res = ((sb >> (sa & 31u)) & bf_mask) << bf_dst;
            process_res(rop, dst, res);
            break;
        }
        case 4u: { // ExtractShiftLeftRegister
            const uint32_t res = ((sb >> bf_src) & bf_mask) << (sa & 31u);
            process_res(rop, dst, res);
            break;
        }
        case 5u: { // Read
            const uint32_t rm = static_cast<uint32_t>(static_cast<int32_t>(sa) + imm);
            const uint32_t rv = (rm < kNumRegs) ? regs_[rm] : 0u;
            process_res(rop, dst, rv);
            break;
        }
        case 7u: { // Branch
            const bool cond_nz = ((raw >> 4) & 1u) != 0u;
            const bool annul = ((raw >> 5) & 1u) != 0u;
            const bool taken = cond_nz ? (sa != 0u) : (sa == 0u);
            if (taken) {
                const uint32_t target = static_cast<uint32_t>(static_cast<int32_t>(base_pc) + imm);
                if (annul) {
                    pc = target;
                    return true;
                }
                delayed_pc = target;
                return self(self, true);
            }
            break;
        }
        default:
            break;
        }
        if (is_exit && !is_delay) {
            (void)self(self, true);
            return false;
        }
        return true;
    };
    while (step(step, false)) {}
}

#ifndef MARIACHII_PUBLIC_BUILD
[[gnu::noinline]] void ObserveMacro(uint32_t method, size_t param_count, uint32_t subch) {
    bool hot_ok = false;
    bool hot_handled = false;
    MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage1Prep, hot::HotStage1Ops,
                               hot::HotReaderId::Stage1GpuThread, on_mme64_macro,
                               hot_ok, hot_handled, method,
                               static_cast<uint32_t>(param_count), subch);
    (void)hot_ok;
    (void)hot_handled;
}
#endif

namespace {
// Prove a short macro's complete method stream at bank load / first use. Parameters
// are symbols outside the u32 domain. Only follow branches whose inputs are known,
// including the single instance supplied to a GPU-indirect macro. Never execute
// guest methods, access data RAM, or assume that a particular slot has a fixed ABI.
struct MacroTrace {
    using Value = uint64_t;
    static constexpr Value Param(unsigned i) { return (1ull << 32) + i; }
    static constexpr Value Unknown = UINT64_MAX;
    enum : Value { Bank = 2ull << 32, Bind, Size, AddrHi };
    struct Write { uint32_t method; Value value; };
    Write writes[20]{};
    unsigned count = 0;

    bool Trace(const Mme64Interpreter& bank, uint32_t slot, const Value* args, unsigned argc) {
        uint32_t pc = bank.SlotStartPc(slot), method = 0, inc = 0;
        Value r[24];
        std::fill_n(r, 24, Unknown);
        unsigned cursor = 0;
        bool delay = false;
        for (unsigned step = 0; step < 32 && pc < bank.SharedCodeSize(); ++step) {
            const auto& d = bank.SharedCode()[pc];
            if (d.mask_true != 15 || d.mask_false != 15) return false;
            Value load[2]{};
            for (unsigned i = 0; i < 2; ++i) {
                if (!d.load[i]) continue;
                if (cursor == argc) return false;
                load[i] = args[cursor++];
            }
            const uint32_t pair = (d.imm[0] << 16) | d.imm[1];
            auto src = [&](unsigned s, unsigned a) -> Value {
                if (s < 24) return r[s];
                if (s == 24) return 0;
                if (s == 25 || s == 26) return uint32_t(int16_t(d.imm[a ^ (s == 26)]));
                if (s == 27) return pair;
                return s < 30 ? load[s - 28] : Unknown;
            };
            Value result[2]{Unknown, Unknown};
            uint32_t next = pc + 1;
            for (unsigned a = 0; a < 2; ++a) {
                const Value x = src(d.src_a[a], a), y = src(d.src_b[a], a);
                const bool known = x <= UINT32_MAX && y <= UINT32_MAX;
                const uint32_t imm = d.imm[a];
                switch (d.op[a]) {
                case 0: // ADD
                    if (known) result[a] = uint32_t(x + y);
                    else if (!x || !y) result[a] = x | y;
                    else if (x == Param(1) && y == 3) result[a] = Bank;
                    break;
                case 2: // SUB
                    if (known) result[a] = uint32_t(x - y);
                    break;
                case 16: { // MERGE
                    const unsigned dst = imm >> 10, width = (imm >> 5) & 31, bit = imm & 31;
                    if (x == 0 && y == Param(3) && dst == 0 && width == 20 && bit == 12) result[a] = Size;
                    else if (x == 0 && y == Param(3) && dst == 0 && width == 8 && bit == 0) result[a] = AddrHi;
                    else if (x == 1 && y == Bank && dst == 4 && width == 28 && bit == 0) result[a] = Bind;
                    else if (known && dst < 32) {
                        const uint32_t mask = ((1u << width) - 1) << dst;
                        result[a] = (uint32_t(x) & ~mask) | (((uint32_t(y) >> bit) << dst) & mask);
                    }
                    break;
                }
                case 23: // LOOP, exactly one iteration
                    if (x != 1) return false;
                    break;
                case 25: case 29: { // BLT, BEQ
                    if (!known || a != 0 || d.end || delay) return false;
                    const bool cond = d.op[a] == 25 ? int32_t(x) < int32_t(y) : x == y;
                    if (cond == bool(imm & 0x8000u)) {
                        if (imm & 0x1000u) return false; // backward edge or stop
                        next = pc + (imm & 0xfffu);
                    }
                    break;
                }
                default: return false;
                }
            }
            for (unsigned a = 0; a < 2; ++a)
                if (d.dst[a] < 24) r[d.dst[a]] = result[a];
            const Value out[] = {Unknown, result[0], result[1], load[0], load[1],
                                 d.imm[0], d.imm[1], Unknown, d.imm[0] >> 12, d.imm[1] >> 12, pair};
            for (unsigned i = 0; i < 2; ++i) {
                if (const unsigned m = d.out_method[i]) {
                    if (out[m] > UINT32_MAX) return false;
                    method = out[m] & 0xfffu;
                    inc = (out[m] >> 12) & 15;
                }
                if (const unsigned e = d.out_emit[i]) {
                    if (count == std::size(writes) || e >= std::size(out) || out[e] == Unknown) return false;
                    writes[count++] = {method, out[e]};
                    method = (method + inc) & 0xfffu;
                }
            }
            if (delay) return cursor == argc;
            delay = d.end;
            pc = next;
        }
        return false;
    }

    unsigned pos = 0;
    bool Take(uint32_t method, Value value) {
        if (pos == count || writes[pos].method != method || writes[pos].value != value) return false;
        ++pos;
        return true;
    }
};

bool VerifyIndirect(const Mme64Interpreter& bank, uint32_t slot, bool indexed, uint32_t& cb_pos, bool& vertex_id) {
    using T = MacroTrace;
    const T::Value args[]{T::Param(0), T::Param(1), 1, T::Param(3), T::Param(4), T::Param(5)};
    T t;
    if (!t.Trace(bank, slot, args, indexed ? 6 : 5)) return false;
    if (!t.Take(indexed ? kM3dIndexFirst : kM3dVertexFirst, args[3])) return false;
    vertex_id = indexed && t.Take(0x446, args[4]);
    if (indexed && !t.Take(kM3dGlobalBaseVertex, args[4])) return false;
    if (!t.Take(kM3dGlobalBaseInstance, args[indexed ? 5 : 4])) return false;
    uint32_t offset = UINT32_MAX;
    if (indexed && t.pos < t.count && t.writes[t.pos].method == kM3dCbPos) {
        if (t.writes[t.pos].value > 65528u) return false;
        offset = uint32_t(t.writes[t.pos++].value);
        if (!t.Take(kM3dCbDataFirst, args[4]) || !t.Take(kM3dCbDataFirst + 1, args[5])) return false;
    }
    if (!t.Take(kM3dDrawBegin, args[0]) ||
        !t.Take(indexed ? kM3dIndexCount : kM3dVertexCount, args[1]) || !t.Take(kM3dDrawEnd, 0)) return false;
    if (vertex_id && !t.Take(0x446, 0)) return false;
    if (indexed && !t.Take(kM3dGlobalBaseVertex, 0)) return false;
    if (!t.Take(kM3dGlobalBaseInstance, 0)) return false;
    if (offset != UINT32_MAX && (!t.Take(kM3dCbPos, offset) ||
        !t.Take(kM3dCbDataFirst, 0) || !t.Take(kM3dCbDataFirst + 1, 0))) return false;
    if (t.pos != t.count) return false;
    cb_pos = offset;
    return true;
}
} // namespace

bool Stage1FrontEnd::ProbePackedBind(uint32_t slot) {
    using T = MacroTrace;
    // Higher stage selectors can update the shared macro RAM. Prove only the
    // five direct stages, keeping the address and binding inputs symbolic.
    for (uint32_t stage = 0; stage < 5; ++stage) {
        const T::Value args[]{stage, T::Param(1), T::Param(2), T::Param(3)};
        T t;
        if (!t.Trace(mme64_, slot, args, 4) || !t.Take(kM3dCbSize, T::Size) ||
            !t.Take(kM3dCbAddrHi, T::AddrHi) || !t.Take(kM3dCbAddrLo, args[2]) ||
            !t.Take(kM3dCbBindVs + 8 * stage, T::Bind) || t.pos != t.count) return false;
    }
    return true;
}

// The GPU consumes the actual count. Keep the sanitized CPU range hint for
// preflight and pre-overwrite snapshots even when no IB limit was supplied.
bool Stage1FrontEnd::TryVerifiedIndirect(uint32_t slot, const uint32_t* p, size_t count, uint64_t gva) {
    const auto& plan = mme_indirect_plan_[slot];
    if (!plan.valid || count != 4u + pending_indirect_kind_ || (p[0] >> 26 & 3u) ||
        (p[0] & 15u) == 7u || (p[0] & 15u) == 8u || shadow_ram_special_ ||
        (shadow_dirty_cnt_ && (shadow_saved_blk_mask_ & mme64_jit_.SlotWrittenBlkMask(slot)))) return false;
    if (plan.cb_pos != UINT32_MAX) {
        if (!hle_dp_skip_cached_ || pending_hle_bv_off_ != plan.cb_pos ||
            pending_hle_bi_off_ != plan.cb_pos + 4u || !gpu_va_fn_ ||
            !(regs_[kM3dCbAddrLo] | regs_[kM3dCbAddrHi])) return false;
        stats_.cb_inline_words += 4;
        regs_[kM3dCbPos] = plan.cb_pos + 8u;
    }
    const bool indexed = pending_indirect_kind_ == 2u;
    regs_[indexed ? kM3dIndexFirst : kM3dVertexFirst] = p[3];
    if (indexed) {
        if (plan.vertex_id) regs_[0x446] = 0;
        regs_[kM3dGlobalBaseVertex] = p[4];
    }
    regs_[kM3dGlobalBaseInstance] = p[count - 1];
    regs_[kM3dIndexCount] = indexed ? p[1] : 0;
    regs_[kM3dVertexCount] = 0;
    regs_[kM3dDrawBegin] = p[0];
    regs_[kM3dDrawEnd] = 0;
    jit_ctx_.cur_instance_idx = 0;
    jit_ctx_.cur_draw_subsequent = 0;
    jit_ctx_.cb_fast_rem = 0;
    ++stats_.direct_draws;
    EmitDrawPacket(0u, 1u, indexed, gva);
    regs_[kM3dIndexCount] = 0;
    if (indexed) regs_[kM3dGlobalBaseVertex] = 0;
    regs_[kM3dGlobalBaseInstance] = 0;
    return true;
}

bool Stage1FrontEnd::ExecuteIndirectMacro(uint32_t slot, const uint32_t* params,
                                                             size_t param_count, uint64_t param1_gva) {
    if (param1_gva == 0 || slot >= 256u || (param_count != 6u && param_count != 5u) ||
        (regs_[kM3dMeshControl] & 1u) != 0u) return false;
    const uint8_t kind = mme_indirect_kind_[slot];
    if (kind == 2u || kind == 1u) {
        const auto fs = mme64_jit_.GetFastSlot(slot);
        if (__builtin_expect(fs.fn != nullptr, 1)) {
            ++stats_.macro_calls;
            const size_t draws_before = draws_.size();
            const uint32_t cb_pos0 = regs_[kM3dCbPos];
            const int16_t bvd = mme_indirect_bv_delta_[slot];
            const int16_t bid = mme_indirect_bi_delta_[slot];
            uint32_t hle_bank = 0u;
            if (bvd >= 0 || bid >= 0) {
                const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
                if ((cbuf_bound_mask_[0] & (1u << last_hle_cb_bank_)) != 0u &&
                    bound_cbuf_va_[0][last_hle_cb_bank_] == cb_va) {
                    hle_bank = last_hle_cb_bank_;
                } else if ((cbuf_bound_mask_[0] & 1u) != 0u && bound_cbuf_va_[0][0] == cb_va) {
                    hle_bank = 0u;
                    last_hle_cb_va_ = cb_va;
                    last_hle_cb_bank_ = 0u;
                } else {
                    uint32_t bm = cbuf_bound_mask_[0] & ~1u;
                    while (bm != 0) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctz(bm));
                        bm &= bm - 1u;
                        if (bound_cbuf_va_[0][b] == cb_va) {
                            hle_bank = b;
                            last_hle_cb_va_ = cb_va;
                            last_hle_cb_bank_ = b;
                            break;
                        }
                    }
                }
            }
            pending_hle_cb_bank_ = hle_bank;
            pending_hle_bv_off_ = (bvd >= 0) ? (cb_pos0 + static_cast<uint32_t>(bvd)) : UINT32_MAX;
            pending_hle_bi_off_ = (bid >= 0) ? (cb_pos0 + static_cast<uint32_t>(bid)) : UINT32_MAX;
            pending_indirect_bv_hint_ =
                (kind == 2u && param_count >= 5u && params[4] > 0u && params[4] < 0x1000000u)
                    ? static_cast<int32_t>(params[4])
                    : 0;
            pending_indirect_gva_ = param1_gva;
            pending_indirect_kind_ = kind;
            uint32_t p_synth[6]{};
            const uint32_t* eff_p = params;
            // Always clamp indirect instanceCount (params[2]) to 1 when probing/executing the
            // MME64 indirect draw macro: Vulkan vkCmdDraw*Indirect reads the true GPU instanceCount
            // directly from param1_gva. Passing params[2]=N > 1 makes the Maxwell instancing loop
            // emit N duplicate vkCmdDraw*Indirect calls, causing N^2 quadratic overdraw!
            const bool need_synth_indirect =
                params[1] == 0u || params[1] > 0x1000000u ||
                params[2] != 1u ||
                (param_count >= 4u && params[3] > 0x1000000u) ||
                (param_count >= 5u && params[4] > 0x1000000u) ||
                (param_count >= 6u && params[5] > 0x100000u);
            if (need_synth_indirect) {
                p_synth[0] = params[0];
                p_synth[1] = (params[1] > 0u && params[1] <= 0x1000000u) ? params[1] : 3u;
                p_synth[2] = 1u;
                p_synth[3] = (param_count >= 4u && params[3] <= 0x1000000u) ? params[3] : 0u;
                p_synth[4] = (param_count >= 5u && params[4] <= 0x1000000u) ? params[4] : 0u;
                p_synth[5] = (param_count >= 6u && params[5] <= 0x100000u) ? params[5] : 0u;
                eff_p = p_synth;
            }
            if (__builtin_expect(fs.cf_mask & Mme64Jit::kCfDmaFifo, 0)) {
                mme64_.ClearDmaFifo();
                jit_ctx_.dma_fifo = nullptr;
                jit_ctx_.dma_fifo_pos = 0;
                jit_ctx_.dma_fifo_len = 0;
            }
            InvalidateSubseqFold();
            if (!TryVerifiedIndirect(slot, eff_p, param_count, param1_gva)) fs.fn(&jit_ctx_, eff_p, param_count);
            if (__builtin_expect(draws_.size() == draws_before, 0)) {
                regs_[kM3dDrawBegin] = params[0];
                jit_ctx_.cur_instance_idx = 0;
                jit_ctx_.cur_draw_subsequent = 0u;
                EmitDrawPacket(0u, 1u, kind == 2u, param1_gva);
            }
            pending_indirect_gva_ = 0;
            pending_indirect_kind_ = 0;
            pending_indirect_bv_hint_ = 0;
            pending_hle_cb_bank_ = 0;
            pending_hle_bv_off_ = UINT32_MAX;
            pending_hle_bi_off_ = UINT32_MAX;
            return true;
        }
    }
    return false;
}

bool Stage1FrontEnd::ExecuteIndirectCountMacro(uint32_t slot, const uint32_t* params, size_t param_count,
                                               uint64_t param4_gva, uint64_t param5_gva) {
    if (slot >= 256u || param_count < 6u || param4_gva == 0ull || param5_gva == 0ull ||
        (regs_[kM3dMeshControl] & 1u) != 0u) {
        return false;
    }
    const uint32_t start_indirect = params[0];
    const uint32_t end_indirect = params[1];
    const uint32_t topology = params[2];
    const uint32_t padding = params[3];
    if (end_indirect <= start_indirect || (end_indirect - start_indirect) > 65536u ||
        topology > 0xFu || padding > 16u) {
        return false;
    }
    uint8_t kind = mme_indirect_kind_[slot];
    if (kind == 0u && mme64_.HasMacro(slot)) {
        struct CountProbeCtx {
            const Stage1FrontEnd* self;
            bool wrote_icnt;
            bool wrote_vcnt;
            bool wrote_draw;
        };
        auto p_read = [](uint32_t m, void* u) -> uint32_t {
            const auto* pc = static_cast<const CountProbeCtx*>(u);
            return m < kNumRegs ? pc->self->regs_[m] : 0u;
        };
        auto p_emit = [](uint32_t m, uint32_t, void* u) {
            auto* pc = static_cast<CountProbeCtx*>(u);
            if (m == kM3dIndexCount || m == kAmpereDrawIndexCount ||
                m == kM3dIndex32First || m == kM3dIndex16First || m == kM3dIndex8First) {
                pc->wrote_icnt = true;
            }
            if (m == kM3dVertexCount || m == kAmpereDrawVertexCount) pc->wrote_vcnt = true;
            if (m == kM3dDrawEnd || m == kAmpereDrawIndexCount || m == kAmpereDrawVertexCount ||
                m == kM3dIndex32First || m == kM3dIndex16First || m == kM3dIndex8First) {
                pc->wrote_draw = true;
            }
        };
        // Differential probe on param[4] (drawCount): real MultiDraw*IndirectCount suppresses
        // drawing when p[4]==0 and emits when p[4]==1, whereas single-draw DrawElementsIndirect
        // treats p[4] as baseVertex and still emits when p[4]==0.
        uint32_t probe_regs[kNumRegs];
        CountProbeCtx pctx0{this, false, false, false};
        const uint32_t p_zero[10] = {0u, 1u, 4u, 0u, 0u, 3u, 1u, 0u, 0u, 0u};
        std::memcpy(probe_regs, regs_, kNumRegs * sizeof(uint32_t));
        mme64_.Execute(slot, p_zero, 10u, p_read, p_emit, &pctx0, probe_regs, method_needs_action_, kNumRegs);
        if (pctx0.wrote_draw) {
            return false;
        }
        CountProbeCtx pctx1{this, false, false, false};
        const uint32_t p_one[10] = {0u, 1u, 4u, 0u, 1u, 3u, 1u, 0u, 0u, 0u};
        std::memcpy(probe_regs, regs_, kNumRegs * sizeof(uint32_t));
        mme64_.Execute(slot, p_one, 10u, p_read, p_emit, &pctx1, probe_regs, method_needs_action_, kNumRegs);
        if (pctx1.wrote_draw && pctx1.wrote_icnt) {
            kind = 5u; // MultiDrawIndexedIndirectCount
        } else if (pctx1.wrote_draw && pctx1.wrote_vcnt) {
            kind = 6u; // MultiDrawIndirectCount
        } else {
            return false;
        }
        mme_indirect_kind_[slot] = kind;
        platform::Log("stage1: MME64 indirect-count probe slot=%u -> kind=%u (topo=%u pad=%u)",
                      slot, kind, topology, padding);
    }
    if (kind != 5u && kind != 6u) return false;
    const bool is_indexed = (kind == 5u);
    const uint32_t max_draws = end_indirect - start_indirect;
    const uint32_t stride = ((is_indexed ? 5u : 4u) + padding) * 4u;
    const uint64_t draw_ind_gva = param5_gva + static_cast<uint64_t>(start_indirect) * stride;
    regs_[kM3dDrawBegin] = topology;
    jit_ctx_.cur_instance_idx = 0u;
    jit_ctx_.cur_draw_subsequent = 0u;
    pending_indirect_gva_ = draw_ind_gva;
    pending_indirect_count_gva_ = param4_gva;
    pending_indirect_max_draws_ = max_draws;
    pending_indirect_stride_ = stride;
    pending_indirect_kind_ = kind;
    EmitDrawPacket(0u, 1u, is_indexed, draw_ind_gva);
    pending_indirect_gva_ = 0ull;
    pending_indirect_count_gva_ = 0ull;
    pending_indirect_max_draws_ = 1u;
    pending_indirect_stride_ = 0u;
    pending_indirect_kind_ = 0u;
    return true;
}


namespace {
inline uint64_t HashMmeBankWords(const std::vector<uint32_t>& ram, const uint32_t* pos) {
    uint64_t h0 = 0x9e3779b97f4a7c15ull;
    uint64_t h1 = 0xbf58476d1ce4e5b9ull;
    uint64_t h2 = 0x94d049bb133111ebull;
    uint64_t h3 = 0x517cc1b727220a95ull;
    const size_t n64 = ram.size() / 2u;
    uint64_t w64[4];
    for (size_t i = 0u; i + 4u <= n64; i += 4u) {
        std::memcpy(w64, ram.data() + i * 2u, 32u);
        h0 = (h0 ^ w64[0]) * 0x100000001b3ull;
        h1 = (h1 ^ w64[1]) * 0x100000001b3ull;
        h2 = (h2 ^ w64[2]) * 0x100000001b3ull;
        h3 = (h3 ^ w64[3]) * 0x100000001b3ull;
    }
    for (size_t i = (n64 & ~size_t{3}) * 2u; i < ram.size(); ++i) {
        h0 = (h0 ^ ram[i]) * 0x100000001b3ull;
    }
    for (size_t i = 0u; i < 256u; i += 8u) {
        std::memcpy(w64, pos + i, 32u);
        h0 = (h0 ^ w64[0]) * 0x100000001b3ull;
        h1 = (h1 ^ w64[1]) * 0x100000001b3ull;
        h2 = (h2 ^ w64[2]) * 0x100000001b3ull;
        h3 = (h3 ^ w64[3]) * 0x100000001b3ull;
    }
    uint64_t h = h0 ^ (h1 * 0x9e3779b97f4a7c15ull) ^ (h2 * 0xbf58476d1ce4e5b9ull) ^ (h3 * 0x94d049bb133111ebull);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h ? h : 1ull;
}
} // namespace

[[gnu::noinline]] void Stage1FrontEnd::ExecuteMacroSlow(uint32_t method, const uint32_t* params, size_t param_count,
                                     uint32_t subch, uint64_t param0_gva, bool param0_indirect,
                                     uint64_t param1_gva, bool param1_indirect,
                                     uint64_t param4_gva, bool param4_indirect,
                                     uint64_t param5_gva, bool param5_indirect) {
    struct CurMacroGuard {
        Stage1FrontEnd* s;
        uint32_t prev_m;
        uint32_t prev_p[6];
        ~CurMacroGuard() {
            s->cur_macro_method_ = prev_m;
            std::memcpy(s->cur_macro_params_, prev_p, sizeof(prev_p));
        }
    } cur_macro_guard{this, cur_macro_method_, {cur_macro_params_[0], cur_macro_params_[1], cur_macro_params_[2],
                                                cur_macro_params_[3], cur_macro_params_[4], cur_macro_params_[5]}};
    cur_macro_method_ = method;
    std::memset(cur_macro_params_, 0, sizeof(cur_macro_params_));
    if (params != nullptr && param_count > 0u) {
        const size_t copy_n = param_count < 6u ? param_count : 6u;
        std::memcpy(cur_macro_params_, params, copy_n * sizeof(uint32_t));
    }
    if (subch == 0u && IsMaxwell3D()) {
        ExecuteMaxwellMme32((method - kM3dMacroBase) >> 1, params, param_count);
        return;
    }
    if (prof_frame_ && shadow_active_) ++prof_shadow_macro_calls_;
    const uint64_t tp_m0 = prof_frame_ ? platform::NowNs() : 0ull;
    const uint32_t tp_slot = ((method - kM3dMacroBase) >> 1) & 255u;
    struct MacroProfGuard {
        Stage1FrontEnd* s; uint64_t t0; uint32_t sl;
        ~MacroProfGuard() {
            if (t0 != 0ull) {
                const uint64_t dt = platform::NowNs() - t0;
                s->prof_macro_ns_ += dt;
                s->prof_macro_slot_ns_[sl] += dt;
                ++s->prof_macro_slot_cnt_[sl];
            }
        }
    } macro_prof{this, tp_m0, tp_slot};
    // Fast JIT path (also runs under prof_frame_ so live profiling measures true Zen 2 JIT hot spots).
    if (subch == 0u && !param0_indirect && !param1_indirect && !param4_indirect && !param5_indirect && !mme_dirty_) {
        const uint32_t slot = (method - kM3dMacroBase) >> 1;
        const bool shadow = shadow_ram_special_ ||
            (shadow_dirty_cnt_ && (shadow_saved_blk_mask_ & mme64_jit_.SlotWrittenBlkMask(slot)));
        const auto fs = shadow
                            ? mme64_jit_.GetOrCompileShadowFastSlot(slot, mme64_.SharedCode(),
                                                                    mme64_.SharedCodeSize(), mme64_.SlotStartPc(slot))
                            : mme64_jit_.GetFastSlot(slot);
        if (__builtin_expect(fs.fn != nullptr, 1)) {
            ++stats_.macro_calls;
            if (param_count == 4 && !shadow && TryPackedBind(slot, params)) return;
            if (__builtin_expect((param_count == 6u || param_count == 5u) &&
                                 TryExecDirectDrawParamFast(slot, method, params, param_count, shadow), 0)) {
                ClearPendingFifoIndirect();
                return;
            }
            bool slow_fast_skip = false;
            if (__builtin_expect(param_count == 6u && hle_dp_skip_cached_ && slot < 256u, 0)) {
                const uint8_t dk = mme_direct_dp_kind_[slot];
                const uint32_t topo = params[0] & 0xFu;
                if (dk == 1u && topo != 7u && topo != 8u) slow_fast_skip = PrepareDirectDrawParamSkip(slot);
            }
            if (__builtin_expect(fs.cf_mask & Mme64Jit::kCfDmaFifo, 0)) {
                mme64_.ClearDmaFifo();
                jit_ctx_.dma_fifo = nullptr;
                jit_ctx_.dma_fifo_pos = 0;
                jit_ctx_.dma_fifo_len = 0;
            }
            fs.fn(&jit_ctx_, params, param_count);
            if (__builtin_expect(slow_fast_skip, 0)) {
                pending_direct_dp_skip_ = false;
                pending_hle_cb_bank_ = 0u;
                pending_hle_bv_off_ = UINT32_MAX;
                pending_hle_bi_off_ = UINT32_MAX;
            }
            ClearPendingFifoIndirect();
            return;
        }
    }
    if (subch == 1u) {
        // Compute MME code upload (0x45) and position binding (0x47) are independent on Ampere.
        const bool own_code = channels_[cur_channel_].compute_uploaded;
        const bool own_pos = channels_[cur_channel_].compute_positions_bound;
        Mme64Interpreter* bank_ptr = nullptr;
        Mme64Jit* bank_jit_ptr = nullptr;
        EnsureComputeMacroBank(own_code, own_pos, bank_ptr, bank_jit_ptr);
        Mme64Interpreter& bank = *bank_ptr;
        Mme64Jit& bank_jit = *bank_jit_ptr;
        ++stats_.macro_calls;
        const uint32_t slot = (method - kM3dMacroBase) >> 1;
        uint32_t comp_synth[3]{};
        const uint32_t* eff_params = params;
        const uint64_t comp_ind_va = (param0_indirect && param0_gva != 0ull) ? param0_gva
                                   : ((param1_indirect && param1_gva != 0ull) ? param1_gva : 0ull);
        if (comp_ind_va != 0ull && param_count == 3u && slot < 256u) {
            uint8_t& ckind = (!own_code && !own_pos) ? comp_on3d_indirect_kind_[slot]
                                                     : comp_mme_indirect_kind_[slot];
            if (ckind == 0u && bank.HasMacro(slot)) {
                // Differential side-effect-free probe: classify a 3-param compute macro as
                // DispatchComputeIndirect when params[0] flows into MME64 data RAM (DWRITE, e.g.
                // Switch 2 0xE74 staging {gridX,gridY,gridZ} for the launch macro), data_upload
                // (0x6D), or inline QMD grid_dim_x (0xD4) — and NEVER into I2M upload setup
                // registers (0x60..0x64, 0x6C). Shared NVN2 pools can place normal pushbuffers
                // (e.g. 3-param I2M setup macro 0xE82) inside a GPU-written SSBO range;
                // misclassifying them smashes line_len to 0x7E740000 and drops subsequent uploads.
                struct CompProbeCtx {
                    uint32_t regs[0x800];
                    uint32_t sentinel;
                    bool wrote_p0_grid;
                    bool wrote_p0_upload_hdr;
                };
                auto run_probe = [&](uint32_t s0, bool& out_grid, bool& out_hdr) {
                    CompProbeCtx pctx{};
                    std::memcpy(pctx.regs, compute_regs_, sizeof(pctx.regs));
                    pctx.sentinel = s0;
                    uint32_t saved_dram[Mme64Interpreter::kDataRamWords];
                    uint32_t* dram = bank.DataRam();
                    if (dram != nullptr) std::memcpy(saved_dram, dram, sizeof(saved_dram));
                    auto p_read = [](uint32_t m, void* u) -> uint32_t {
                        const auto* pc = static_cast<const CompProbeCtx*>(u);
                        return m < 0x800u ? pc->regs[m] : 0u;
                    };
                    auto p_emit = [](uint32_t m, uint32_t v, void* u) {
                        auto* pc = static_cast<CompProbeCtx*>(u);
                        if (m < 0x800u) pc->regs[m] = v;
                        if ((m == 0x6Du || m == 0xD4u) && (v & 0x7FFFFFFFu) == pc->sentinel) {
                            pc->wrote_p0_grid = true;
                        }
                        if (((m >= 0x60u && m <= 0x64u) || m == 0x6Cu) && v == pc->sentinel) {
                            pc->wrote_p0_upload_hdr = true;
                        }
                    };
                    const uint32_t pp[3] = {s0, 0x00002222u, 0x00003333u};
                    bank.ClearDmaFifo();
                    bank.Execute(slot, pp, 3u, p_read, p_emit, &pctx, nullptr, nullptr, 0u);
                    bool wrote_p0_dram = false;
                    if (dram != nullptr) {
                        for (uint32_t k = 0u; k < Mme64Interpreter::kDataRamWords; ++k) {
                            if (dram[k] != saved_dram[k] && (dram[k] & 0x7FFFFFFFu) == s0) {
                                wrote_p0_dram = true;
                                break;
                            }
                        }
                        std::memcpy(dram, saved_dram, sizeof(saved_dram));
                    }
                    out_grid = pctx.wrote_p0_grid || wrote_p0_dram;
                    out_hdr = pctx.wrote_p0_upload_hdr;
                };
                bool g1 = false, h1 = false, g2 = false, h2 = false;
                run_probe(0x00001111u, g1, h1);
                run_probe(0x00004444u, g2, h2);
                ckind = (g1 && g2 && !h1 && !h2) ? 1u : 2u;
                platform::Log("stage1: Compute MME64 indirect probe slot=%u (m=0x%03x) -> kind=%u",
                              slot, method, static_cast<unsigned>(ckind));
            }
            if (ckind == 1u) {
                const uint32_t cs_idx = comp_ind_next_++ & 63u;
                comp_ind_gvas_[cs_idx] = comp_ind_va;
                comp_synth[0] = 0x7E740000u | cs_idx;
                comp_synth[1] = params[1] ? params[1] : 1u;
                comp_synth[2] = params[2] ? params[2] : 1u;
                eff_params = comp_synth;
            }
        }
        if (Mme64JitFn jit_fn = bank_jit.GetSlot(slot)) {
            if (bank_jit.SlotHasCf(slot)) {
                compute_jit_ctx_.end_next = 0;
                compute_jit_ctx_.loop_count = 0;
                compute_jit_ctx_.branch_taken = 0;
                compute_jit_ctx_.stopped = 0;
                compute_jit_ctx_.branch_cancels_end = 0;
                compute_jit_ctx_.step_budget = 4096;
            }
            if (bank_jit.SlotUsesDmaFifo(slot)) {
                bank.ClearDmaFifo();
                compute_jit_ctx_.dma_fifo = nullptr;
                compute_jit_ctx_.dma_fifo_pos = 0;
                compute_jit_ctx_.dma_fifo_len = 0;
            }
            jit_fn(&compute_jit_ctx_, eff_params, param_count);
            return;
        }
        if (bank.HasMacro(slot)) {
            bank.ClearDmaFifo();
            bank.Execute(slot, eff_params, param_count, compute_jit_ctx_.read_fn, compute_jit_ctx_.emit_fn, this,
                         compute_regs_, compute_method_needs_action_, 0x800u);
        }
        return;
    }
    Ensure3dOwner();
    if (mme_dirty_ && !mme_code_ram_.empty()) {
        const uint64_t h = HashMmeBankWords(mme_code_ram_, mme_positions_);
        mme_dirty_ = false;
        UpdateFast3dFlags();
        if (h != last_mme_bank_hash_) {
            last_mme_bank_hash_ = h;
            const uint32_t slots = mme64_.LoadSharedMacroBank(
                mme_code_ram_.data(), mme_code_ram_.size(), mme_positions_, 256);
            std::memset(mme_indirect_kind_, 0, sizeof(mme_indirect_kind_));
            std::memset(mme_packed_bind_, 0, sizeof(mme_packed_bind_));
            std::memset(mme_direct_dp_kind_, 0, sizeof(mme_direct_dp_kind_));
            std::memset(mme_direct_dp_abs_, 0, sizeof(mme_direct_dp_abs_));
            for (uint32_t i = 0; i < 256u; ++i) {
                mme_indirect_bv_delta_[i] = -1;
                mme_indirect_bi_delta_[i] = -1;
                mme_direct_dp_bv_off_[i] = -1;
                mme_direct_dp_bi_off_[i] = -1;
            }
            platform::Log("stage1: MME64 bank loaded (%u active macro slots, %u JIT-compiled, %u linear, %zu bytes)",
                          slots, mme64_jit_.CompiledSlotCount(), mme64_jit_.LinearSlotCount(), mme64_jit_.CodeBytesUsed());
        }
    }
    ++stats_.macro_calls;
    const uint32_t slot = (method - kM3dMacroBase) >> 1;
    auto get_jit_slot = [&](uint32_t s) -> Mme64JitFn {
        return !shadow_active_
                   ? mme64_jit_.GetSlot(s)
                   : mme64_jit_.GetOrCompileShadowSlot(s, mme64_.SharedCode(),
                                                       mme64_.SharedCodeSize(), mme64_.SlotStartPc(s));
    };
    if (prof_frame_ && !shadow_ram_special_ && mme64_jit_.SlotIsLinear(slot)) ++prof_linear_calls_;
    // GPU-indirect mesh draw macro (2 words {count, first} read from GPU-written SSBO)
    const uint64_t mesh_ind_va = (param0_indirect && param0_gva != 0ull) ? param0_gva
                               : ((param1_indirect && param1_gva != 0ull) ? param1_gva : 0ull);
    if (mesh_ind_va != 0ull && (regs_[kM3dMeshControl] & 1u) != 0u && param_count == 2u) {
        InvalidateSubseqFold();
        pending_indirect_gva_ = mesh_ind_va;
        pending_indirect_kind_ = 4u; // DrawMeshTasksIndirect
        const uint32_t p_synth[2] = {params[0] ? params[0] : 1u, params[1]};
        const size_t draws_before = draws_.size();
        if (Mme64JitFn jit_fn = get_jit_slot(slot)) {
            jit_ctx_.params = p_synth;
            jit_ctx_.param_count = 2u;
            if (mme64_jit_.SlotHasCf(slot)) {
                jit_ctx_.end_next = 0;
                jit_ctx_.loop_count = 0;
                jit_ctx_.branch_taken = 0;
                jit_ctx_.stopped = 0;
                jit_ctx_.branch_cancels_end = 0;
                jit_ctx_.step_budget = 4096;
            }
            if (mme64_jit_.SlotUsesDmaFifo(slot)) {
                mme64_.ClearDmaFifo();
                jit_ctx_.dma_fifo = nullptr;
                jit_ctx_.dma_fifo_pos = 0;
                jit_ctx_.dma_fifo_len = 0;
            }
            jit_fn(&jit_ctx_, p_synth, 2u);
        } else if (mme64_.HasMacro(slot)) {
            mme64_.Execute(slot, p_synth, 2u, jit_ctx_.read_fn, jit_ctx_.emit_fn, this,
                           regs_, method_needs_action_, kNumRegs);
        }
        if (draws_.size() == draws_before) {
            EmitDrawPacket(0u, 1u, false, mesh_ind_va);
        }
        pending_indirect_gva_ = 0;
        pending_indirect_kind_ = 0;
        return;
    }
    // Hardware GPU indirect-count macro (HLE_MultiDrawIndexedIndirectCount / HLE_MultiDrawIndirectCount layout)
    if (param_count >= 6u && param4_indirect && param4_gva != 0ull && param5_indirect && param5_gva != 0ull &&
        ExecuteIndirectCountMacro(slot, params, param_count, param4_gva, param5_gva)) {
        return;
    }
    // Hardware GPU indirect draw fast-path: when parameter 1 came from a separate GPFIFO segment
    // (indirect buffer in VRAM), auto-classify the macro once via side-effect-free probe and emit
    // a native GPU-indirect DrawPacket (vkCmdDrawIndexedIndirect / vkCmdDrawIndirect) with zero CPU readback!
    if (param1_indirect && param1_gva != 0 && slot < 256u && (param_count == 6u || param_count == 5u)) {
        uint8_t kind = mme_indirect_kind_[slot];
        if (kind == 0u && mme64_.HasMacro(slot)) {
            struct ProbeCtx {
                const Stage1FrontEnd* self;
                bool wrote_icnt;
                bool wrote_vcnt;
                bool wrote_draw;
                uint32_t cb_pos0;
                uint32_t cb_pos;
                int16_t bv_delta;
                int16_t bi_delta;
                size_t param_cnt;
            } pctx{this, false, false, false, regs_[kM3dCbPos], regs_[kM3dCbPos], -1, -1, param_count};
            const uint32_t p_probe[6] = {params[0], 0x1111u, 1u, 0x3333u, 0x4444u, 0x5555u};
            auto p_read = [](uint32_t m, void* u) -> uint32_t {
                const auto* pc = static_cast<const ProbeCtx*>(u);
                return m < kNumRegs ? pc->self->regs_[m] : 0u;
            };
            auto p_emit = [](uint32_t m, uint32_t v, void* u) {
                auto* pc = static_cast<ProbeCtx*>(u);
                if (m == kM3dCbPos) {
                    pc->cb_pos = v;
                } else if (m >= kM3dCbDataFirst && m <= kM3dCbDataLast) {
                    const int32_t d = static_cast<int32_t>(pc->cb_pos - pc->cb_pos0);
                    if (d >= 0 && d < 32768) {
                        if (pc->param_cnt == 6u) {
                            if (v == 0x4444u && pc->bv_delta < 0) pc->bv_delta = static_cast<int16_t>(d);
                            if (v == 0x5555u && pc->bi_delta < 0) pc->bi_delta = static_cast<int16_t>(d);
                        } else if (pc->param_cnt == 5u) {
                            if (v == 0x4444u && pc->bi_delta < 0) pc->bi_delta = static_cast<int16_t>(d);
                        }
                    }
                    pc->cb_pos += 4u;
                }
                if (m == kM3dIndexCount || m == kAmpereDrawIndexCount ||
                    m == kM3dIndex32First || m == kM3dIndex16First || m == kM3dIndex8First) {
                    pc->wrote_icnt = true;
                }
                if (m == kM3dVertexCount || m == kAmpereDrawVertexCount) pc->wrote_vcnt = true;
                if (m == kM3dDrawEnd || m == kAmpereDrawIndexCount || m == kAmpereDrawVertexCount ||
                    m == kM3dIndex32First || m == kM3dIndex16First || m == kM3dIndex8First) {
                    pc->wrote_draw = true;
                }
            };
            uint32_t probe_regs[kNumRegs];
            std::memcpy(probe_regs, regs_, kNumRegs * sizeof(uint32_t));
            // The interpreter shares its data RAM with the compute engine.
            // Redirect speculative DWRITEs even on rejected programs.
            uint32_t scratch[Mme64Interpreter::kDataRamWords];
            uint32_t* const live = mme64_.DataRam();
            std::memcpy(scratch, live, sizeof(scratch));
            mme64_.ShareDataRam(scratch);
            mme64_.Execute(slot, p_probe, param_count, p_read, p_emit, &pctx, probe_regs, method_needs_action_, kNumRegs);
            mme64_.ShareDataRam(live);
            if (pctx.wrote_draw && pctx.wrote_icnt && param_count == 6u) {
                kind = 2u; // DrawIndexedIndirect
            } else if (pctx.wrote_draw && pctx.wrote_vcnt && param_count == 5u) {
                kind = 1u; // DrawArraysIndirect
            } else {
                kind = 3u; // Non-indirect macro
            }
            mme_indirect_kind_[slot] = kind;
            auto& plan = mme_indirect_plan_[slot];
            plan.valid = (kind == 1u || kind == 2u) &&
                         VerifyIndirect(mme64_, slot, kind == 2u, plan.cb_pos, plan.vertex_id);
            mme_indirect_bv_delta_[slot] = pctx.bv_delta;
            mme_indirect_bi_delta_[slot] = pctx.bi_delta;
            platform::Log("stage1: MME64 indirect probe slot=%u (m=0x%03x) pc=%zu -> kind=%u (bv_d=%d bi_d=%d cb_pos=0x%x)",
                          slot, method, param_count, kind, static_cast<int>(pctx.bv_delta),
                          static_cast<int>(pctx.bi_delta), pctx.cb_pos0);
        }
        if (kind == 2u || kind == 1u) {
            const size_t draws_before = draws_.size();
            const uint32_t cb_pos0 = regs_[kM3dCbPos];
            const int16_t bvd = mme_indirect_bv_delta_[slot];
            const int16_t bid = mme_indirect_bi_delta_[slot];
            uint32_t hle_bank = 0u;
            if (bvd >= 0 || bid >= 0) {
                const uint64_t cb_va = (static_cast<uint64_t>(regs_[kM3dCbAddrHi]) << 32) | regs_[kM3dCbAddrLo];
                if ((cbuf_bound_mask_[0] & 1u) != 0u && bound_cbuf_va_[0][0] == cb_va) {
                    hle_bank = 0u;
                } else {
                    uint32_t bm = cbuf_bound_mask_[0] & ~1u;
                    while (bm != 0) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctz(bm));
                        bm &= bm - 1u;
                        if (bound_cbuf_va_[0][b] == cb_va) { hle_bank = b; break; }
                    }
                }
            }
            pending_hle_cb_bank_ = hle_bank;
            pending_hle_bv_off_ = (bvd >= 0) ? (cb_pos0 + static_cast<uint32_t>(bvd)) : UINT32_MAX;
            pending_hle_bi_off_ = (bid >= 0) ? (cb_pos0 + static_cast<uint32_t>(bid)) : UINT32_MAX;
            pending_indirect_bv_hint_ =
                (kind == 2u && param_count >= 5u && params[4] > 0u && params[4] < 0x1000000u)
                    ? static_cast<int32_t>(params[4])
                    : 0;
            InvalidateSubseqFold();
            pending_indirect_gva_ = param1_gva;
            pending_indirect_kind_ = kind;
            uint32_t p_synth[6]{};
            const uint32_t* eff_p = params;
            // GPU-written indirect buffers can hold stale floats/0xFFFFFFFF or instanceCount=N>1
            // at Stage 1 parse time; sanitize arguments and clamp params[2]=1 so the MME64 instancing
            // loop emits exactly one vkCmdDraw*Indirect (which reads the true instanceCount from GPU).
            const bool need_synth_indirect =
                params[1] == 0u || params[1] > 0x1000000u ||
                params[2] != 1u ||
                params[3] > 0x1000000u || params[4] > 0x1000000u ||
                (param_count >= 6u && params[5] > 0x100000u);
            if (need_synth_indirect) {
                p_synth[0] = params[0];
                p_synth[1] = (params[1] > 0u && params[1] <= 0x1000000u) ? params[1] : 3u;
                p_synth[2] = 1u;
                p_synth[3] = (params[3] <= 0x1000000u) ? params[3] : 0u;
                p_synth[4] = (params[4] <= 0x1000000u) ? params[4] : 0u;
                p_synth[5] = (param_count >= 6u && params[5] <= 0x100000u) ? params[5] : 0u;
                eff_p = p_synth;
            }
            if (!param0_indirect && !(regs_[kM3dMeshControl] & 1u) &&
                TryVerifiedIndirect(slot, eff_p, param_count, param1_gva)) {
                // The complete method stream was applied without entering the JIT.
            } else if (Mme64JitFn jit_fn = get_jit_slot(slot)) {
                jit_ctx_.params = eff_p;
                jit_ctx_.param_count = param_count;
                if (mme64_jit_.SlotHasCf(slot)) {
                    jit_ctx_.end_next = 0;
                    jit_ctx_.loop_count = 0;
                    jit_ctx_.branch_taken = 0;
                    jit_ctx_.stopped = 0;
                    jit_ctx_.branch_cancels_end = 0;
                    jit_ctx_.step_budget = 4096;
                }
                if (mme64_jit_.SlotUsesDmaFifo(slot)) {
                    mme64_.ClearDmaFifo();
                    jit_ctx_.dma_fifo = nullptr;
                    jit_ctx_.dma_fifo_pos = 0;
                    jit_ctx_.dma_fifo_len = 0;
                }
                jit_fn(&jit_ctx_, eff_p, param_count);
            } else if (mme64_.HasMacro(slot)) {
                mme64_.Execute(slot, eff_p, param_count, jit_ctx_.read_fn, jit_ctx_.emit_fn, this,
                               regs_, method_needs_action_, kNumRegs);
            }
            if (draws_.size() == draws_before) {
                regs_[kM3dDrawBegin] = params[0];
                jit_ctx_.cur_instance_idx = 0;
                jit_ctx_.cur_draw_subsequent = 0u;
                EmitDrawPacket(0u, 1u, kind == 2u, param1_gva);
            }
            pending_indirect_gva_ = 0;
            pending_indirect_kind_ = 0;
            pending_indirect_bv_hint_ = 0;
            pending_hle_cb_bank_ = 0;
            pending_hle_bv_off_ = UINT32_MAX;
            pending_hle_bi_off_ = UINT32_MAX;
            return;
        }
    }
    bool slow_dir_skip = false;
    if (__builtin_expect(subch == 0u && !IsMaxwell3D() && param_count == 6u && hle_dp_skip_cached_ &&
                         slot < 256u && !param0_indirect && !param1_indirect &&
                         !param4_indirect && !param5_indirect, 0)) {
        uint8_t dk = mme_direct_dp_kind_[slot];
        if (__builtin_expect(dk == 0u, 0)) {
            ProbeDirectDrawParamMacro(slot, method, params);
            dk = mme_direct_dp_kind_[slot];
        }
        const uint32_t topo = params[0] & 0xFu;
        if (dk == 1u && topo != 7u && topo != 8u) slow_dir_skip = PrepareDirectDrawParamSkip(slot);
    }
    if (Mme64JitFn jit_fn = get_jit_slot(slot)) {
        jit_ctx_.params = params;
        jit_ctx_.param_count = param_count;
        if (mme64_jit_.SlotHasCf(slot)) {
            jit_ctx_.end_next = 0;
            jit_ctx_.loop_count = 0;
            jit_ctx_.branch_taken = 0;
            jit_ctx_.stopped = 0;
            jit_ctx_.branch_cancels_end = 0;
            jit_ctx_.step_budget = 4096;
        }
        if (mme64_jit_.SlotUsesDmaFifo(slot)) {
            mme64_.ClearDmaFifo();
            jit_ctx_.dma_fifo = nullptr;
            jit_ctx_.dma_fifo_pos = 0;
            jit_ctx_.dma_fifo_len = 0;
        }
        jit_fn(&jit_ctx_, params, param_count);
        if (__builtin_expect(slow_dir_skip, 0)) {
            pending_direct_dp_skip_ = false;
            pending_hle_cb_bank_ = 0u;
            pending_hle_bv_off_ = UINT32_MAX;
            pending_hle_bi_off_ = UINT32_MAX;
        }
        ClearPendingFifoIndirect();
        return;
    }
    if (mme64_.HasMacro(slot)) {
        mme64_.Execute(slot, params, param_count, jit_ctx_.read_fn, jit_ctx_.emit_fn, this,
                       regs_, method_needs_action_, kNumRegs);
        if (__builtin_expect(slow_dir_skip, 0)) {
            pending_direct_dp_skip_ = false;
            pending_hle_cb_bank_ = 0u;
            pending_hle_bv_off_ = UINT32_MAX;
            pending_hle_bi_off_ = UINT32_MAX;
        }
        ClearPendingFifoIndirect();
    } else {
        if (__builtin_expect(slow_dir_skip, 0)) {
            pending_direct_dp_skip_ = false;
            pending_hle_cb_bank_ = 0u;
            pending_hle_bv_off_ = UINT32_MAX;
            pending_hle_bi_off_ = UINT32_MAX;
        }
        EmitDrawPacket(3, 1);
    }
}

void Stage1FrontEnd::WriteGuestBytes(uint64_t gva, const void* src, size_t len) {
    if (!gpu_va_fn_ || !src || len == 0 || gva < 0x100000ull) return;
    if (__builtin_expect(HasDeferredInlineOverlay(gva, len), 0)) {
        if (RecordInlineSsboWrite(gva, src, len, /*defer_guest=*/false,
                                  MayTouchGpuWrittenSsbo(gva, len)) && !gpu_copies_.empty()) {
            NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), gva, len);
        }
    }
    PreSnapshotOverlappingVbRanges(gva, len);
    MarkInlineCbuf(gva, len);
    auto mark_ptr = [&](const uint8_t* dst, size_t chunk) {
        MarkDirtyHostPtr(dst, chunk);
    };
    const auto* s = static_cast<const uint8_t*>(src);
    size_t done = 0;
    if (gpu_va_span_fn_ != nullptr) {
        while (done < len) {
            uint64_t contig = 0;
            uint8_t* dst = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
            if (dst == nullptr || contig == 0) break;
            const size_t chunk = (len - done < contig) ? (len - done) : static_cast<size_t>(contig);
            std::memcpy(dst, s + done, chunk);
            mark_ptr(dst, chunk);
            done += chunk;
        }
        return;
    }
    while (done < len) {
        const uint64_t cur = gva + done;
        const size_t pg_rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
        const size_t chunk = (len - done < pg_rem) ? (len - done) : pg_rem;
        uint8_t* dst = gpu_va_fn_(cur, gpu_va_user_);
        if (dst != nullptr) {
            std::memcpy(dst, s + done, chunk);
            mark_ptr(dst, chunk);
        }
        done += chunk;
    }
}

void Stage1FrontEnd::InvalidateGuestCbuf(uint64_t gva, uint64_t size) {
    if (size == 0 || gva < 0x100000ull) return;
    last_inline_cb_epoch_ = 0u;
    const uint64_t end = gva + size;
    const uint32_t st_max = ((cbuf_bound_mask_[2] | cbuf_bound_mask_[3] | cbuf_bound_mask_[4]) != 0u) ? 5u : 2u;
    const uint32_t* first = (size <= 65536u) ? cbuf_candidates_[CbufBindingBucket(gva)] : nullptr;
    const uint32_t* last = (size <= 65536u) ? cbuf_candidates_[CbufBindingBucket(end - 1u)] : nullptr;
    for (uint32_t st = 0; st < st_max; ++st) {
        uint32_t bm = cbuf_bound_mask_[st];
        if (first != nullptr) bm &= (first[st] | last[st]);
        while (bm != 0) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            const uint64_t bva = bound_cbuf_va_[st][sl];
            const uint64_t bsz = bound_cbuf_size_[st][sl] ? bound_cbuf_size_[st][sl] : 256ull;
            if (bva < end && (bva + bsz) > gva) {
                const uint32_t sbit = 1u << sl;
                cbuf_dirty_mask_[st] |= sbit;
                if ((cbuf_is_inline_mask_[st] & sbit) == 0u) {
                    cbuf_is_inline_mask_[st] |= sbit;
                    ++cbuf_ver_;
                }
                const uint32_t fslot = static_cast<uint32_t>((((bva >> 8) ^ (bva >> 20)) & (kCbufCacheSets - 1u)) << 1);
                if (cbuf_frame_cache_[fslot].gva == bva) cbuf_frame_cache_[fslot].epoch = 0;
                if (cbuf_frame_cache_[fslot + 1u].gva == bva) cbuf_frame_cache_[fslot + 1u].epoch = 0;
            }
        }
    }
    InvalidateCbufFrameCacheRange(gva, size, /*mark_inline_bits=*/true);
}


[[gnu::noinline]] void Stage1FrontEnd::WriteSwappedGuestBytes(uint64_t dst_addr, const uint8_t* src, size_t len) {
    alignas(32) uint8_t swap_tmp[16384];
    size_t off = 0;
    while (off < len) {
        const size_t piece = ((len - off) < sizeof(swap_tmp)) ? (len - off) : sizeof(swap_tmp);
        const uint8_t* sp = src + off;
        for (size_t k = 0; k + 3 < piece; k += 4) {
            swap_tmp[k + 0] = sp[k + 2];
            swap_tmp[k + 1] = sp[k + 1];
            swap_tmp[k + 2] = sp[k + 0];
            swap_tmp[k + 3] = sp[k + 3];
        }
        WriteGuestBytes(dst_addr + off, swap_tmp, piece);
        off += piece;
    }
}

[[gnu::noinline]] void Stage1FrontEnd::FillGuestBytes(uint64_t dst_addr, uint64_t total_bytes, uint32_t val, uint32_t comp_sz) {
    alignas(16) uint8_t fill_buf[65536];
    const size_t fill_init = (total_bytes < sizeof(fill_buf))
                                 ? static_cast<size_t>(total_bytes)
                                 : sizeof(fill_buf);
    if (comp_sz == 4u) {
        auto* w = reinterpret_cast<uint32_t*>(fill_buf);
        const size_t cnt = fill_init / 4u;
        for (size_t k = 0; k < cnt; ++k) w[k] = val;
    } else if (comp_sz == 2u) {
        auto* w = reinterpret_cast<uint16_t*>(fill_buf);
        const size_t cnt = fill_init / 2u;
        for (size_t k = 0; k < cnt; ++k) w[k] = static_cast<uint16_t>(val);
    } else {
        std::memset(fill_buf, static_cast<int>(val & 0xFFu), fill_init);
    }
    size_t done = 0;
    const size_t total_sz = static_cast<size_t>(total_bytes);
    while (done < total_sz) {
        const size_t chunk = (total_sz - done < sizeof(fill_buf))
                                 ? (total_sz - done)
                                 : sizeof(fill_buf);
        WriteGuestBytes(dst_addr + done, fill_buf, chunk);
        done += chunk;
    }
}

void Stage1FrontEnd::EnsureComputeMacroBank(bool own_code, bool own_pos,
                                            Mme64Interpreter*& out_bank, Mme64Jit*& out_jit) {
    if (!own_code && !own_pos) {
        out_bank = &compute_on3d_mme64_;
        out_jit = &compute_on3d_mme64_jit_;
        if (compute_on3d_dirty_) {
            compute_on3d_dirty_ = false;
            const uint64_t h = HashMmeBankWords(mme_code_ram_, mme_positions_);
            if (h != last_comp_on3d_bank_hash_) {
                last_comp_on3d_bank_hash_ = h;
                compute_on3d_mme64_.LoadSharedMacroBank(mme_code_ram_.data(), mme_code_ram_.size(),
                                                        mme_positions_, 256);
                std::memset(comp_on3d_indirect_kind_, 0, sizeof(comp_on3d_indirect_kind_));
            }
        }
        return;
    }
    out_bank = &compute_mme64_;
    out_jit = &compute_mme64_jit_;
    const bool source_changed =
        compute_mme_dirty_ ||
        compute_mme_loaded_code_own_ != own_code ||
        compute_mme_loaded_pos_own_ != own_pos ||
        ((!own_code || !own_pos) && compute_on3d_dirty_);
    if (source_changed) {
        const auto& code_ram = own_code ? compute_mme_code_ram_ : mme_code_ram_;
        const uint32_t* positions = own_pos ? compute_mme_positions_ : mme_positions_;
        compute_mme_dirty_ = false;
        compute_mme_loaded_code_own_ = own_code;
        compute_mme_loaded_pos_own_ = own_pos;
        if (!own_code && !own_pos) compute_on3d_dirty_ = false;
        const uint64_t h = HashMmeBankWords(code_ram, positions);
        if (h != last_comp_mme_bank_hash_) {
            last_comp_mme_bank_hash_ = h;
            const uint32_t slots = compute_mme64_.LoadSharedMacroBank(
                code_ram.data(), code_ram.size(), positions, 256);
            std::memset(comp_mme_indirect_kind_, 0, sizeof(comp_mme_indirect_kind_));
            platform::Log("stage1: Compute MME64 bank loaded (code=%s pos=%s, %u active macro slots, %u JIT-compiled)",
                          own_code ? "comp" : "3d", own_pos ? "comp" : "3d",
                          slots, compute_mme64_jit_.CompiledSlotCount());
        }
    }
}

uint64_t Stage1FrontEnd::ApplyMmeDmaReduction(uint32_t control, uint64_t current, uint64_t operand,
                                              bool is_64) noexcept {
    const uint32_t op = control & 7u;
    const bool is_signed = ((control >> 4) & 3u) == 1u;
    if (is_64) {
        switch (op) {
        case 0u: return current + operand;
        case 1u: return is_signed ? static_cast<uint64_t>(std::min(static_cast<int64_t>(current), static_cast<int64_t>(operand)))
                                  : std::min(current, operand);
        case 2u: return is_signed ? static_cast<uint64_t>(std::max(static_cast<int64_t>(current), static_cast<int64_t>(operand)))
                                  : std::max(current, operand);
        case 3u: return (current >= operand) ? 0ull : (current + 1ull);
        case 4u: return (current == 0ull || current > operand) ? operand : (current - 1ull);
        case 5u: return current & operand;
        case 6u: return current | operand;
        case 7u: return current ^ operand;
        default: return current;
        }
    }
    const uint32_t cur32 = static_cast<uint32_t>(current);
    const uint32_t op32 = static_cast<uint32_t>(operand);
    switch (op) {
    case 0u: return static_cast<uint32_t>(cur32 + op32);
    case 1u: return is_signed ? static_cast<uint32_t>(std::min(static_cast<int32_t>(cur32), static_cast<int32_t>(op32)))
                              : std::min(cur32, op32);
    case 2u: return is_signed ? static_cast<uint32_t>(std::max(static_cast<int32_t>(cur32), static_cast<int32_t>(op32)))
                              : std::max(cur32, op32);
    case 3u: return (cur32 >= op32) ? 0u : (cur32 + 1u);
    case 4u: return (cur32 == 0u || cur32 > op32) ? op32 : (cur32 - 1u);
    case 5u: return cur32 & op32;
    case 6u: return cur32 | op32;
    case 7u: return cur32 ^ op32;
    default: return cur32;
    }
}

void Stage1FrontEnd::ExecuteMmeDmaOp(uint32_t method, uint32_t value, const uint32_t* reg_file,
                                     bool is_compute) {
    const uint32_t ram = reg_file[kM3dMmeDmaRamIndex];
    uint32_t* dram = channels_[cur_channel_].dram;
    if (method == kM3dMmeDmaSync) {
        if (ram < Mme64Interpreter::kDataRamWords) {
            dram[ram] = value;
        }
        MarkComputeBarrier(5u);
        return;
    }
    const uint64_t addr = (static_cast<uint64_t>(reg_file[kM3dMmeDmaSrcHi] & 0x1FFFFFFu) << 32) |
                          reg_file[kM3dMmeDmaSrcLo];
    auto sync_sem_words = [&](uint64_t wbase, const uint32_t* wdata, uint32_t wcnt) {
        if (sem_table_used_ == 0u || wcnt > 32u) return;
        for (uint32_t wi = 0u; wi < wcnt; ++wi) {
            const uint64_t wva = wbase + static_cast<uint64_t>(wi) * 4ull;
            const uint32_t h = SemSlotHash(wva);
            for (uint32_t pr = 0u; pr <= sem_table_mask_; ++pr) {
                SemEntry& e = sem_table_[(h + pr) & sem_table_mask_];
                if (e.addr == 0ull) break;
                if (e.addr == wva) {
                    e.value = wdata[wi];
                    ++report_generation_;
                    if (parked_channels_ != 0 && !resume_pending_) {
                        for (uint32_t s = 0u; s < channel_count_; ++s) {
                            if (channels_[s].suspended &&
                                (channels_[s].acq_addr == wva || channels_[s].acq_addr + 4ull == wva ||
                                 channels_[s].acq_addr + 0x1000ull == wva || channels_[s].acq_addr + 0x1004ull == wva)) {
                                resume_pending_ = true;
                                ++parked_match_gen_;
                                break;
                            }
                        }
                    }
                    break;
                }
            }
        }
    };
    auto read_guest_words = [&](uint64_t gva, uint32_t* dst_w, uint32_t n_words) {
        if (n_words == 0u) return;
        const size_t total = static_cast<size_t>(n_words) * 4u;
        if (__builtin_expect(raw_capture_active_, 0)) {
            NoteRawCaptureReadRange(gva, total);
        }
        auto* dst_b = reinterpret_cast<uint8_t*>(dst_w);
        if (gpu_va_span_fn_ != nullptr) {
            const uint32_t pg_off = static_cast<uint32_t>(gva & 0xFFFull);
            if (__builtin_expect(total <= 0x1000u && pg_off + total <= 0x1000u, 1)) {
                const uint64_t pg = gva & ~0xFFFull;
                auto& dc = dma_read_span_cache_[((pg >> 12) ^ (pg >> 20)) & 7u];
                if (dc.epoch == dma_read_epoch_ && dc.page_gva == pg && dc.ptr != nullptr) {
                    std::memcpy(dst_b, dc.ptr + pg_off, total);
                } else {
                    uint64_t c = 0ull;
                    const uint8_t* p = gpu_va_span_fn_(pg, &c, gpu_va_span_user_);
                    if (p != nullptr && c >= static_cast<uint64_t>(pg_off) + total) {
                        dc = {pg, p, c, dma_read_epoch_};
                        std::memcpy(dst_b, p + pg_off, total);
                    } else {
                        size_t done = 0;
                        while (done < total) {
                            uint64_t contig = 0ull;
                            const uint8_t* fp = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                            if (fp == nullptr || contig == 0ull) break;
                            const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
                            std::memcpy(dst_b + done, fp, take);
                            done += take;
                        }
                    }
                }
            } else {
                size_t done = 0;
                while (done < total) {
                    uint64_t contig = 0;
                    const uint8_t* p = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                    if (p == nullptr || contig == 0) break;
                    const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
                    std::memcpy(dst_b + done, p, take);
                    done += take;
                }
            }
        } else if (gpu_va_fn_ != nullptr) {
            for (uint32_t i = 0; i < n_words; ++i) {
                const uint8_t* p = gpu_va_fn_(gva + static_cast<uint64_t>(i) * 4ull, gpu_va_user_);
                if (p == nullptr) break;
                std::memcpy(&dst_w[i], p, 4);
            }
        }
        if (__builtin_expect(HasDeferredInlineOverlay(gva, total), 0)) {
            ApplyDeferredInlineOverlay(gva, dst_b, total);
        }
        if (sem_table_used_ > 0u && n_words <= 32u) {
            sem_words_.Visit(gva, n_words, [&](uint32_t i) {
                const uint64_t wva = gva + i * 4ull;
                const uint32_t h = SemSlotHash(wva);
                for (uint32_t p = 0u; p <= sem_table_mask_; ++p) {
                    const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
                    if (!e.addr) break;
                    if (e.addr == wva) {
                        dst_w[i] = e.value;
                        break;
                    }
                }
            });
        }
        if (!occ_queries_.empty()) {
            occ_words_.Visit(gva, n_words, [&](uint32_t i) {
                LookupOccFrameAddr(gva + i * 4ull, &dst_w[i]);
            });
        }
    };
    if (method == kM3dMmeDmaRead) {
        const uint32_t max_w = (ram < Mme64Interpreter::kDataRamWords)
                                   ? (Mme64Interpreter::kDataRamWords - ram)
                                   : 0u;
        const uint32_t n = (value < 0x1000u ? value : 0x1000u);
        const uint32_t words_to_read = (n < max_w) ? n : max_w;
        read_guest_words(addr, &dram[ram], words_to_read);
#ifndef MARIACHII_PUBLIC_BUILD
        if (words_to_read > 0u && mme_dma_gw_logs_ < 32u &&
            MayTouchGpuWrittenSsbo(addr, static_cast<uint64_t>(words_to_read) * 4ull) &&
            IsInsideGpuWrittenSsbo(addr, static_cast<uint64_t>(words_to_read) * 4ull)) {
            ++mme_dma_gw_logs_;
            platform::Log("stage1: mme_dma_gw op=0x%x src=0x%llx n=%u dst=%u comp=%d cur_macro=0x%x params=[0x%x,0x%x,0x%x,0x%x,0x%x,0x%x]",
                          method, static_cast<unsigned long long>(addr), words_to_read, ram, is_compute ? 1 : 0,
                          cur_macro_method_, cur_macro_params_[0], cur_macro_params_[1], cur_macro_params_[2],
                          cur_macro_params_[3], cur_macro_params_[4], cur_macro_params_[5]);
        }
#endif
        return;
    }
    if (method == kM3dMmeDmaReadFifoed) {
        const uint32_t n = (value < 0x1000u) ? value : 0x1000u;
        if (n > 0u) {
            Mme64Interpreter* target_bank = &mme64_;
            Mme64JitCtx* target_ctx = &jit_ctx_;
            if (is_compute) {
                const bool pure_3d = !channels_[cur_channel_].compute_uploaded &&
                                     !channels_[cur_channel_].compute_positions_bound;
                target_bank = pure_3d ? &compute_on3d_mme64_ : &compute_mme64_;
                target_ctx = &compute_jit_ctx_;
            }
            uint32_t* dst_w = target_bank->AppendDmaFifo(n);
            read_guest_words(addr, dst_w, n);
            if (!is_compute) {
                const bool need_gw_chk = (n == 1u || n == 4u || n == 5u);
                const bool hits_gw = need_gw_chk &&
                                     MayTouchGpuWrittenSsbo(addr, static_cast<uint64_t>(n) * 4ull) &&
                                     IsInsideGpuWrittenSsbo(addr, static_cast<uint64_t>(n) * 4ull);
#ifndef MARIACHII_PUBLIC_BUILD
                if (hits_gw && mme_dma_gw_logs_ < 32u) {
                    ++mme_dma_gw_logs_;
                    platform::Log("stage1: mme_dma_gw op=0x%x src=0x%llx n=%u dst=0 cur_macro=0x%x params=[0x%x,0x%x,0x%x,0x%x,0x%x,0x%x]",
                                  method, static_cast<unsigned long long>(addr), n, cur_macro_method_,
                                  cur_macro_params_[0], cur_macro_params_[1], cur_macro_params_[2],
                                  cur_macro_params_[3], cur_macro_params_[4], cur_macro_params_[5]);
                }
#endif
                if (n == 1u && hits_gw) {
                    pending_fifo_indirect_count_gva_ = addr;
                    if (dst_w[0] == 0u) dst_w[0] = 1u;
                }
                if ((n == 4u || n == 5u) &&
                    (hits_gw || (!computes_.empty() && dst_w[0] == 0u && dst_w[1] == 0u))) {
                    pending_fifo_indirect_gva_ = addr;
                    pending_fifo_hle_bv_off_ = UINT32_MAX;
                    pending_fifo_hle_bi_off_ = UINT32_MAX;
                    fifo_sentinel_seq_ = (fifo_sentinel_seq_ + 1u) & 0x7FFFu;
                    if (fifo_sentinel_seq_ == 0u) fifo_sentinel_seq_ = 1u;
                    cur_fifo_bv_sentinel_ = 0x5A5A0000u | (fifo_sentinel_seq_ << 1);
                    cur_fifo_bi_sentinel_ = cur_fifo_bv_sentinel_ | 1u;
                    dst_w[0] = 3u;
                    dst_w[1] = 1u;
                    if (n == 4u) {
                        dst_w[2] = cur_fifo_bv_sentinel_;
                        dst_w[3] = cur_fifo_bi_sentinel_;
                    } else {
                        dst_w[2] = 0u;
                        dst_w[3] = cur_fifo_bv_sentinel_;
                        dst_w[4] = cur_fifo_bi_sentinel_;
                    }
                }
            }
            target_ctx->dma_fifo = target_bank->DmaFifoData();
            target_ctx->dma_fifo_len = static_cast<uint32_t>(target_bank->DmaFifoSize());
        }
        return;
    }
    if (method == kM3dMmeDmaWrite) {
        const uint32_t words = (value < 0x1000u) ? value : 0x1000u;
        if (words == 0u || addr < 0x100000ull || gpu_va_fn_ == nullptr) return;
        const size_t write_bytes = static_cast<size_t>(words) * 4u;
        uint32_t tmp[0x1000];
        for (uint32_t i = 0u; i < words; ++i) {
            tmp[i] = (ram + i < Mme64Interpreter::kDataRamWords) ? dram[ram + i] : 0u;
        }
        bool skip_guest_ram = false;
        if (MayTouchGpuWrittenSsbo(addr, write_bytes)) {
            const bool defer_guest = (!passes_.empty() || !computes_.empty()) &&
                                     IsInsideGpuWrittenSsbo(addr, write_bytes);
            const bool rec = RecordInlineSsboWrite(addr, tmp, write_bytes, defer_guest);
            skip_guest_ram = rec && defer_guest;
            if (skip_guest_ram && !gpu_copies_.empty()) {
                NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), addr, write_bytes);
            }
        }
        if (!skip_guest_ram) {
            WriteGuestBytes(addr, reinterpret_cast<const uint8_t*>(tmp), write_bytes);
        }
        sync_sem_words(addr, tmp, words);
        MarkInlineCbuf(addr, write_bytes);
        InvalidateGuestCbuf(addr, write_bytes);
        if (dma_tex_invalidations_.size() < 16384u) {
            dma_tex_invalidations_.push_back({addr, write_bytes});
        }
        return;
    }
    if (method == kM3dMmeDmaReduction) {
        if (addr < 0x100000ull || gpu_va_fn_ == nullptr) return;
        const bool is_64 = ((value >> 8) & 1u) != 0u;
        const uint32_t n_words = is_64 ? 2u : 1u;
        const size_t rw_bytes = static_cast<size_t>(n_words) * 4u;
        uint32_t cur_w[2]{0u, 0u};
        read_guest_words(addr, cur_w, n_words);
        const uint64_t current = is_64
                                     ? (static_cast<uint64_t>(cur_w[0]) | (static_cast<uint64_t>(cur_w[1]) << 32))
                                     : static_cast<uint64_t>(cur_w[0]);
        const uint32_t op_lo = (ram < Mme64Interpreter::kDataRamWords) ? dram[ram] : 0u;
        const uint32_t op_hi = (is_64 && ram + 1u < Mme64Interpreter::kDataRamWords) ? dram[ram + 1u] : 0u;
        const uint64_t operand = is_64
                                     ? (static_cast<uint64_t>(op_lo) | (static_cast<uint64_t>(op_hi) << 32))
                                     : static_cast<uint64_t>(op_lo);
        const uint64_t res = ApplyMmeDmaReduction(value, current, operand, is_64);
        uint32_t out_w[2]{static_cast<uint32_t>(res & 0xFFFFFFFFull), static_cast<uint32_t>(res >> 32)};
        bool skip_guest_ram = false;
        if (MayTouchGpuWrittenSsbo(addr, rw_bytes)) {
            const bool defer_guest = (!passes_.empty() || !computes_.empty()) &&
                                     IsInsideGpuWrittenSsbo(addr, rw_bytes);
            const bool rec = RecordInlineSsboWrite(addr, out_w, rw_bytes, defer_guest);
            skip_guest_ram = rec && defer_guest;
            if (skip_guest_ram && !gpu_copies_.empty()) {
                NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), addr, rw_bytes);
            }
        }
        if (!skip_guest_ram) {
            WriteGuestBytes(addr, reinterpret_cast<const uint8_t*>(out_w), rw_bytes);
        }
        sync_sem_words(addr, out_w, n_words);
        MarkInlineCbuf(addr, rw_bytes);
        InvalidateGuestCbuf(addr, rw_bytes);
        return;
    }
}


} // namespace mariachii::gpu
