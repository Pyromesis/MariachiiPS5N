// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "kernel/microkernel_internal.h"
#include "gpu/parallel_recorder.h"
#include "kernel/clock_domains.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>

#include <cstdio>
#include <cstring>

namespace mariachii::kernel {

KernelStats Microkernel::GetStats() const {
    KernelStats out{};
    for (const auto& s : core_stats_) {
        out.svc_total += s.svc_total.load(std::memory_order_relaxed);
        out.svc_wait_addr += s.wait_addr.load(std::memory_order_relaxed);
        out.svc_signal_addr += s.signal_addr.load(std::memory_order_relaxed);
        out.svc_signal_fast_empty += s.signal_fast_empty.load(std::memory_order_relaxed);
        out.svc_sleep_yield += s.sleep_yield.load(std::memory_order_relaxed);
    }
    return out;
}

void Microkernel::ResetStats() {
    for (auto& s : core_stats_) {
        s.svc_total.store(0, std::memory_order_relaxed);
        s.wait_addr.store(0, std::memory_order_relaxed);
        s.signal_addr.store(0, std::memory_order_relaxed);
        s.signal_fast_empty.store(0, std::memory_order_relaxed);
        s.sleep_yield.store(0, std::memory_order_relaxed);
        s.jit_ns.store(0, std::memory_order_relaxed);
        s.fsvc_ns.store(0, std::memory_order_relaxed);
        s.ssvc_ns.store(0, std::memory_order_relaxed);
        s.lock_ns.store(0, std::memory_order_relaxed);
        s.jit_exits.store(0, std::memory_order_relaxed);
    }
}

void Microkernel::LogCoreProfile(uint64_t pres_delta) {
    if (pres_delta == 0u) return;
    const double inv = 1.0 / (static_cast<double>(pres_delta) * 1e6);
    const double inv_f = 1.0 / static_cast<double>(pres_delta);
    char buf[512];
    int pos = std::snprintf(buf, sizeof(buf), "PROF_GUEST_CORES(%lluf):", static_cast<unsigned long long>(pres_delta));
    double sum_ex_fsvc = 0.0, sum_ex_ssvc = 0.0, sum_ex_slice = 0.0;
    double core_c1_j = 0.0;
    for (uint32_t c = 0; c < 6u && pos < static_cast<int>(sizeof(buf)) - 80; ++c) {
        auto& s = core_stats_[c];
        const double jms = static_cast<double>(s.jit_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double fms = static_cast<double>(s.fsvc_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double sms = static_cast<double>(s.ssvc_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double lms = static_cast<double>(s.lock_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double ex = static_cast<double>(s.jit_exits.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_fsvc += static_cast<double>(s.ex_fsvc.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_ssvc += static_cast<double>(s.ex_ssvc.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_slice += static_cast<double>(s.ex_slice.exchange(0, std::memory_order_relaxed)) * inv_f;
        if (c == 1u) core_c1_j = jms;
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                             " c%u[j=%.1f f=%.1f s=%.1f l=%.1f x=%.0f]", c, jms, fms, sms, lms, ex);
    }
    const double mj = static_cast<double>(main_jit_ns_.exchange(0, std::memory_order_relaxed)) * inv;
    const double ml = static_cast<double>(main_lock_ns_.exchange(0, std::memory_order_relaxed)) * inv;
    platform::Log("%s main[j=%.1f l=%.1f] ex[f=%.0f s=%.0f sl=%.0f]", buf, mj, ml, sum_ex_fsvc, sum_ex_ssvc, sum_ex_slice);
    static uint32_t s_heavy_logs = 0;
    struct ThrSnap {
        int slot; uint32_t core; uint64_t mask; int32_t prio;
        double j; double l; double x; double sw; double sm; double si;
    };
    ThrSnap top[20]{};
    uint32_t ntop = 0;
    for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
        auto& t = guest_threads_[i];
        const uint64_t jn = __atomic_exchange_n(&t.prof_jit_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t ln = __atomic_exchange_n(&t.prof_lock_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t ex = __atomic_exchange_n(&t.prof_exits, 0ull, __ATOMIC_RELAXED);
        const uint64_t swn = __atomic_exchange_n(&t.prof_svc_wait_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t smn = __atomic_exchange_n(&t.prof_svc_mtx_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t sin = __atomic_exchange_n(&t.prof_svc_ipc_ns, 0ull, __ATOMIC_RELAXED);
        if (!t.used || (jn == 0 && ln == 0)) continue;
        const double tj = static_cast<double>(jn) * inv;
        const double tl = static_cast<double>(ln) * inv;
        if (tj < 0.3 && tl < 0.4) continue;
        const uint32_t tc = __atomic_load_n(&t.core_id, __ATOMIC_RELAXED);
        const uint64_t tm = __atomic_load_n(&t.core_mask, __ATOMIC_RELAXED);
        ThrSnap ts{static_cast<int>(i), tc, tm, t.priority, tj, tl, static_cast<double>(ex) * inv_f,
                   static_cast<double>(swn) * inv, static_cast<double>(smn) * inv, static_cast<double>(sin) * inv};
        if (ntop < 20u) {
            top[ntop++] = ts;
        } else {
            uint32_t mn = 0;
            for (uint32_t k = 1; k < 20u; ++k) {
                if (top[k].j + top[k].l < top[mn].j + top[mn].l) mn = k;
            }
            if (ts.j + ts.l > top[mn].j + top[mn].l) top[mn] = ts;
        }
    }
    for (uint32_t a = 0; a < ntop; ++a) {
        for (uint32_t b = a + 1u; b < ntop; ++b) {
            if (top[b].j + top[b].l > top[a].j + top[a].l) {
                const ThrSnap tmp = top[a]; top[a] = top[b]; top[b] = tmp;
            }
        }
    }
    struct SvcSnap { uint32_t id; double cnt; double ms; };
    SvcSnap stop[8]{};
    uint32_t nstop = 0;
    for (uint32_t s = 0; s < 128u; ++s) {
        const uint64_t sc = svc_prof_cnt_[s].exchange(0, std::memory_order_relaxed);
        const uint64_t sn = svc_prof_ns_[s].exchange(0, std::memory_order_relaxed);
        if (sc == 0) continue;
        SvcSnap ss{s, static_cast<double>(sc) * inv_f, static_cast<double>(sn) * inv};
        if (nstop < 8u) {
            stop[nstop++] = ss;
        } else {
            uint32_t mn = 0;
            for (uint32_t k = 1; k < 8u; ++k) {
                if (stop[k].cnt < stop[mn].cnt) mn = k;
            }
            if (ss.cnt > stop[mn].cnt) stop[mn] = ss;
        }
    }
    if (core_c1_j >= 10.2 && core_c1_j < 40.0 && s_heavy_logs < 6u) {
        ++s_heavy_logs;
        for (uint32_t base = 0; base < ntop; base += 8u) {
            char tbuf[768];
            int tp = std::snprintf(tbuf, sizeof(tbuf), "PROF_THREADS[%u]:", base / 8u);
            for (uint32_t k = base; k < ntop && k < base + 8u && tp < static_cast<int>(sizeof(tbuf)) - 96; ++k) {
                tp += std::snprintf(tbuf + tp, sizeof(tbuf) - static_cast<size_t>(tp),
                                    " t%d(c%u/p%d j=%.1f l=%.1f w=%.1f m=%.1f i=%.1f x=%.0f)",
                                    top[k].slot, top[k].core, top[k].prio, top[k].j, top[k].l,
                                    top[k].sw, top[k].sm, top[k].si, top[k].x);
            }
            platform::Log("%s", tbuf);
        }
        char sbuf[512];
        int sp = std::snprintf(sbuf, sizeof(sbuf), "PROF_SVCS:");
        for (uint32_t k = 0; k < nstop && sp < static_cast<int>(sizeof(sbuf)) - 48; ++k) {
            sp += std::snprintf(sbuf + sp, sizeof(sbuf) - static_cast<size_t>(sp),
                                " 0x%02x(n=%.0f/%.1fms)", stop[k].id, stop[k].cnt, stop[k].ms);
        }
        platform::Log("%s", sbuf);
    }
}

void Microkernel::RecordExitedThread(uint32_t slot, uint32_t handle_tag,
                                     const GuestThreadHandle& h,
                                     uint32_t break_reason, uint32_t break_res,
                                     bool hit_break, bool hit_exit_svc) {
    ExitedThreadRecord rec{};
    rec.slot = slot;
    rec.handle_tag = handle_tag;
    rec.exit_reason = static_cast<uint32_t>(h.exit_reason);
    rec.svc_num = h.state.svc_num;
    rec.pc = h.state.pc;
    rec.lr = h.state.x[30];
    rec.sp = h.state.sp;
    rec.break_reason = break_reason;
    rec.break_res = break_res;
    rec.hit_break = hit_break ? 1u : 0u;
    rec.hit_exit_svc = hit_exit_svc ? 1u : 0u;
    rec.ts_ms = platform::NowNs() / 1'000'000ull;
#ifndef MARIACHII_PUBLIC_BUILD
    auto can_read_guest = [&](uint64_t gva, size_t len) -> bool {
        if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize || len > memory::kFastmemSize - gva) {
            return false;
        }
#ifndef MARIACHII_HOST_BUILD
        uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
        const uintptr_t end_req = cur + len;
        while (cur < end_req) {
            void* seg_start = nullptr;
            void* seg_end = nullptr;
            uint32_t prot = 0;
            if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                return false;
            }
            if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
            const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
            if (se <= cur) return false;
            cur = se;
        }
        return true;
#else
        return false;
#endif
    };
    if (h.exit_reason == cpu::HaltReason::InvalidInsn) {
        if (can_read_guest(h.state.pc, 4u)) {
            std::memcpy(&rec.bad_insn, fastmem_base_ + h.state.pc, 4u);
        }
        const uint64_t x0 = h.state.x[0];
        if (x0 >= 0x100000ull && can_read_guest(x0, sizeof(rec.x0_ascii))) {
            size_t len = 0u;
            for (; len + 1u < sizeof(rec.x0_ascii); ++len) {
                const uint8_t ch = fastmem_base_[x0 + len];
                if (ch == 0u) break;
                if (ch < 0x20u || ch > 0x7Eu) {
                    len = 0u;
                    break;
                }
                rec.x0_ascii[len] = static_cast<char>(ch);
            }
            rec.x0_ascii[len] = '\0';
        }
    }
#endif

    pthread_mutex_lock(&exited_log_mtx_);
    exited_threads_[exited_thread_write_idx_ % kMaxExitedThreadLogs] = rec;
    exited_thread_write_idx_ = (exited_thread_write_idx_ + 1u) % kMaxExitedThreadLogs;
    if (exited_thread_count_ < kMaxExitedThreadLogs) ++exited_thread_count_;
    pthread_mutex_unlock(&exited_log_mtx_);
}

void Microkernel::DumpStallState(const cpu::CpuState* main_st, bool force) {
    uint64_t state_sig = 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t v) {
        state_sig ^= v + 0x9e3779b97f4a7c15ull + (state_sig << 6) + (state_sig >> 2);
    };
    if (main_st != nullptr) {
        mix(main_st->pc);
        mix(main_st->x[30]);
        mix(main_st->svc_num);
    }
    for (size_t i = 0; i < kMaxGuestThreads; ++i) {
        if (!guest_threads_[i].used || !guest_threads_[i].started) continue;
        const auto& s = guest_threads_[i].handle.state;
        mix((static_cast<uint64_t>(i) << 32) | (guest_threads_[i].handle.finished ? 1u : 0u));
        mix(s.pc);
        mix(s.svc_num);
    }
    ExitedThreadRecord exited_snap[kMaxExitedThreadLogs]{};
    uint32_t exited_cnt = 0;
    pthread_mutex_lock(&exited_log_mtx_);
    exited_cnt = exited_thread_count_;
    const uint32_t start_idx =
        (exited_cnt < kMaxExitedThreadLogs) ? 0u : exited_thread_write_idx_;
    for (uint32_t k = 0; k < exited_cnt; ++k) {
        exited_snap[k] = exited_threads_[(start_idx + k) % kMaxExitedThreadLogs];
    }
    mix(exited_cnt);
    const uint64_t now_ns = platform::NowNs();
    const uint32_t suppressed = last_stall_dump_suppressed_;
    if (!force && last_stall_dump_ns_ != 0u && state_sig == last_stall_dump_sig_ &&
        (now_ns - last_stall_dump_ns_) < 5'000'000'000ull) {
        ++last_stall_dump_suppressed_;
        pthread_mutex_unlock(&exited_log_mtx_);
        return;
    }
    last_stall_dump_sig_ = state_sig;
    last_stall_dump_ns_ = now_ns;
    last_stall_dump_suppressed_ = 0u;
    pthread_mutex_unlock(&exited_log_mtx_);
    if (suppressed > 0u) {
        platform::Log("stall: (suppressed %u identical stall dumps)", suppressed);
    }
    auto read_guest = [&](uint64_t gva, void* out_buf, size_t len) -> bool {
        if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize || len > memory::kFastmemSize - gva) {
            return false;
        }
        if (guest_mem_ != nullptr) {
            return guest_mem_->ReadFastmemSnapshotNoUnpack(
                fastmem_base_ + gva, len, static_cast<uint8_t*>(out_buf), len);
        }
#ifndef MARIACHII_HOST_BUILD
        uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
        const uintptr_t end_req = cur + len;
        while (cur < end_req) {
            void* seg_start = nullptr;
            void* seg_end = nullptr;
            uint32_t prot = 0;
            if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                return false;
            }
            if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
            const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
            if (se <= cur) return false;
            cur = se;
        }
        std::memcpy(out_buf, fastmem_base_ + gva, len);
        return true;
#else
        return false;
#endif
    };
    if (main_st != nullptr) {
        platform::Log("stall: cores c0=%u/%u/%u/%d c1=%u/%u/%u/%d c2=%u/%u/%u/%d c3=%u/%u/%u/%d c4=%u/%u/%u/%d c5=%u/%u/%u/%d",
                      core_sched_[0].active_cnt, core_sched_[0].waiter_count, core_sched_[0].stack_depth, core_sched_[0].best_waiter_prio,
                      core_sched_[1].active_cnt, core_sched_[1].waiter_count, core_sched_[1].stack_depth, core_sched_[1].best_waiter_prio,
                      core_sched_[2].active_cnt, core_sched_[2].waiter_count, core_sched_[2].stack_depth, core_sched_[2].best_waiter_prio,
                      core_sched_[3].active_cnt, core_sched_[3].waiter_count, core_sched_[3].stack_depth, core_sched_[3].best_waiter_prio,
                      core_sched_[4].active_cnt, core_sched_[4].waiter_count, core_sched_[4].stack_depth, core_sched_[4].best_waiter_prio,
                      core_sched_[5].active_cnt, core_sched_[5].waiter_count, core_sched_[5].stack_depth, core_sched_[5].best_waiter_prio);
        for (uint32_t ci = 0u; ci < 6u; ++ci) {
            if (core_sched_[ci].waiter_count > 0u || core_sched_[ci].stack_depth > 0u) {
                platform::Log("stall:   c%u max_act=%d rescue=%u/%d rr=0x%llx claim=%llu",
                              ci, core_sched_[ci].max_active_prio,
                              core_sched_[ci].starve_rescue_budget, core_sched_[ci].starve_rescue_min_prio,
                              static_cast<unsigned long long>(core_sched_[ci].rr_expired_mask),
                              static_cast<unsigned long long>(core_sched_[ci].claim_gen));
            }
        }
        const uint64_t m_pc = __atomic_load_n(&main_st->pc, __ATOMIC_RELAXED);
        const uint64_t m_lr = __atomic_load_n(&main_st->x[30], __ATOMIC_RELAXED);
        const uint64_t m_sp = __atomic_load_n(&main_st->sp, __ATOMIC_RELAXED);
        const uint32_t m_svc = __atomic_load_n(&main_st->svc_num, __ATOMIC_RELAXED);
        const uint64_t m_x0 = __atomic_load_n(&main_st->x[0], __ATOMIC_RELAXED);
        const uint64_t m_x1 = __atomic_load_n(&main_st->x[1], __ATOMIC_RELAXED);
        const uint64_t m_x2 = __atomic_load_n(&main_st->x[2], __ATOMIC_RELAXED);
        const uint64_t m_x19 = __atomic_load_n(&main_st->x[19], __ATOMIC_RELAXED);
        const uint64_t m_x20 = __atomic_load_n(&main_st->x[20], __ATOMIC_RELAXED);
        const uint64_t m_x21 = __atomic_load_n(&main_st->x[21], __ATOMIC_RELAXED);
        const uint64_t m_x22 = __atomic_load_n(&main_st->x[22], __ATOMIC_RELAXED);
        const uint64_t m_fp = __atomic_load_n(&main_st->x[29], __ATOMIC_RELAXED);
        platform::Log("stall: main pc=0x%llx lr=0x%llx sp=0x%llx svc=0x%x x0=0x%llx x1=0x%llx x2=0x%llx",
                      static_cast<unsigned long long>(m_pc),
                      static_cast<unsigned long long>(m_lr),
                      static_cast<unsigned long long>(m_sp),
                      m_svc,
                      static_cast<unsigned long long>(m_x0),
                      static_cast<unsigned long long>(m_x1),
                      static_cast<unsigned long long>(m_x2));
        if (m_pc >= 0x08020000ull && m_pc < 0x10000000ull && (m_pc & 3ull) == 0) {
            uint32_t w[8]{};
            if (read_guest(m_pc - 16ull, w, sizeof(w))) {
                platform::Log("stall:   main insns-16: %08x %08x %08x %08x | %08x %08x %08x %08x",
                              w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            }
        }
        if (m_lr >= 0x08020000ull && m_lr < 0x10000000ull && (m_lr & 3ull) == 0) {
            uint32_t w[16]{};
            if (read_guest(m_lr - 32ull, w, sizeof(w))) {
                platform::Log("stall:   main lr-32:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                              w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                platform::Log("stall:   main lr+0:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                              w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
                platform::Log("stall:   main x19=0x%llx x20=0x%llx x21=0x%llx x22=0x%llx",
                              static_cast<unsigned long long>(m_x19), static_cast<unsigned long long>(m_x20),
                              static_cast<unsigned long long>(m_x21), static_cast<unsigned long long>(m_x22));
                for (int k = 0; k < 4; ++k) {
                    const uint32_t insn = w[8 + k];
                    if ((insn & 0xFC000000u) == 0x94000000u) {
                        const int64_t imm26 = static_cast<int64_t>(static_cast<int32_t>(insn << 6) >> 6) * 4;
                        const uint64_t tgt = static_cast<uint64_t>(static_cast<int64_t>(m_lr + static_cast<uint64_t>(k) * 4ull) + imm26);
                        uint32_t tw[16]{};
                        if (tgt >= 0x08020000ull && tgt < 0x10000000ull && read_guest(tgt, tw, sizeof(tw))) {
                            platform::Log("stall:   main bl_tgt=0x%llx: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                          static_cast<unsigned long long>(tgt),
                                          tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6], tw[7]);
                            platform::Log("stall:   main bl_tgt+32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                                          tw[8], tw[9], tw[10], tw[11], tw[12], tw[13], tw[14], tw[15]);
                        }
                        break;
                    }
                }
            }
        }
        if (m_svc == 0x18 && m_x1 >= 0x100000ull &&
            m_x1 < 0x4000000000ull && (m_x1 & 3ull) == 0) {
            uint32_t h0 = 0;
            if (read_guest(m_x1, &h0, sizeof(h0))) {
                platform::Log("stall:   main WaitSync h0=0x%x", h0);
            }
        }
        if (m_svc == 0x34 && m_x0 >= 0x10000000ull &&
            m_x0 < 0x4000000000ull && (m_x0 & 3ull) == 0) {
            uint32_t cur_val = 0;
            if (read_guest(m_x0, &cur_val, sizeof(cur_val))) {
                platform::Log("stall:   main *x0=0x%x (want!=0x%llx)", cur_val,
                              static_cast<unsigned long long>(m_x2));
            }
        }
        uint64_t fp = m_fp;
        for (int f = 0; f < 8 && fp >= 0x10000000ull && fp < memory::kFastmemSize - 16ull && (fp & 7ull) == 0; ++f) {
            uint64_t frame[2]{};
            if (!read_guest(fp, frame, sizeof(frame))) break;
            const uint64_t nfp = frame[0];
            const uint64_t nlr = frame[1];
            platform::Log("stall:   main bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp), static_cast<unsigned long long>(nlr));
            if (nfp <= fp) break;
            fp = nfp;
        }
    }
    uint64_t seen_bt_sig[16]{};
    size_t seen_bt_cnt = 0;
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t seen_pc[8]{};
    size_t seen_pc_cnt = 0;
#endif
    for (size_t i = 0; i < kMaxGuestThreads; ++i) {
        if (!guest_threads_[i].used || !guest_threads_[i].started) continue;
        const auto& s = guest_threads_[i].handle.state;
        const bool is_fin = __atomic_load_n(&guest_threads_[i].handle.finished, __ATOMIC_ACQUIRE);
        if (is_fin) continue;
        const uint32_t s_svc = __atomic_load_n(&s.svc_num, __ATOMIC_RELAXED);
        const bool is_cv = (s_svc == 0x1c);
        const bool is_ws = (s_svc == 0x18);
        const bool is_mtx = (s_svc == 0x1a || s_svc == 0x1b);
        const bool is_wa = (s_svc == 0x34);
        const bool is_slp = (s_svc == 0x0b);
        const bool is_spin = (!is_cv && !is_ws && !is_mtx && !is_wa && !is_slp);
        if (is_cv || is_spin || is_ws || is_mtx || is_wa || is_slp) {
            const uint64_t s_pc = __atomic_load_n(&s.pc, __ATOMIC_RELAXED);
            const uint64_t s_lr = __atomic_load_n(&s.x[30], __ATOMIC_RELAXED);
            const uint64_t s_x0 = __atomic_load_n(&s.x[0], __ATOMIC_RELAXED);
            const uint64_t s_x1 = __atomic_load_n(&s.x[1], __ATOMIC_RELAXED);
            const uint64_t s_x2 = __atomic_load_n(&s.x[2], __ATOMIC_RELAXED);
            const uint64_t s_x3 = __atomic_load_n(&s.x[3], __ATOMIC_RELAXED);
            const uint64_t s_fp = __atomic_load_n(&s.x[29], __ATOMIC_RELAXED);
            uint32_t extra = 0;
            bool extra_readable = false;
            if (s_svc == 0x18 && s_x1 >= 0x100000ull && s_x1 < 0x4000000000ull) {
                extra_readable = read_guest(s_x1, &extra, sizeof(extra));
            } else if (s_svc == 0x34 && s_x0 >= 0x100000ull && s_x0 < 0x4000000000ull) {
                extra_readable = read_guest(s_x0, &extra, sizeof(extra));
            } else if (s_svc == 0x1a && s_x1 >= 0x100000ull && s_x1 < 0x4000000000ull) {
                extra_readable = read_guest(s_x1, &extra, sizeof(extra));
            }
            const char* kind = is_spin ? "SPIN"
                                       : (is_cv ? "CV"
                                                : (is_ws ? "WS" : (is_mtx ? "MTX" : (is_wa ? "WA" : "SLP"))));
#ifndef MARIACHII_PUBLIC_BUILD
            if (is_ws) {
                platform::Log("stall: thr 0x%zx %s c=%u p=%d svc=0x%x pc=0x%llx lr=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx val=0x%x(%s)",
                              0x30000u + i, kind,
                              s.core_id, guest_threads_[i].priority,
                              s_svc,
                              static_cast<unsigned long long>(s_pc),
                              static_cast<unsigned long long>(s_lr),
                              static_cast<unsigned long long>(s_x0),
                              static_cast<unsigned long long>(s_x1),
                              static_cast<unsigned long long>(s_x2),
                              static_cast<unsigned long long>(s_x3), extra, ipc_.DebugEventName(extra));
            } else
#endif
            platform::Log("stall: thr 0x%zx %s c=%u p=%d svc=0x%x pc=0x%llx lr=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx val=0x%x",
                          0x30000u + i, kind,
                          s.core_id, guest_threads_[i].priority,
                          s_svc,
                          static_cast<unsigned long long>(s_pc),
                          static_cast<unsigned long long>(s_lr),
                          static_cast<unsigned long long>(s_x0),
                          static_cast<unsigned long long>(s_x1),
                          static_cast<unsigned long long>(s_x2),
                          static_cast<unsigned long long>(s_x3), extra);
            if (s_svc == 0x34 && s_x0 >= 0x100000ull && s_x0 < 0x4000000000ull &&
                extra_readable &&
                ((s_x1 == kArbWaitIfEqual && extra != static_cast<uint32_t>(s_x2)) ||
                 s_lr == 0xd10181cull)) {
                ArbBucket& ab = BucketFor(s_x0);
                const uint32_t wcnt = ab.waiter_count.load(std::memory_order_acquire);
                const int tr = pthread_mutex_trylock(&ab.mtx);
                int in_b = -1, match = -1, woken = -1;
                if (tr == 0) {
                    in_b = 0; match = 0; woken = 0;
                    for (ArbBucket::Waiter* w = ab.head; w != nullptr; w = w->next) {
                        ++in_b;
                        if (w->addr == s_x0) {
                            ++match;
                            if (w->woken) ++woken;
                        }
                    }
                    pthread_mutex_unlock(&ab.mtx);
                }
                platform::Log("stall:   ARB_DIAG thr=0x%zx addr=0x%llx mem=0x%x exp=0x%llx wcnt=%u tr=%d in_b=%d match=%d woken=%d",
                              0x30000u + i, static_cast<unsigned long long>(s_x0), extra,
                              static_cast<unsigned long long>(s_x2), wcnt, tr, in_b, match, woken);
                if (s_lr >= 0x08020040ull && s_lr < 0x10000000ull && (s_lr & 3ull) == 0) {
                    uint32_t lw[16]{};
                    if (read_guest(s_lr - 32ull, lw, sizeof(lw))) {
                        platform::Log("stall:   lr-32: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                      lw[0], lw[1], lw[2], lw[3], lw[4], lw[5], lw[6], lw[7]);
                        platform::Log("stall:   lr+0:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                                      lw[8], lw[9], lw[10], lw[11], lw[12], lw[13], lw[14], lw[15]);
                    }
                }
            } else if ((s_svc == 0x1b || s_svc == 0x1a) &&
                       ((s_svc == 0x1b ? s_x0 : s_x1) >= 0x100000ull &&
                        (s_svc == 0x1b ? s_x0 : s_x1) < 0x4000000000ull)) {
                const uint64_t maddr = (s_svc == 0x1b) ? s_x0 : s_x1;
                uint32_t mtx_probe = extra;
                const bool readable = (s_svc == 0x1a) ? extra_readable : read_guest(maddr, &mtx_probe, sizeof(mtx_probe));
                MtxBucket& mb = MtxBucketFor(maddr);
                const uint32_t wcnt = mb.waiter_count.load(std::memory_order_acquire);
                const int tr = pthread_mutex_trylock(&mb.mtx);
                int in_b = -1, match = -1;
                if (tr == 0) {
                    in_b = 0; match = 0;
                    for (MtxWaiter* w = mb.head; w != nullptr; w = w->next) {
                        ++in_b;
                        if (w->addr == maddr) ++match;
                    }
                    pthread_mutex_unlock(&mb.mtx);
                }
                if (s_svc == 0x1b || !readable || tr != 0 || extra == 0u) {
                    platform::Log("stall:   MTX_DIAG thr=0x%zx svc=0x%x addr=0x%llx read=%d mem=0x%x wcnt=%u tr=%d in_b=%d match=%d",
                                  0x30000u + i, s_svc, static_cast<unsigned long long>(maddr),
                                  readable ? 1 : 0, extra, wcnt, tr, in_b, match);
                }
                if (s_svc == 0x1a && readable) {
                    const uint32_t owner = extra & 0x3fffffffu;
                    if (owner != 0u && owner != 0x28001u && owner != 1u) {
                        const bool locked_tm = (pthread_mutex_trylock(&thread_mtx_) == 0);
                        const int oslot = DecodeThreadHandle(owner);
                        const bool ofin = (oslot >= 0) &&
                                          __atomic_load_n(&guest_threads_[oslot].handle.finished, __ATOMIC_ACQUIRE);
                        const bool oclosed = (oslot >= 0) && guest_threads_[oslot].closed;
                        if (locked_tm) pthread_mutex_unlock(&thread_mtx_);
                        if (oslot < 0 || ofin || oclosed) {
                            platform::Log("stall:   MTX_DEAD_OWNER thr=0x%zx addr=0x%llx owner=0x%x slot=%d fin=%d closed=%d mem=0x%x",
                                          0x30000u + i, static_cast<unsigned long long>(maddr),
                                          owner, oslot, ofin ? 1 : 0, oclosed ? 1 : 0, extra);
                        }
                    }
                }
            }
            {
                uint64_t bt0_lr = 0;
                if (s_fp >= 0x10000000ull && s_fp < memory::kFastmemSize - 16ull && (s_fp & 7ull) == 0) {
                    uint64_t frame0[2]{};
                    if (read_guest(s_fp, frame0, sizeof(frame0))) {
                        bt0_lr = frame0[1];
                    }
                }
                const uint64_t sig = (static_cast<uint64_t>(s_svc) << 48) ^ s_lr ^
                                     (bt0_lr * 0x9e3779b97f4a7c15ull);
                bool already = false;
                for (size_t k = 0; k < seen_bt_cnt; ++k) {
                    if (seen_bt_sig[k] == sig) { already = true; break; }
                }
                if (!already && seen_bt_cnt < 16u && s_fp >= 0x10000000ull &&
                    s_fp < memory::kFastmemSize - 16ull && (s_fp & 7ull) == 0) {
                    seen_bt_sig[seen_bt_cnt++] = sig;
                    uint64_t fp = s_fp;
                    for (int f = 0; f < 6 && fp >= 0x10000000ull && fp < memory::kFastmemSize - 16ull &&
                                    (fp & 7ull) == 0; ++f) {
                        uint64_t frame[2]{};
                        if (!read_guest(fp, frame, sizeof(frame))) break;
                        const uint64_t nfp = frame[0];
                        const uint64_t nlr = frame[1];
                        platform::Log("stall:   thr 0x%zx bt[%d] fp=0x%llx lr=0x%llx",
                                      0x30000u + i, f, static_cast<unsigned long long>(fp),
                                      static_cast<unsigned long long>(nlr));
                        if (nfp <= fp) break;
                        fp = nfp;
                    }
                }
            }
#ifndef MARIACHII_PUBLIC_BUILD
            if (is_spin && s_pc >= 0x08020000ull && s_pc < memory::kFastmemSize - 192ull && (s_pc & 3ull) == 0) {
                uint32_t w_head[16]{};
                if (read_guest(s_pc, w_head, sizeof(w_head))) {
                    const uint64_t s_x8 = __atomic_load_n(&s.x[8], __ATOMIC_RELAXED);
                    const uint64_t s_x9 = __atomic_load_n(&s.x[9], __ATOMIC_RELAXED);
                    const uint64_t s_x11 = __atomic_load_n(&s.x[11], __ATOMIC_RELAXED);
                    const uint64_t s_x20 = __atomic_load_n(&s.x[20], __ATOMIC_RELAXED);
                    const uint64_t s_x21 = __atomic_load_n(&s.x[21], __ATOMIC_RELAXED);
                    platform::Log("stall:   spin_regs thr=0x%zx x8=0x%llx x9=0x%llx x11=0x%llx x20=0x%llx x21=0x%llx",
                                  0x30000u + i,
                                  static_cast<unsigned long long>(s_x8),
                                  static_cast<unsigned long long>(s_x9),
                                  static_cast<unsigned long long>(s_x11),
                                  static_cast<unsigned long long>(s_x20),
                                  static_cast<unsigned long long>(s_x21));
                    if (s_x8 >= 0x100000ull && s_x8 < memory::kFastmemSize - 32ull && (s_x8 & 7ull) == 0) {
                        uint64_t q[4]{};
                        if (read_guest(s_x8, q, sizeof(q))) {
                            platform::Log("stall:   [x8+0..24]: %016llx %016llx %016llx %016llx",
                                          static_cast<unsigned long long>(q[0]),
                                          static_cast<unsigned long long>(q[1]),
                                          static_cast<unsigned long long>(q[2]),
                                          static_cast<unsigned long long>(q[3]));
                        }
                    }
                    bool pc_seen = false;
                    for (size_t k = 0; k < seen_pc_cnt; ++k) {
                        if (seen_pc[k] == s_pc) { pc_seen = true; break; }
                    }
                    if (!pc_seen && seen_pc_cnt < 8u) {
                        seen_pc[seen_pc_cnt++] = s_pc;
                        uint32_t w_prev[8]{};
                        if (s_pc >= 0x08020020ull && read_guest(s_pc - 32ull, w_prev, sizeof(w_prev))) {
                            platform::Log("stall:   insns@pc-32: %08x %08x %08x %08x %08x %08x %08x %08x",
                                          w_prev[0], w_prev[1], w_prev[2], w_prev[3],
                                          w_prev[4], w_prev[5], w_prev[6], w_prev[7]);
                        }
                        platform::Log("stall:   insns@pc+0:  %08x %08x %08x %08x %08x %08x %08x %08x",
                                      w_head[0], w_head[1], w_head[2], w_head[3],
                                      w_head[4], w_head[5], w_head[6], w_head[7]);
                        platform::Log("stall:   insns@pc+32: %08x %08x %08x %08x %08x %08x %08x %08x",
                                      w_head[8], w_head[9], w_head[10], w_head[11],
                                      w_head[12], w_head[13], w_head[14], w_head[15]);
                        uint32_t w_tail[16]{};
                        if (read_guest(s_pc + 64ull, w_tail, sizeof(w_tail))) {
                            platform::Log("stall:   insns@pc+64: %08x %08x %08x %08x %08x %08x %08x %08x",
                                          w_tail[0], w_tail[1], w_tail[2], w_tail[3],
                                          w_tail[4], w_tail[5], w_tail[6], w_tail[7]);
                            platform::Log("stall:   insns@pc+96: %08x %08x %08x %08x %08x %08x %08x %08x",
                                          w_tail[8], w_tail[9], w_tail[10], w_tail[11],
                                          w_tail[12], w_tail[13], w_tail[14], w_tail[15]);
                        }
                    }
                }
            }
#endif
        }
    }
    int cv_cnt = 0;
    for (size_t bi = 0; bi < kSyncBuckets; ++bi) {
        pthread_mutex_lock(&cv_buckets_[bi].mtx);
        for (CvWaiter* w = cv_buckets_[bi].head; w != nullptr; w = w->next) {
            ++cv_cnt;
        }
        pthread_mutex_unlock(&cv_buckets_[bi].mtx);
    }
    const auto ks = GetStats();
    platform::Log("stall: active_cv_waiters=%d svc_total=%llu wait_addr=%llu exited_log=%u",
                  cv_cnt, static_cast<unsigned long long>(ks.svc_total),
                  static_cast<unsigned long long>(ks.svc_wait_addr), exited_cnt);
    for (uint32_t k = 0; k < exited_cnt; ++k) {
        const auto& r = exited_snap[k];
#ifndef MARIACHII_PUBLIC_BUILD
        platform::Log("stall: exited[%u] slot=0x%x tag=0x%x reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u insn=0x%08x x0=\"%s\" ts_ms=%llu",
                      k, r.slot, r.handle_tag, r.exit_reason, r.svc_num,
                      static_cast<unsigned long long>(r.pc),
                      static_cast<unsigned long long>(r.lr),
                      static_cast<unsigned long long>(r.sp),
                      static_cast<unsigned>(r.hit_break), r.break_reason, r.break_res,
                      static_cast<unsigned>(r.hit_exit_svc),
                      r.bad_insn, r.x0_ascii,
                      static_cast<unsigned long long>(r.ts_ms));
#else
        platform::Log("stall: exited[%u] slot=0x%x tag=0x%x reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u ts_ms=%llu",
                      k, r.slot, r.handle_tag, r.exit_reason, r.svc_num,
                      static_cast<unsigned long long>(r.pc),
                      static_cast<unsigned long long>(r.lr),
                      static_cast<unsigned long long>(r.sp),
                      static_cast<unsigned>(r.hit_break), r.break_reason, r.break_res,
                      static_cast<unsigned>(r.hit_exit_svc),
                      static_cast<unsigned long long>(r.ts_ms));
#endif
    }
}


} // namespace mariachii::kernel
