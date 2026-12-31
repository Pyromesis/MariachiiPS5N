// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "guest_memory_internal.h"
#include "cpu/cpu_state.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/mcrash.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int sceKernelDebugOutText(int channel, const char* text);
#endif

namespace mariachii::cpu {
struct PcTraceEntry {
    uint64_t ns;
    uint64_t pc;
    uint64_t tls;
    uint64_t x8;
    uint64_t val;
};
extern PcTraceEntry g_pc_trace[64];
extern std::atomic<uint64_t> g_pc_trace_idx;
} // namespace mariachii::cpu

namespace mariachii::memory {

namespace {

std::atomic<GuestMemory*> g_active_memory{nullptr};
struct sigaction g_prev_sigsegv {};
struct sigaction g_prev_sigbus {};
#ifndef MARIACHII_PUBLIC_BUILD
struct sigaction g_prev_sigill {};
struct sigaction g_prev_sigfpe {};
struct sigaction g_prev_sigabrt {};
struct sigaction g_prev_sigtrap {};
struct sigaction g_prev_sigsys {};
#endif
bool g_sig_installed = false;

bool CanReadHostRange(const void* ptr, size_t len) {
    if (ptr == nullptr || len == 0u) return false;
    uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end_req = cur + len;
    if (end_req < cur) return false;
    while (cur < end_req) {
        void* seg_start = nullptr;
        void* seg_end = nullptr;
        uint32_t prot = 0;
        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
            return false;
        }
        if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
            return false;
        }
        const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
        if (se <= cur) {
            return false;
        }
        cur = se;
    }
    return true;
}

void CrashKlog(const char* fmt, ...) {
    char buf[512];
    int n = std::snprintf(buf, sizeof(buf), "[Mariachii] ");
    if (n < 0) n = 0;
    va_list ap;
    va_start(ap, fmt);
    const int m = std::vsnprintf(buf + n, sizeof(buf) - static_cast<size_t>(n) - 2u, fmt, ap);
    va_end(ap);
    size_t len = static_cast<size_t>(n) + (m > 0 ? static_cast<size_t>(m) : 0u);
    if (len > sizeof(buf) - 2u) len = sizeof(buf) - 2u;
    buf[len++] = '\n';
    buf[len] = '\0';
#ifndef MARIACHII_HOST_BUILD
    (void)sceKernelDebugOutText(0, buf);
#else
    std::fputs(buf, stderr);
    std::fflush(stderr);
#endif
}

void SigsegvHandler(int sig, siginfo_t* info, void* uctx) {
    GuestMemory* mem = g_active_memory.load(std::memory_order_acquire);
    if ((sig == SIGSEGV || sig == SIGBUS) && mem != nullptr && info != nullptr &&
        mem->HandleFault(info->si_addr)) {
        return;
    }
    if (info != nullptr && uctx != nullptr) {
        const auto* uc = static_cast<const ucontext_t*>(uctx);
#ifdef __linux__
        struct HostMcRegs {
            uint64_t mc_rip, mc_rdi, mc_rsi, mc_rbx, mc_rbp, mc_r9, mc_r11, mc_r12, mc_r13, mc_r14, mc_r15;
        } const mc{
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RDI]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RSI]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RBX]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RBP]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R9]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R11]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R12]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R13]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R14]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R15]),
        };
#else
        const auto& mc = uc->uc_mcontext;
#endif
        const uintptr_t faddr = reinterpret_cast<uintptr_t>(info->si_addr);
#ifndef MARIACHII_PUBLIC_BUILD
        // Attempt genuine async-signal-safe fault recovery if inside an armed HotFaultFrame.
        // Never returns if recovered (unblocks signal + siglongjmps to InvokeGuardedRaw).
        (void)mariachii::hot::GlobalHotLoader().TryRecoverFault(
            static_cast<uintptr_t>(mc.mc_rip), faddr, sig);
#endif
        const uintptr_t fbase = mem ? reinterpret_cast<uintptr_t>(mem->FastmemBase()) : 0;
        const uint64_t gva = (fbase && faddr >= fbase && faddr < fbase + kFastmemSize) ? (faddr - fbase) : faddr;
        uint64_t gpc = 0, glr = 0, gtls = 0, gx19 = 0, gx20 = 0, gx21 = 0, gx22 = 0, gx23 = 0;
        uint64_t gx8 = 0, gx9 = 0, gx10 = 0, gx11 = 0, gx12 = 0, gx13 = 0;
        uint32_t gcore = 0;
        const uintptr_t state_ptr = static_cast<uintptr_t>(mc.mc_r14) - cpu::kJitStateBias;
        const bool is_jit = (static_cast<uint64_t>(mc.mc_r14) > 0x100000ull + cpu::kJitStateBias &&
                             fbase != 0 &&
                             static_cast<uint64_t>(mc.mc_r15) == static_cast<uint64_t>(fbase));
        if (is_jit) {
            const auto* cs = reinterpret_cast<const uint8_t*>(state_ptr);
            gx8 = static_cast<uint64_t>(mc.mc_r11);  // X8 is pinned in R11
            std::memcpy(&gx9, cs + 9 * 8, 8);
            std::memcpy(&gx10, cs + 10 * 8, 8);
            std::memcpy(&gx11, cs + 11 * 8, 8);
            std::memcpy(&gx12, cs + 12 * 8, 8);
            std::memcpy(&gx13, cs + 13 * 8, 8);
            gx19 = static_cast<uint64_t>(mc.mc_r9);  // X19 is pinned in R9
            std::memcpy(&gx20, cs + 20 * 8, 8);
            std::memcpy(&gx21, cs + 21 * 8, 8);
            std::memcpy(&gx22, cs + 22 * 8, 8);
            std::memcpy(&gx23, cs + 23 * 8, 8);
            std::memcpy(&glr, cs + 0x0F0, 8);
            std::memcpy(&gpc, cs + 0x100, 8);
            std::memcpy(&gcore, cs + 0x114, 4);
            std::memcpy(&gtls, cs + 0x120, 8);
        }
        CrashKlog(
            "memory: CRASH sig=%d jit=%d gva=0x%llx rip=0x%llx core=%u blk_pc=0x%llx lr=0x%llx",
            sig, is_jit ? 1 : 0, static_cast<unsigned long long>(gva), static_cast<unsigned long long>(mc.mc_rip),
            gcore, static_cast<unsigned long long>(gpc), static_cast<unsigned long long>(glr));
#ifndef MARIACHII_PUBLIC_BUILD
        {
            mariachii::platform::mcrash::SignalFaultContext mctx{};
            if (sig == SIGBUS) {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::SigBus;
            } else if (sig == SIGILL) {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::SigIll;
            } else if (sig == SIGFPE) {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::SigFpe;
            } else if (sig == SIGABRT) {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::FatalAbort;
            } else if (is_jit && fbase != 0 && faddr >= fbase && faddr < fbase + kFastmemSize) {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::UnmappedGva;
            } else {
                mctx.fault_kind = mariachii::platform::mcrash::FaultKind::SigSegv;
            }
            mctx.signal_num = sig;
            mctx.is_jit = is_jit;
            mctx.fault_gva = gva;
            mctx.host_rip = static_cast<uint64_t>(mc.mc_rip);
            mctx.esr_or_reason = static_cast<uint64_t>(info->si_code);
            mctx.fastmem_base = mem ? mem->FastmemBase() : nullptr;
            mctx.fastmem_size = kFastmemSize;
            mctx.jit_cpu_state = is_jit ? reinterpret_cast<const void*>(state_ptr) : nullptr;
            mctx.host_rbx = static_cast<uint64_t>(mc.mc_rbx);
            mctx.host_rbp = static_cast<uint64_t>(mc.mc_rbp);
            mctx.host_r12 = static_cast<uint64_t>(mc.mc_r12);
            mctx.host_r13 = static_cast<uint64_t>(mc.mc_r13);
            mctx.host_r11 = static_cast<uint64_t>(mc.mc_r11);
            mctx.host_r9 = static_cast<uint64_t>(mc.mc_r9);
            mctx.host_rdi = static_cast<uint64_t>(mc.mc_rdi);
            mctx.host_rsi = static_cast<uint64_t>(mc.mc_rsi);
            const size_t written = mariachii::platform::mcrash::CaptureSignalFault(mctx);
            if (written > 0u) {
                CrashKlog("mcrash: wrote %s (%zu bytes) fault=%u jit=%d gva=0x%llx",
                          mariachii::platform::mcrash::OutputPath(), written,
                          static_cast<unsigned>(mctx.fault_kind), is_jit ? 1 : 0,
                          static_cast<unsigned long long>(gva));
            }
        }
#endif
#ifndef MARIACHII_PUBLIC_BUILD
        {
            mariachii::hot::HotFaultInfo hinfo{};
            if (mariachii::hot::GlobalHotLoader().ContainsCodeAddress(static_cast<uintptr_t>(mc.mc_rip), &hinfo)) {
                mariachii::hot::GlobalHotLoader().MarkSlotFaulted(hinfo.slot);
                CrashKlog("hot_loader: FAULT inside hot module slot=%s gen=%u rx_base=0x%llx offset=0x%llx",
                          mariachii::hot::HotSlotName(hinfo.slot), hinfo.gen,
                          static_cast<unsigned long long>(hinfo.rx_base),
                          static_cast<unsigned long long>(hinfo.offset));
            }
        }
#endif
        CrashKlog(
            "memory: sp=0x%llx tls=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx",
            static_cast<unsigned long long>(mc.mc_rsi), static_cast<unsigned long long>(gtls),
            static_cast<unsigned long long>(mc.mc_rbx), static_cast<unsigned long long>(mc.mc_rbp),
            static_cast<unsigned long long>(mc.mc_r12), static_cast<unsigned long long>(mc.mc_r13));
        if (is_jit) {
            CrashKlog("memory: x8=0x%llx x9=0x%llx x10=0x%llx x11=0x%llx x12=0x%llx x13=0x%llx x19=0x%llx x20=0x%llx",
                      static_cast<unsigned long long>(gx8), static_cast<unsigned long long>(gx9),
                      static_cast<unsigned long long>(gx10), static_cast<unsigned long long>(gx11),
                      static_cast<unsigned long long>(gx12), static_cast<unsigned long long>(gx13),
                      static_cast<unsigned long long>(gx19), static_cast<unsigned long long>(gx20));
            const auto* cs = reinterpret_cast<const uint8_t*>(state_ptr);
            uint64_t gx24 = 0, gx25 = 0, gx26 = 0, gx27 = 0, gx28 = 0;
            std::memcpy(&gx24, cs + 24 * 8, 8);
            std::memcpy(&gx25, cs + 25 * 8, 8);
            std::memcpy(&gx26, cs + 26 * 8, 8);
            std::memcpy(&gx27, cs + 27 * 8, 8);
            std::memcpy(&gx28, cs + 28 * 8, 8);
            CrashKlog("memory: x21=0x%llx x22=0x%llx x23=0x%llx x24=0x%llx x25=0x%llx x26=0x%llx x27=0x%llx x28=0x%llx",
                      static_cast<unsigned long long>(gx21), static_cast<unsigned long long>(gx22),
                      static_cast<unsigned long long>(gx23), static_cast<unsigned long long>(gx24),
                      static_cast<unsigned long long>(gx25), static_cast<unsigned long long>(gx26),
                      static_cast<unsigned long long>(gx27), static_cast<unsigned long long>(gx28));
            bool callee_dumped = false;
            if (fbase != 0 && glr >= 0x8000004ull && glr < 0x3F00000000ull && (glr & 3ull) == 0 &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 4), 4)) {
                uint32_t call_insn = 0;
                std::memcpy(&call_insn, reinterpret_cast<const void*>(fbase + glr - 4), 4);
                if ((call_insn & 0xFC000000u) == 0x94000000u) {
                    int32_t imm26 = static_cast<int32_t>(call_insn & 0x03FFFFFFu);
                    if (imm26 & 0x02000000) imm26 |= static_cast<int32_t>(0xFC000000u);
                    const uint64_t callee = (glr - 4ull) + static_cast<int64_t>(imm26) * 4ll;
                    if (callee >= 0x8000000ull && callee < 0x3F00000000ull &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + callee), 64)) {
                        uint32_t ci[16]{};
                        std::memcpy(ci, reinterpret_cast<const void*>(fbase + callee), 64);
                        CrashKlog("memory: callee@0x%llx+0:  %08x %08x %08x %08x %08x %08x %08x %08x",
                                  static_cast<unsigned long long>(callee),
                                  ci[0], ci[1], ci[2], ci[3], ci[4], ci[5], ci[6], ci[7]);
                        CrashKlog("memory: callee@0x%llx+32: %08x %08x %08x %08x %08x %08x %08x %08x",
                                  static_cast<unsigned long long>(callee),
                                  ci[8], ci[9], ci[10], ci[11], ci[12], ci[13], ci[14], ci[15]);
                        callee_dumped = true;
                    } else {
                        CrashKlog("memory: callee@0x%llx <unmapped>", static_cast<unsigned long long>(callee));
                    }
                }
            }
            if (!callee_dumped && fbase != 0) {
                const uint64_t gsp = static_cast<uint64_t>(mc.mc_rsi);
                if (gsp >= 0x08000000ull && gsp <= kFastmemSize - 64ull && (gsp & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp), 64)) {
                    uint64_t sw[8]{};
                    std::memcpy(sw, reinterpret_cast<const void*>(fbase + gsp), 64);
                    CrashKlog("memory: [sp=0x%llx+0..64]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(gsp),
                              static_cast<unsigned long long>(sw[0]), static_cast<unsigned long long>(sw[1]),
                              static_cast<unsigned long long>(sw[2]), static_cast<unsigned long long>(sw[3]),
                              static_cast<unsigned long long>(sw[4]), static_cast<unsigned long long>(sw[5]),
                              static_cast<unsigned long long>(sw[6]), static_cast<unsigned long long>(sw[7]));
                }
                const uint64_t gfp = static_cast<uint64_t>(mc.mc_rdi);
                if (gfp >= 0x08000080ull && gfp <= kFastmemSize - 16ull && (gfp & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gfp - 80ull), 96)) {
                    uint64_t fw[12]{};
                    std::memcpy(fw, reinterpret_cast<const void*>(fbase + gfp - 80ull), 96);
                    CrashKlog("memory: [fp=0x%llx-80..-16]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(gfp),
                              static_cast<unsigned long long>(fw[0]), static_cast<unsigned long long>(fw[1]),
                              static_cast<unsigned long long>(fw[2]), static_cast<unsigned long long>(fw[3]),
                              static_cast<unsigned long long>(fw[4]), static_cast<unsigned long long>(fw[5]),
                              static_cast<unsigned long long>(fw[6]), static_cast<unsigned long long>(fw[7]));
                    CrashKlog("memory: [fp=0x%llx-16..+16]: %016llx %016llx | %016llx %016llx",
                              static_cast<unsigned long long>(gfp),
                              static_cast<unsigned long long>(fw[8]), static_cast<unsigned long long>(fw[9]),
                              static_cast<unsigned long long>(fw[10]), static_cast<unsigned long long>(fw[11]));
                }
            }
            {
                const uint64_t gx0 = static_cast<uint64_t>(mc.mc_rbx);
                if (fbase != 0 && gx0 >= 0x10000000ull && gx0 < 0x3F00000000ull && (gx0 & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gx0), 64)) {
                    uint64_t m0[8]{};
                    std::memcpy(m0, reinterpret_cast<const void*>(fbase + gx0), 64);
                    CrashKlog("memory: [x0+0..64]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(m0[0]), static_cast<unsigned long long>(m0[1]),
                              static_cast<unsigned long long>(m0[2]), static_cast<unsigned long long>(m0[3]),
                              static_cast<unsigned long long>(m0[4]), static_cast<unsigned long long>(m0[5]),
                              static_cast<unsigned long long>(m0[6]), static_cast<unsigned long long>(m0[7]));
                }
            }
        }
        if (is_jit && fbase != 0 && gpc >= 0x08000000ull && gpc < 0x100000000ull) {
            if (CanReadHostRange(reinterpret_cast<const void*>(fbase + gpc - 64), 160)) {
                const auto* w = reinterpret_cast<const uint32_t*>(fbase + gpc);
                CrashKlog("memory: insns-64:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-16], w[-15], w[-14], w[-13], w[-12], w[-11], w[-10], w[-9]);
                CrashKlog("memory: insns-32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-8], w[-7], w[-6], w[-5], w[-4], w[-3], w[-2], w[-1]);
                CrashKlog("memory: insns+0:   %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                CrashKlog("memory: insns+32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
                CrashKlog("memory: insns+64:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[16], w[17], w[18], w[19], w[20], w[21], w[22], w[23]);
            }
        }
        // Dump caller body independently of gpc (blk_pc can be stale on chained BL/B blocks).
        if (is_jit && fbase != 0 && glr != gpc &&
            glr >= 0x08000000ull && glr < 0x100000000ull && (glr & 3ull) == 0) {
            if (glr >= 0x080000a0ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 160ull), 128)) {
                const auto* lw = reinterpret_cast<const uint32_t*>(fbase + glr);
                CrashKlog("memory: lr-160:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-40], lw[-39], lw[-38], lw[-37], lw[-36], lw[-35], lw[-34], lw[-33]);
                CrashKlog("memory: lr-128:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-32], lw[-31], lw[-30], lw[-29], lw[-28], lw[-27], lw[-26], lw[-25]);
                CrashKlog("memory: lr-96:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-24], lw[-23], lw[-22], lw[-21], lw[-20], lw[-19], lw[-18], lw[-17]);
                CrashKlog("memory: lr-64:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-16], lw[-15], lw[-14], lw[-13], lw[-12], lw[-11], lw[-10], lw[-9]);
            }
            if (glr >= 0x08000020ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 32ull), 192)) {
                const auto* lw = reinterpret_cast<const uint32_t*>(fbase + glr);
                CrashKlog("memory: lr-32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-8], lw[-7], lw[-6], lw[-5], lw[-4], lw[-3], lw[-2], lw[-1]);
                CrashKlog("memory: lr+0:      %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[0], lw[1], lw[2], lw[3], lw[4], lw[5], lw[6], lw[7]);
                CrashKlog("memory: lr+32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[8], lw[9], lw[10], lw[11], lw[12], lw[13], lw[14], lw[15]);
                CrashKlog("memory: lr+64:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[16], lw[17], lw[18], lw[19], lw[20], lw[21], lw[22], lw[23]);
                CrashKlog("memory: lr+96:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[24], lw[25], lw[26], lw[27], lw[28], lw[29], lw[30], lw[31]);
            }
        }
        if (is_jit && fbase != 0 && gpc >= 0x08000000ull && gpc < 0x100000000ull) {
            if (gx21 >= 0x08000000ull && gx21 < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx21), 64)) {
                uint64_t m21[8]{};
                std::memcpy(m21, reinterpret_cast<const void*>(fbase + gx21), 64);
                CrashKlog("memory: [x21=0x%llx]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(gx21),
                          static_cast<unsigned long long>(m21[0]), static_cast<unsigned long long>(m21[1]),
                          static_cast<unsigned long long>(m21[2]), static_cast<unsigned long long>(m21[3]),
                          static_cast<unsigned long long>(m21[4]), static_cast<unsigned long long>(m21[5]),
                          static_cast<unsigned long long>(m21[6]), static_cast<unsigned long long>(m21[7]));
                char s21[65]{};
                const auto* p21 = reinterpret_cast<const uint8_t*>(m21);
                for (size_t i = 0; i < 64; ++i) {
                    s21[i] = (p21[i] >= 32 && p21[i] < 127) ? static_cast<char>(p21[i]) : '.';
                }
                CrashKlog("memory: [x21 ascii]: \"%s\"", s21);
            }
            if (gx23 >= 0x10000000ull && gx23 < 0x3F00000000ull && (gx23 & 3ull) == 0 &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx23), 96)) {
                uint32_t m23[24]{};
                std::memcpy(m23, reinterpret_cast<const void*>(fbase + gx23), 96);
                CrashKlog("memory: [x23=0x%llx]+0:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[0], m23[1], m23[2], m23[3], m23[4], m23[5], m23[6], m23[7]);
                CrashKlog("memory: [x23=0x%llx]+32: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[8], m23[9], m23[10], m23[11], m23[12], m23[13], m23[14], m23[15]);
                CrashKlog("memory: [x23=0x%llx]+64: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[16], m23[17], m23[18], m23[19], m23[20], m23[21], m23[22], m23[23]);
                // Dump FRHIGPUBufferReadback::Lock (0x90face4) and [sp] (readback obj)
                if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x90face4ull), 128)) {
                    uint32_t lk[32]{};
                    std::memcpy(lk, reinterpret_cast<const void*>(fbase + 0x90face4ull), 128);
                    for (int ri = 0; ri < 32; ri += 8) {
                        CrashKlog("memory: lock+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  ri * 4, lk[ri], lk[ri+1], lk[ri+2], lk[ri+3],
                                  lk[ri+4], lk[ri+5], lk[ri+6], lk[ri+7]);
                    }
                }
                if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x92b2700ull), 256)) {
                    uint32_t pr[64]{};
                    std::memcpy(pr, reinterpret_cast<const void*>(fbase + 0x92b2700ull), 256);
                    for (int ri = 0; ri < 64; ri += 8) {
                        CrashKlog("memory: pre+%02x:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  ri * 4, pr[ri], pr[ri+1], pr[ri+2], pr[ri+3],
                                  pr[ri+4], pr[ri+5], pr[ri+6], pr[ri+7]);
                    }
                }
                uint64_t gsp = 0;
                std::memcpy(&gsp, reinterpret_cast<const uint8_t*>(state_ptr) + 31 * 8, 8);
                uint64_t rb_obj = 0;
                if (gsp >= 0x10000000ull && gsp < 0x3F00000000ull &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp), 16)) {
                    std::memcpy(&rb_obj, reinterpret_cast<const void*>(fbase + gsp), 8);
                    if (rb_obj >= 0x10000000ull && rb_obj < 0x3F00000000ull &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + rb_obj), 96)) {
                        uint64_t rbm[12]{};
                        std::memcpy(rbm, reinterpret_cast<const void*>(fbase + rb_obj), 96);
                        CrashKlog("memory: rb_obj=0x%llx: %016llx %016llx %016llx %016llx | %016llx %016llx",
                                  static_cast<unsigned long long>(rb_obj),
                                  static_cast<unsigned long long>(rbm[0]), static_cast<unsigned long long>(rbm[1]),
                                  static_cast<unsigned long long>(rbm[2]), static_cast<unsigned long long>(rbm[3]),
                                  static_cast<unsigned long long>(rbm[4]), static_cast<unsigned long long>(rbm[5]));
                        CrashKlog("memory: rb_obj+48: %016llx %016llx %016llx %016llx | %016llx %016llx",
                                  static_cast<unsigned long long>(rbm[6]), static_cast<unsigned long long>(rbm[7]),
                                  static_cast<unsigned long long>(rbm[8]), static_cast<unsigned long long>(rbm[9]),
                                  static_cast<unsigned long long>(rbm[10]), static_cast<unsigned long long>(rbm[11]));
                        const uint64_t vt = rbm[0];
                        if (vt >= 0x08000000ull && vt < 0x100000000ull && (vt & 7ull) == 0 &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + vt), 64)) {
                            const auto* vtw = reinterpret_cast<const uint64_t*>(fbase + vt);
                            const uint64_t pfn = vtw[3];
                            CrashKlog("memory: rb_vt=0x%llx poll_fn=0x%llx v[0..5]=%llx,%llx,%llx,%llx,%llx,%llx",
                                      static_cast<unsigned long long>(vt), static_cast<unsigned long long>(pfn),
                                      static_cast<unsigned long long>(vtw[0]), static_cast<unsigned long long>(vtw[1]),
                                      static_cast<unsigned long long>(vtw[2]), static_cast<unsigned long long>(vtw[3]),
                                      static_cast<unsigned long long>(vtw[4]), static_cast<unsigned long long>(vtw[5]));
                            if (pfn >= 0x08000000ull && pfn < 0x100000000ull && (pfn & 3ull) == 0 &&
                                CanReadHostRange(reinterpret_cast<const void*>(fbase + pfn), 192)) {
                                const auto* pw = reinterpret_cast<const uint32_t*>(fbase + pfn);
                                for (uint32_t k = 0; k < 48; k += 8) {
                                    CrashKlog("memory: poll+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              k * 4u, pw[k], pw[k+1], pw[k+2], pw[k+3],
                                              pw[k+4], pw[k+5], pw[k+6], pw[k+7]);
                                }
                            }
                        }
                        if (gx21 >= 0x100000000ull && gx21 < 0x3F00000000ull &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + gx21 + 480), 48)) {
                            uint64_t rdata = 0; uint32_t rcap = 0, rhead = 0, rnum = 0;
                            std::memcpy(&rdata, reinterpret_cast<const void*>(fbase + gx21 + 488), 8);
                            std::memcpy(&rcap, reinterpret_cast<const void*>(fbase + gx21 + 504), 4);
                            std::memcpy(&rhead, reinterpret_cast<const void*>(fbase + gx21 + 508), 4);
                            std::memcpy(&rnum, reinterpret_cast<const void*>(fbase + gx21 + 512), 4);
                            CrashKlog("memory: ring data=0x%llx cap=%u head=%u num=%u",
                                      static_cast<unsigned long long>(rdata), rcap, rhead, rnum);
                            if (rdata >= 0x100000000ull && rdata < 0x3F00000000ull && rcap > 0 && rcap <= 16) {
                                for (uint32_t ri = 0; ri < rcap && ri < 8; ++ri) {
                                    uint64_t ep = 0;
                                    if (CanReadHostRange(reinterpret_cast<const void*>(fbase + rdata + ri * 8ull), 8))
                                        std::memcpy(&ep, reinterpret_cast<const void*>(fbase + rdata + ri * 8ull), 8);
                                    uint64_t ef[4]{};
                                    if (ep >= 0x100000000ull && ep < 0x3F00000000ull &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ep), 32))
                                        std::memcpy(ef, reinterpret_cast<const void*>(fbase + ep), 32);
                                    uint64_t ff[8]{};
                                    if (ef[1] >= 0x100000000ull && ef[1] < 0x3F00000000ull &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ef[1]), 64))
                                        std::memcpy(ff, reinterpret_cast<const void*>(fbase + ef[1]), 64);
                                    CrashKlog("memory: ring[%u]=0x%llx e={%llx,%llx,%llx,%llx} f={%llx,%llx,%llx,%llx,%llx,%llx}",
                                              ri, static_cast<unsigned long long>(ep),
                                              static_cast<unsigned long long>(ef[0]), static_cast<unsigned long long>(ef[1]),
                                              static_cast<unsigned long long>(ef[2]), static_cast<unsigned long long>(ef[3]),
                                              static_cast<unsigned long long>(ff[0]), static_cast<unsigned long long>(ff[2]),
                                              static_cast<unsigned long long>(ff[3]), static_cast<unsigned long long>(ff[4]),
                                              static_cast<unsigned long long>(ff[5]), static_cast<unsigned long long>(ff[6]));
                                    if (ri == 2 && ff[0] >= 0x08000000ull && ff[0] < 0x100000000ull && (ff[0] & 7ull) == 0 &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ff[0]), 64)) {
                                        const auto* fvt = reinterpret_cast<const uint64_t*>(fbase + ff[0]);
                                        const uint64_t fp = fvt[3];
                                        CrashKlog("memory: fence_vt=0x%llx fence_poll=0x%llx",
                                                  static_cast<unsigned long long>(ff[0]), static_cast<unsigned long long>(fp));
                                        if (fp >= 0x08000000ull && fp < 0x100000000ull && (fp & 3ull) == 0 &&
                                            CanReadHostRange(reinterpret_cast<const void*>(fbase + fp), 256)) {
                                            const auto* fpw = reinterpret_cast<const uint32_t*>(fbase + fp);
                                            for (uint32_t k = 0; k < 64; k += 8) {
                                                CrashKlog("memory: fpoll+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                                          k * 4u, fpw[k], fpw[k+1], fpw[k+2], fpw[k+3],
                                                          fpw[k+4], fpw[k+5], fpw[k+6], fpw[k+7]);
                                            }
                                        }
                                    }
                                    if (ri == 2 && ff[4] >= 0x100000000ull && ff[4] < 0x3F00000000ull && (ff[4] & 7ull) == 0 &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ff[4]), 128)) {
                                        const auto* sn = reinterpret_cast<const uint64_t*>(fbase + ff[4]);
                                        CrashKlog("memory: sync_obj=0x%llx: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                                                  static_cast<unsigned long long>(ff[4]),
                                                  static_cast<unsigned long long>(sn[0]), static_cast<unsigned long long>(sn[1]),
                                                  static_cast<unsigned long long>(sn[2]), static_cast<unsigned long long>(sn[3]),
                                                  static_cast<unsigned long long>(sn[4]), static_cast<unsigned long long>(sn[5]),
                                                  static_cast<unsigned long long>(sn[6]), static_cast<unsigned long long>(sn[7]));
                                        CrashKlog("memory: sync_obj+64: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                                                  static_cast<unsigned long long>(sn[8]), static_cast<unsigned long long>(sn[9]),
                                                  static_cast<unsigned long long>(sn[10]), static_cast<unsigned long long>(sn[11]),
                                                  static_cast<unsigned long long>(sn[12]), static_cast<unsigned long long>(sn[13]),
                                                  static_cast<unsigned long long>(sn[14]), static_cast<unsigned long long>(sn[15]));
                                    }
                                    if (ri == 2) {
                                        uint64_t sw_fn = 0;
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x11d325c8ull), 8)) {
                                            std::memcpy(&sw_fn, reinterpret_cast<const void*>(fbase + 0x11d325c8ull), 8);
                                        }
                                        uint32_t s1 = 0, s2 = 0, s3 = 0;
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8a111000ull), 4))
                                            std::memcpy(&s1, reinterpret_cast<const void*>(fbase + 0xa8a111000ull), 4);
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8a112000ull), 4))
                                            std::memcpy(&s2, reinterpret_cast<const void*>(fbase + 0xa8a112000ull), 4);
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8d54d000ull), 4))
                                            std::memcpy(&s3, reinterpret_cast<const void*>(fbase + 0xa8d54d000ull), 4);
                                        CrashKlog("memory: nvnSyncWait=0x%llx sem[a8a111]=0x%x(%u) sem[a8a112]=0x%x(%u) sem[a8d54d]=0x%x(%u)",
                                                  static_cast<unsigned long long>(sw_fn), s1, s1, s2, s2, s3, s3);
                                        if (sw_fn >= 0x08000000ull && sw_fn < 0x100000000ull && (sw_fn & 3ull) == 0 &&
                                            CanReadHostRange(reinterpret_cast<const void*>(fbase + sw_fn), 256)) {
                                            const auto* sw = reinterpret_cast<const uint32_t*>(fbase + sw_fn);
                                            for (uint32_t k = 0; k < 64; k += 8) {
                                                CrashKlog("memory: swait+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                                          k * 4u, sw[k], sw[k+1], sw[k+2], sw[k+3],
                                                          sw[k+4], sw[k+5], sw[k+6], sw[k+7]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            uint64_t gx25_str = 0;
            std::memcpy(&gx25_str, reinterpret_cast<const uint8_t*>(state_ptr) + 25 * 8, 8);
            if (gx25_str >= 0x08000000ull && gx25_str < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx25_str), 64)) {
                char s25[65]{};
                const auto* p25 = reinterpret_cast<const uint8_t*>(fbase + gx25_str);
                for (size_t i = 0; i < 64 && p25[i] != 0; ++i) {
                    s25[i] = (p25[i] >= 32 && p25[i] < 127) ? static_cast<char>(p25[i]) : '.';
                }
                if (s25[0] != '\0') {
                    CrashKlog("memory: [x25=0x%llx] str=\"%s\"", static_cast<unsigned long long>(gx25_str), s25);
                }
            }
            const uint64_t gx2 = static_cast<uint64_t>(mc.mc_r12);
            if (gx2 >= 0x40000000ull && gx2 < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx2), 64)) {
                char sbuf[65]{};
                const auto* p = reinterpret_cast<const uint8_t*>(fbase + gx2);
                for (size_t i = 0; i < 64 && p[i] != 0; ++i) {
                    sbuf[i] = (p[i] >= 32 && p[i] < 127) ? static_cast<char>(p[i]) : '.';
                }
                if (sbuf[0] != '\0') {
                    CrashKlog("memory: [x2=0x%llx] str=\"%s\"", static_cast<unsigned long long>(gx2), sbuf);
                }
            }
            if (gpc == 0x80a5ae0ull || gpc == 0x80a5b14ull) {
                const uint64_t gsp = static_cast<uint64_t>(mc.mc_rsi);
                uint64_t gx27_cur = 0;
                std::memcpy(&gx27_cur, reinterpret_cast<const uint8_t*>(state_ptr) + 27 * 8, 8);
                if (gsp >= kStackRegionVa && gsp < kStackRegionVa + kStackRegionSize &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp + 0x98), 0x90)) {
                    uint8_t bidx = 0;
                    uint64_t saved_cnt = 0, saved_i = 0;
                    std::memcpy(&bidx, reinterpret_cast<const void*>(fbase + gsp + 0x120), 1);
                    std::memcpy(&saved_cnt, reinterpret_cast<const void*>(fbase + gsp + 0x98), 8);
                    std::memcpy(&saved_i, reinterpret_cast<const void*>(fbase + gsp + 0xb8), 8);
                    platform::Log("memory: loop bidx=%u saved_cnt=%llu saved_i=%llu x23=0x%llx x27=0x%llx",
                                  bidx, static_cast<unsigned long long>(saved_cnt),
                                  static_cast<unsigned long long>(saved_i),
                                  static_cast<unsigned long long>(gx23),
                                  static_cast<unsigned long long>(gx27_cur));
                    uint64_t base_guess = gx27_cur - saved_i * 0x28ull;
                    if (base_guess >= 0x100000000ull && base_guess < 0x3F00000000ull && (base_guess & 7ull) == 0) {
                        const uint64_t nshow = (saved_i + 1 < 22) ? (saved_i + 1) : 22;
                        for (uint64_t ei = 0; ei < nshow; ++ei) {
                            if (!CanReadHostRange(reinterpret_cast<const void*>(fbase + base_guess + ei * 40), 40)) break;
                            uint64_t b0[5]{};
                            std::memcpy(b0, reinterpret_cast<const void*>(fbase + base_guess + ei * 40), 40);
                            platform::Log("memory: arr[%2llu]@0x%llx: %016llx %016llx %016llx %016llx %016llx",
                                          static_cast<unsigned long long>(ei),
                                          static_cast<unsigned long long>(base_guess + ei * 40),
                                          static_cast<unsigned long long>(b0[0]), static_cast<unsigned long long>(b0[1]),
                                          static_cast<unsigned long long>(b0[2]), static_cast<unsigned long long>(b0[3]),
                                          static_cast<unsigned long long>(b0[4]));
                        }
                    }
                    if (gx23 >= 0x100000000ull && gx23 < 0x3F00000000ull && (gx23 & 7ull) == 0 &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + gx23 + 0x30), 16)) {
                        uint32_t nbuckets = 0;
                        uint64_t bptr = 0;
                        std::memcpy(&nbuckets, reinterpret_cast<const void*>(fbase + gx23 + 0x30), 4);
                        std::memcpy(&bptr, reinterpret_cast<const void*>(fbase + gx23 + 0x38), 8);
                        uint32_t bcnt = 0;
                        uint64_t bitems = 0;
                        if (bptr >= 0x100000000ull && bptr < 0x3F00000000ull && bidx < nbuckets &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull), 16)) {
                            std::memcpy(&bcnt, reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull), 4);
                            std::memcpy(&bitems, reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull + 8), 8);
                        }
                        platform::Log("memory: x23 nbuckets=%u bptr=0x%llx bucket[%u]={cnt=%u items=0x%llx}",
                                      nbuckets, static_cast<unsigned long long>(bptr), bidx,
                                      bcnt, static_cast<unsigned long long>(bitems));
                    }
                }
            }
            uint64_t fp = static_cast<uint64_t>(mc.mc_rdi);
            for (int f = 0; f < 10 && fp >= kStackRegionVa && fp < kStackRegionVa + kStackRegionSize && (fp & 7ull) == 0; ++f) {
                if (!CanReadHostRange(reinterpret_cast<const void*>(fbase + fp), 16)) {
                    CrashKlog("memory:   bt[%d] fp=0x%llx <unmapped>", f, static_cast<unsigned long long>(fp));
                    break;
                }
                uint64_t next_fp = 0, next_lr = 0;
                std::memcpy(&next_fp, reinterpret_cast<const void*>(fbase + fp), 8);
                std::memcpy(&next_lr, reinterpret_cast<const void*>(fbase + fp + 8), 8);
                CrashKlog("memory:   bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp), static_cast<unsigned long long>(next_lr));
                if (f <= 2 && next_lr >= 0x08000000ull && next_lr < 0x100000000ull && (next_lr & 3ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + next_lr - 32), 64)) {
                    const auto* bw = reinterpret_cast<const uint32_t*>(fbase + next_lr);
                    CrashKlog("memory:   bt%d-32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                              f, bw[-8], bw[-7], bw[-6], bw[-5], bw[-4], bw[-3], bw[-2], bw[-1]);
                    CrashKlog("memory:   bt%d+0:   %08x %08x %08x %08x | %08x %08x %08x %08x",
                              f, bw[0], bw[1], bw[2], bw[3], bw[4], bw[5], bw[6], bw[7]);
                }
                if (next_fp <= fp) break;
                fp = next_fp;
            }
        }
        sceKernelUsleep(400000);
    }
    const struct sigaction* prev_sa = &g_prev_sigsegv;
    if (sig == SIGBUS) {
        prev_sa = &g_prev_sigbus;
#ifndef MARIACHII_PUBLIC_BUILD
    } else if (sig == SIGILL) {
        prev_sa = &g_prev_sigill;
    } else if (sig == SIGFPE) {
        prev_sa = &g_prev_sigfpe;
    } else if (sig == SIGABRT) {
        prev_sa = &g_prev_sigabrt;
    } else if (sig == SIGTRAP) {
        prev_sa = &g_prev_sigtrap;
    } else if (sig == SIGSYS) {
        prev_sa = &g_prev_sigsys;
#endif
    }
    if (prev_sa->sa_flags & SA_SIGINFO) {
        if (prev_sa->sa_sigaction != nullptr) {
            prev_sa->sa_sigaction(sig, info, uctx);
            return;
        }
    } else if (prev_sa->sa_handler != SIG_DFL && prev_sa->sa_handler != SIG_IGN) {
        prev_sa->sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
    raise(sig);
}


FaultDecompScratch g_fault_decomp[kFaultScratchSlots + 1u]{};

} // namespace

namespace detail {

bool InstallFaultSignals(GuestMemory* mem) {
    g_active_memory.store(mem, std::memory_order_release);
    alignas(16) static uint8_t s_sig_alt_stack[65536];
    stack_t alt{};
    alt.ss_sp = s_sig_alt_stack;
    alt.ss_size = sizeof(s_sig_alt_stack);
    alt.ss_flags = 0;
    const bool has_alt = (sigaltstack(&alt, nullptr) == 0);
    struct sigaction sa {};
    sa.sa_sigaction = SigsegvHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | (has_alt ? SA_ONSTACK : 0);
    if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) {
        return false;
    }
    sigaction(SIGBUS, &sa, &g_prev_sigbus);
#ifndef MARIACHII_PUBLIC_BUILD
    sigaction(SIGILL, &sa, &g_prev_sigill);
    sigaction(SIGFPE, &sa, &g_prev_sigfpe);
    sigaction(SIGABRT, &sa, &g_prev_sigabrt);
    sigaction(SIGTRAP, &sa, &g_prev_sigtrap);
    sigaction(SIGSYS, &sa, &g_prev_sigsys);
#endif
    g_sig_installed = true;
    return true;
}

void UninstallFaultSignals() {
    if (g_sig_installed) {
        sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
        sigaction(SIGBUS, &g_prev_sigbus, nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
        sigaction(SIGILL, &g_prev_sigill, nullptr);
        sigaction(SIGFPE, &g_prev_sigfpe, nullptr);
        sigaction(SIGABRT, &g_prev_sigabrt, nullptr);
        sigaction(SIGTRAP, &g_prev_sigtrap, nullptr);
        sigaction(SIGSYS, &g_prev_sigsys, nullptr);
#endif
        g_sig_installed = false;
    }
    g_active_memory.store(nullptr, std::memory_order_release);
}

} // namespace detail

FaultDecompScratch* ClaimDecompScratch(bool is_prefetch) {
    if (is_prefetch) {
        FaultDecompScratch& s = g_fault_decomp[kPrefetchScratchSlot];
        if (s.busy.exchange(true, std::memory_order_acquire)) {
            return nullptr;
        }
        if (!s.codec_ctx.IsInitialized()) {
            (void)s.codec_ctx.Init();
        }
        return &s;
    }
    constexpr uint32_t kMaxSleepRounds = 10000u; // ~500 ms bounded wait
    uint32_t spins = 0u;
    uint32_t sleep_rounds = 0u;
    for (;;) {
        for (size_t i = 0u; i < kFaultScratchSlots; ++i) {
            FaultDecompScratch& s = g_fault_decomp[i];
            if (!s.busy.exchange(true, std::memory_order_acquire)) {
                if (!s.codec_ctx.IsInitialized()) {
                    (void)s.codec_ctx.Init();
                }
                return &s;
            }
        }
        if (++spins < 256u) {
            _mm_pause();
        } else {
            if (++sleep_rounds > kMaxSleepRounds) {
                return nullptr;
            }
            const struct timespec ts { 0, 50000 };
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
}


// ----------------------------------------------------------------- DirtyBitmap

void DirtyBitmap::ClearAll() {
    for (size_t i = 0; i < kWordCount; ++i) {
        words_[i].store(0, std::memory_order_relaxed);
    }
}

void DirtyBitmap::MarkRange(uint64_t guest_offset, size_t size) {
    if (size == 0 || guest_offset >= kGuestDramSize) {
        return;
    }
    const size_t first_page = static_cast<size_t>(guest_offset / kGuestPageSize);
    const size_t last_page = static_cast<size_t>(
        (guest_offset + size - 1 < kGuestDramSize ? guest_offset + size - 1 : kGuestDramSize - 1) /
        kGuestPageSize);

    size_t word = first_page >> 6;
    const size_t end_word = last_page >> 6;
    const unsigned first_bit = static_cast<unsigned>(first_page & 63);
    const unsigned last_bit = static_cast<unsigned>(last_page & 63);

    if (word == end_word) {
        const uint64_t mask = (~0ull << first_bit) & (~0ull >> (63 - last_bit));
        words_[word].fetch_or(mask, std::memory_order_relaxed);
        return;
    }

    words_[word].fetch_or(~0ull << first_bit, std::memory_order_relaxed);
    for (size_t w = word + 1; w < end_word; ++w) {
        words_[w].store(~0ull, std::memory_order_relaxed);
    }
    words_[end_word].fetch_or(~0ull >> (63 - last_bit), std::memory_order_relaxed);
}

bool DirtyBitmap::ConsumeRange(uint64_t guest_offset, size_t size) {
    if (size == 0 || guest_offset >= kGuestDramSize) {
        return false;
    }
    const size_t first_page = static_cast<size_t>(guest_offset / kGuestPageSize);
    const size_t last_page = static_cast<size_t>(
        (guest_offset + size - 1 < kGuestDramSize ? guest_offset + size - 1 : kGuestDramSize - 1) /
        kGuestPageSize);

    size_t word = first_page >> 6;
    const size_t end_word = last_page >> 6;
    const unsigned first_bit = static_cast<unsigned>(first_page & 63);
    const unsigned last_bit = static_cast<unsigned>(last_page & 63);

    if (word == end_word) {
        const uint64_t mask = (~0ull << first_bit) & (~0ull >> (63 - last_bit));
        return (words_[word].fetch_and(~mask, std::memory_order_acq_rel) & mask) != 0;
    }

    uint64_t dirty = 0;
    const uint64_t head_mask = ~0ull << first_bit;
    dirty |= words_[word].fetch_and(~head_mask, std::memory_order_acq_rel) & head_mask;
    for (size_t w = word + 1; w < end_word; ++w) {
        if (words_[w].load(std::memory_order_relaxed) != 0) {
            dirty |= words_[w].exchange(0, std::memory_order_acq_rel);
        }
    }
    const uint64_t tail_mask = ~0ull >> (63 - last_bit);
    dirty |= words_[end_word].fetch_and(~tail_mask, std::memory_order_acq_rel) & tail_mask;
    return dirty != 0;
}

bool DirtyBitmap::IsPageDirty(size_t page_index) const {
    if (page_index >= kTotalPages) {
        return false;
    }
    return (words_[page_index >> 6].load(std::memory_order_relaxed) & (1ull << (page_index & 63))) != 0;
}


bool GuestMemory::AllocateDirectUnitFallback(int64_t* out_phys) {
    platform::ScopedSignalSafeStallNote stall_note(platform::StallWaitKind::DmFallbackWait);
    int32_t rc = -1;
    bool armed_emerg = false;
    // Wait up to ~1.5 s with zero reclaim progress (and ~8.0 s hard cap while PackWorkerLoop is
    // actively freeing 64 KiB sub-units into FlexPackPool or swap) so concurrent warm-cache load
    // faults never time out prematurely while hundreds of MiB of Flex RAM remain free.
    const uint64_t start = platform::NowNs();
    uint64_t progress = start;
    uint64_t last_total_packed = total_packed_units_.load(std::memory_order_relaxed);
    uint64_t last_compacted = compacted_blocks_.load(std::memory_order_relaxed);
    uint64_t last_stock_tail = stock_tail_.load(std::memory_order_relaxed);
    for (int attempt = 0; ; ++attempt) {
        int64_t phys = 0;
        if (attempt > 0 && PopStockUnit(&phys)) {
            if (armed_emerg) emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_release);
            *out_phys = phys;
            return true;
        }
        // Try 2 MiB block first, then immediately fall back to 64 KiB on the very first attempt
        // so fragmented DM never causes 40 ms / 80 ms sleep stalls on page faults or romfs reads!
        if (AllocPhys64KBatch(&phys, 1u, /*allow_64k_fallback=*/true, &rc) == 1u) {
            if (armed_emerg) emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_release);
            *out_phys = phys;
            return true;
        }
        if (rc == EAGAIN) {
            // Refill lock contention (not Direct Memory exhaustion). Under strict SCHED_FIFO, if
            // guest-stock was preempted while holding dm_refill_busy_, transiently boost it above
            // FrameCritical (384) so it completes AllocPhys64KBatch immediately instead of starving
            // faulting guest cores into a false OOM SIGSEGV.
            if (attempt >= 20 && stock_thread_running_ && !stop_stock_.load(std::memory_order_acquire) &&
                !stock_refill_boosted_.exchange(true, std::memory_order_acq_rel)) {
                (void)scePthreadSetprio(stock_thread_, 380);
            }
            const uint64_t now_eagain = platform::NowNs();
            if (now_eagain - start < 12'000'000'000ull) {
                progress = now_eagain;
                const struct timespec ts{0, attempt < 200 ? 50000L : 250000L};
                nanosleep(&ts, nullptr);
                continue;
            }
        }
        // Only count a Direct Memory shortage on real ENOMEM, never on refill lock contention (EAGAIN).
        if (!armed_emerg && rc != EAGAIN) {
            armed_emerg = true;
            residency_.shortages.fetch_add(1, std::memory_order_relaxed);
            emergency_reclaim_waiters_.fetch_add(1u, std::memory_order_acq_rel);
        }
        const uint64_t cur_total_packed = total_packed_units_.load(std::memory_order_relaxed);
        const uint64_t cur_compacted = compacted_blocks_.load(std::memory_order_relaxed);
        const uint64_t cur_stock_tail = stock_tail_.load(std::memory_order_relaxed);
        if (cur_total_packed != last_total_packed || cur_compacted != last_compacted ||
            cur_stock_tail != last_stock_tail) {
            last_total_packed = cur_total_packed;
            last_compacted = cur_compacted;
            last_stock_tail = cur_stock_tail;
            progress = platform::NowNs();
        }
        const uint64_t now = platform::NowNs();
        if (now - start >= 8'000'000'000ull || now - progress >= 1'500'000'000ull) break;
        const struct timespec wait{0, now - progress < 50'000'000ull ? 250000L : 5000000L};
        nanosleep(&wait, nullptr);
    }
    if (armed_emerg &&
        emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        NotifyDemandQuiet();
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        struct ps5_memory_stats ms {};
        const bool have_ms = ps5_memory_query(&ms);
        size_t flex_avail = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
        platform::Log("memory: FAIL | direct memory exhausted (rc=0x%x dm_free=%llu MiB largest=%llu MiB flex=%zu MiB blocks=%u pool=%u MiB packed=%llu total_packed=%llu host_io=%u)",
                      static_cast<unsigned>(rc),
                      have_ms ? static_cast<unsigned long long>(ms.free_bytes >> 20) : 0ull,
                      have_ms ? static_cast<unsigned long long>(ms.largest_bytes >> 20) : 0ull,
                      flex_avail >> 20,
                      dm_blocks_live_.load(std::memory_order_relaxed),
                      dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                      static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(total_packed_units_.load(std::memory_order_relaxed)),
                      host_io_active_.load(std::memory_order_relaxed));
    }
    return false;
}

void GuestMemory::ProtectFromSwap(size_t u, uint32_t until_sec, uint32_t touch_now_sec) {
    uint32_t ts = touch_now_sec;
    if (ts == 0u) {
        const uint64_t t_now = platform::NowNs();
        ts = static_cast<uint32_t>((t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    }
    uint32_t old_ts = history_[u].touch_sec.load(std::memory_order_relaxed);
    while (old_ts < ts && !history_[u].touch_sec.compare_exchange_weak(old_ts, ts, std::memory_order_relaxed)) {}
    auto& deadline = history_[u].no_swap_until;
    uint32_t old = deadline.load(std::memory_order_relaxed);
    while (old < until_sec && !deadline.compare_exchange_weak(old, until_sec, std::memory_order_relaxed)) {}
}

void GuestMemory::NoteHostIo(size_t u, uint32_t now_sec) {
    if (clean_ro_fragments_)
        clean_ro_fragments_[u % kFragmentSlots].writes.fetch_add(1, std::memory_order_release);
    auto& stamp = history_[u].last_io_sec;
    const uint32_t prev = stamp & 0x7fffffffu;
    const bool reused = prev && prev + 30u >= now_sec;
    stamp = now_sec | (reused ? 0x80000000u : 0u);
    ProtectFromSwap(u, now_sec + (reused ? 90u : 12u), now_sec);
    if (park_sec_[u] < now_sec + 25u) park_sec_[u] = now_sec + 25u;
    if (clean_ro_ != nullptr) {
        clean_ro_[u].tag_off = 0ull;
        SetUnitCleanRo(u, false);
    }
}

bool GuestMemory::EnsureWarm(size_t unit_index, uint64_t fastmem_gva, WarmTimings* timings) {
    return WarmUnit(unit_index, fastmem_gva, timings, nullptr);
}

struct GuestMemory::FaultActiveGuard {
    GuestMemory* owner;
    explicit FaultActiveGuard(GuestMemory* o) : owner(o) {
        owner->fault_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~FaultActiveGuard() {
        if (owner->fault_active_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            owner->NotifyDemandQuiet();
        }
    }
};

// Called only for explicit contiguous requests within one registered fastmem range.
// Contention, discontinuities and unsupported mappings take the scalar fault path.
bool GuestMemory::TryWarmStockRun(size_t first, uint64_t gva, size_t count, WarmTimings* timings) {
    count = std::min<size_t>(count, HOT_PARAM(warm_run_units));
    if (count < 2 || first > kTotalUnits - count || !gva || (gva & (kUnitSize - 1)) ||
        gva > kFastmemSize - count * kUnitSize) return false;
    FaultActiveGuard fault_guard(this);
    const uint64_t start = platform::NowNs();
    size_t locked = 0;
    for (; locked < count; ++locked) {
        uint64_t empty = 0;
        if (!unit_table_[first + locked].compare_exchange_strong(
                empty, kBusyBit, std::memory_order_acquire, std::memory_order_relaxed)) break;
    }
    const uint64_t before_pop = platform::NowNs();
    int64_t phys = -1;
    const size_t n = locked > 1 ? PopStockRun(locked, phys) : 0;
    while (locked > n) UnlockUnit(first + --locked, 0);
    if (!n) return false;
    stock_hits_.fetch_add(n, std::memory_order_relaxed);
    const uint64_t before_map = platform::NowNs();
    const int cpu = PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE;
    void* backing = backing_base_ + first * kUnitSize;
    const bool backed = sceKernelMapDirectMemory(&backing, n * kUnitSize,
        cpu | PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE, PS5_KERNEL_MAP_FIXED,
        phys, kUnitSize) == 0;
    void* fast = fastmem_base_ + gva;
    const bool mapped = backed && sceKernelMapDirectMemory(&fast, n * kUnitSize, cpu,
        PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0;
    const uint64_t done = platform::NowNs();
    residency_.lock_ns.fetch_add(before_pop - start, std::memory_order_relaxed);
    residency_.alloc_ns.fetch_add(before_map - before_pop, std::memory_order_relaxed);
    residency_.map_ns.fetch_add(done - before_map, std::memory_order_relaxed);
    if (timings) {
        timings->lock_ns += before_pop - start;
        timings->alloc_ns += before_map - before_pop;
        timings->map_ns += done - before_map;
    }
    if (!backed) {
        for (size_t i = 0; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(first + i, 0);
        }
        return false;
    }
    const uint32_t now_sec = static_cast<uint32_t>(
        (start > launch_ns_ ? start - launch_ns_ : 0ull) / 1'000'000'000ull) + 1u;
    const size_t base = static_cast<size_t>(phys) >> kUnitShift;
    const uint64_t flags = static_cast<uint64_t>(UnitState::Warm) | (mapped ? 0u : kMissingFastmemBit);
    backing_faults_.fetch_add(n, std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        const size_t u = first + i;
        SetUnitIncompressible(u, false);
        SetUnitTexCold(u, false);
        if (park_sec_[u] < now_sec + 15u) park_sec_[u] = now_sec + 15u;
        dm_owner_unit_[base + i].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
        // Keep ownership even on a fastmem failure. EnsureWarm repairs the alias.
        UnlockUnit(u, (static_cast<uint64_t>(base + i) << kPhysShift) | flags);
    }
    return mapped;
}

bool GuestMemory::WarmUnit(size_t unit_index, uint64_t fastmem_gva, WarmTimings* timings,
                           const uint8_t* full_unit, bool primary_fault) {
    if (unit_index >= kTotalUnits || (fastmem_gva & (kUnitSize - 1)) ||
        fastmem_gva > kFastmemSize - kUnitSize) return false;
    FaultActiveGuard fault_guard(this);
    const auto hint_epoch = prefetch_epoch_.load(std::memory_order_relaxed);
    const uint64_t t0 = platform::NowNs();
    const uint64_t word = LockUnit(unit_index);
    const auto state = static_cast<UnitState>(word & kStateMask);
    uint64_t mark = platform::NowNs();
    residency_.lock_ns.fetch_add(mark - t0, std::memory_order_relaxed);
    if (timings) timings->lock_ns += mark - t0;
    const uint32_t now_sec = static_cast<uint32_t>(
        (t0 > launch_ns_ ? (t0 - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    if (full_unit) {
        NoteHostIo(unit_index, now_sec);
        if (clean_ro_ != nullptr) {
            clean_ro_[unit_index].tag_off = 0ull;
            SetUnitCleanRo(unit_index, false);
        }
    }
    SetUnitIncompressible(unit_index, false);
    SetUnitTexCold(unit_index, false);
    int64_t phys = static_cast<int64_t>(word >> kPhysShift) << kUnitShift;
    auto map_fastmem = [&] {
        if (!fastmem_gva) return true;
        void* fva = fastmem_base_ + fastmem_gva;
        return sceKernelMapDirectMemory(&fva, kUnitSize, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                        PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0;
    };
    auto charge = [&](std::atomic<uint64_t>& total, uint64_t WarmTimings::* field) {
        const uint64_t now = platform::NowNs();
        total.fetch_add(now - mark, std::memory_order_relaxed);
        if (timings) timings->*field += now - mark;
        mark = now;
    };
    if (state == UnitState::Warm) {
        RecordPrefetchConsumed(unit_index);
        if (word & kMissingBackingBit) {
            void* p = backing_base_ + unit_index * kUnitSize;
            if (sceKernelMapDirectMemory(&p, kUnitSize,
                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                         PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                         PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
                UnlockUnit(unit_index, word);
                return false;
            }
        }
        const bool need_map = !full_unit || (word & kMissingFastmemBit);
        const bool ok = !need_map || map_fastmem();
        if (need_map && fastmem_gva) charge(residency_.map_ns, &WarmTimings::map_ns);
        if (full_unit && ok) std::memcpy(fastmem_base_ + fastmem_gva, full_unit, kUnitSize);
        const uint64_t repaired = word & ~kMissingBackingBit;
        UnlockUnit(unit_index, (ok && fastmem_gva) ? repaired & ~kMissingFastmemBit : repaired);
        return ok;
    }

    const bool packed = state == UnitState::Packed;
    bool reserve_return = false;
    PackedSlot* ps = nullptr;
    if (packed) {
        const size_t slot = word >> kPhysShift;
        if (slot >= kMaxPackedSlots || packed_slots_[slot].state.load(std::memory_order_acquire) != 1u) {
            UnlockUnit(unit_index, word);
            return false;
        }
        ps = packed_slots_ + slot;
    }
    bool needs_zero = false;
    if (state != UnitState::Parked) {
        if (PopStockUnit(&phys)) {
            stock_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (timings) ++timings->fallback_units;
            stock_misses_.fetch_add(1, std::memory_order_relaxed);
            if (!AllocateDirectUnitFallback(&phys)) {
                charge(residency_.alloc_ns, &WarmTimings::alloc_ns);
                UnlockUnit(unit_index, word);
                return false;
            }
            needs_zero = true;
        }
        charge(residency_.alloc_ns, &WarmTimings::alloc_ns);
    }
    auto fail = [&] {
        if (state != UnitState::Parked) FreePhys64K(phys);
        UnlockUnit(unit_index, word);
        return false;
    };

    // Initialize privately. Mapping a half-restored backing page would allow a second
    // CPU access to bypass the unit lock, observe stale bytes or lose a concurrent write.
    if (state != UnitState::Parked && (full_unit || needs_zero || (ps && ps->size))) {
        void* staging = PhysViewPtr(phys);
        const bool temporary = !staging;
        if (temporary) {
            if (sceKernelMapDirectMemory(&staging, kUnitSize, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                         0, phys, kUnitSize) != 0) return fail();
            charge(residency_.map_ns, &WarmTimings::map_ns);
        }
        bool restored = true;
        if (full_unit) {
            std::memcpy(staging, full_unit, kUnitSize);
        } else if (!ps || !ps->size) {
            std::memset(staging, 0, kUnitSize);
        } else if (ps->size == kCleanRoMarker) {
            restored = ReadCleanRo(ps->slab_idx, reinterpret_cast<uintptr_t>(ps->data),
                                   static_cast<uint8_t*>(staging), kUnitSize, false) &&
                       VerifyCleanRoUnit(unit_index, static_cast<const uint8_t*>(staging));
            if (timings) {
                ++timings->swap_units;
                timings->swap_ns += platform::NowNs() - mark;
            }
        } else if (ps->size == kSwapSizeMarker) {
            restored = ReadSwap(ps->slab_idx, 0, static_cast<uint8_t*>(staging), kUnitSize, false);
            if (timings) {
                ++timings->swap_units;
                timings->swap_ns += platform::NowNs() - mark;
            }
        } else if (IsSwapCompSize(ps->size)) {
            const uint32_t off = SwapCompOffset(ps->size);
            const uint32_t clen = SwapCompLen(ps->size);
            FaultDecompScratch* sc = ClaimDecompScratch();
            if (sc == nullptr) {
                restored = false;
            } else {
                const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                const bool read_ok = bounds_ok && ReadSwapCompressed(ps->slab_idx, off, sc->gathered, clen, false);
                if (timings) {
                    ++timings->swap_units;
                    timings->swap_ns += platform::NowNs() - mark;
                }
                const uint64_t decomp_t0 = platform::NowNs();
                restored = read_ok && sc->Restore(ps->idle_reserve, staging, sc->gathered, clen) == kUnitSize;
                sc->busy.store(false, std::memory_order_release);
                const uint64_t decomp_dt = platform::NowNs() - decomp_t0;
                residency_.unpack_ns.fetch_add(decomp_dt, std::memory_order_relaxed);
                if (timings) timings->unpack_ns += decomp_dt;
            }
            if (!restored) residency_.errors.fetch_add(1, std::memory_order_relaxed);
        } else {
            FaultDecompScratch* sc = ClaimDecompScratch();
            if (sc == nullptr) {
                restored = false;
            } else {
                const auto* source = PackedSource(*ps, sc->gathered, sizeof(sc->gathered));
                restored = sc->Restore(ps->idle_reserve, staging, source, ps->size) == kUnitSize;
                sc->busy.store(false, std::memory_order_release);
                charge(residency_.unpack_ns, &WarmTimings::unpack_ns);
            }
            if (!restored) residency_.errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (temporary) sceKernelMunmap(staging, kUnitSize);
        if (!restored) return fail();
        mark = platform::NowNs();
    }

    // A CPU fault only needs fastmem. The private physical view supplies
    // mixed-range reads under the unit lock. Direct access to BackingBase()
    // still faults in the canonical alias on the same physical unit.
    const bool defer_backing = (packed || state == UnitState::Parked || primary_fault) && !full_unit &&
                               fastmem_gva && !IsUnitPinned(unit_index) && PhysViewPtr(phys);
    void* va = backing_base_ + unit_index * kUnitSize;
    if (!defer_backing && sceKernelMapDirectMemory(&va, kUnitSize,
            PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
            PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
            PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) return fail();
    const bool fastmem_ok = map_fastmem();
    if (defer_backing && !fastmem_ok) return fail();
    charge(residency_.map_ns, &WarmTimings::map_ns);
    if (state == UnitState::Parked) {
        if (full_unit && fastmem_ok) std::memcpy(va, full_unit, kUnitSize);
        rewarm_faults_.fetch_add(1, std::memory_order_relaxed);
        ProtectFromSwap(unit_index, now_sec + (full_unit ? 15u : 45u), now_sec);
    } else if (packed) {
        if (full_unit) {
            residency_.overwritten.fetch_add(1, std::memory_order_relaxed);
            if (timings) ++timings->overwritten;
        } else {
            unpack_faults_.fetch_add(1, std::memory_order_relaxed);
            platform::GlobalUnpackFaultCounter().fetch_add(1, std::memory_order_relaxed);
        }
        const uint32_t tr_sec = transition_start_sec_.load(std::memory_order_relaxed);
        const uint32_t ps_size = ps->size;
        const bool ps_idle = ps->idle_reserve;
        const size_t ps_slot_idx = static_cast<size_t>(ps - packed_slots_);
        if (ps_size == 0u) {
        } else if (ps_size == kCleanRoMarker) {
            auto& last = history_[unit_index].last_swap_sec;
            const bool same_scene_prev = (last != 0u && last > tr_sec);
            const bool repeated = same_scene_prev && now_sec <= last + 600u;
            if (same_scene_prev && now_sec <= last + 180u && !full_unit)
                residency_.refaults.fetch_add(1, std::memory_order_relaxed);
            last = now_sec;
            ProtectFromSwap(unit_index,
                            now_sec + (full_unit ? 30u : (repeated ? 360u : 120u)), now_sec);
            if (repeated && clean_ro_ != nullptr) {
                clean_ro_[unit_index].tag_off = 0ull;
                SetUnitCleanRo(unit_index, false);
            }
        } else if (IsAnySwapSize(ps_size)) {
            auto& last = history_[unit_index].last_swap_sec;
            const bool same_scene_prev = (last != 0u && last > tr_sec);
            const bool repeated = same_scene_prev && now_sec <= last + 600u;
            if (same_scene_prev && now_sec <= last + 180u && !full_unit)
                residency_.refaults.fetch_add(1, std::memory_order_relaxed);
            last = now_sec;
            ProtectFromSwap(unit_index,
                            now_sec + (full_unit ? 30u : (repeated ? 360u : 120u)), now_sec);
        } else {
            ProtectFromSwap(unit_index, now_sec + (full_unit ? 30u : 75u), now_sec);
        }
        packed_units_.fetch_sub(1, std::memory_order_relaxed);
        reserve_return = ps_idle && !full_unit;
        if (reserve_return) residency_.reserve_faults.fetch_add(1, std::memory_order_relaxed);
        ReleasePackedSlotRef(ps_slot_idx);
    } else {
        backing_faults_.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t cached_dm_free = UINT64_MAX;
    const bool have_cached_dm = platform::GetCachedDmStats(&cached_dm_free);
    const bool steady_gameplay = steady_rendering_.load(std::memory_order_relaxed);
    const bool above_1g = !have_cached_dm || cached_dm_free >= (1024ull << 20);
    const uint32_t fresh_cd = (steady_gameplay && above_1g) ? 15u : 5u;
    if (steady_gameplay && above_1g && !packed && state != UnitState::Parked && !full_unit) {
        ProtectFromSwap(unit_index, now_sec + 45u, now_sec);
    }
    // The packer owns the slot again as soon as it is retired.
    const uint32_t cooldown = packed ? (full_unit ? 15u : 60u)
                                     : (state == UnitState::Parked ? (full_unit ? 15u : 35u) : fresh_cd);
    if (park_sec_[unit_index] < now_sec + cooldown) park_sec_[unit_index] = now_sec + cooldown;
    const size_t sub = static_cast<size_t>(phys >> kUnitShift);
    if (sub < kMaxDmBlocks * kDmBlockUnits) {
        dm_owner_unit_[sub].store(static_cast<uint32_t>(unit_index), std::memory_order_relaxed);
    }
    const uint64_t new_word = (static_cast<uint64_t>(sub) << kPhysShift) | static_cast<uint64_t>(UnitState::Warm) |
                              (defer_backing ? kMissingBackingBit : 0u) |
                              ((!fastmem_ok || !fastmem_gva) ? kMissingFastmemBit : 0u);
    UnlockUnit(unit_index, new_word);
    if (!full_unit && (state == UnitState::Parked || state == UnitState::Packed)) {
        const auto key = (hint_epoch << 32) | unit_index;
        const auto prev = last_fault_unit_.exchange(key, std::memory_order_relaxed);
        if (unit_index && prev == key - 1) {
            const uint32_t streak = stride_streak_.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (unit_index + 1u < kTotalUnits && (!reserve_return || (streak & 7u) == 1u)) {
                PushSignalSafeStrideHint(unit_index + 1u, reserve_return ? 12u : 4u, reserve_return, hint_epoch);
            }
        } else {
            stride_streak_.store(0u, std::memory_order_relaxed);
            if (reserve_return && (word & kReserveRamBit)) NoteReserveReturn(unit_index, t0, hint_epoch);
        }
    }
    const uint64_t dt = platform::NowNs() - t0;
    total_fault_ns_.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(max_fault_ns_, dt);
    // A staged replacement of a freshly allocated unit was committed to the backing
    // even if the fastmem view failed. A later fastmem fault retries that alias.
    return fastmem_ok || (full_unit && state != UnitState::Parked);
}

size_t GuestMemory::CoolRange(size_t first_unit, size_t count) {
    if (first_unit >= kTotalUnits || !count) return 0;
    count = std::min(count, kTotalUnits - first_unit);
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    const uint32_t now_sec = static_cast<uint32_t>((platform::NowNs() - launch_ns_) / 1'000'000'000ull) + 1u;
    size_t parked = 0;
    for (size_t i = 0; i < count; ) {
        const size_t u = first_unit + i;
        bool lazy = false;
        uint64_t lazy_va = 0;
        size_t lazy_first = 0;
        size_t limit = kTotalUnits;
        for (size_t ri = 0; ri < range_cnt; ++ri) {
            const size_t rf = ranges[ri].first_unit;
            const size_t re = rf + ranges[ri].count;
            if (u >= rf && u < re) {
                lazy = true;
                lazy_va = ranges[ri].va;
                lazy_first = rf;
                limit = re;
                break;
            }
            if (rf > u && rf < limit) limit = rf;
        }
        const size_t capacity = std::min<size_t>(64, std::min(count - i, limit - u));
        uint64_t words[64];
        size_t run = 0;
        pthread_mutex_lock(&park_io_mtx_);
        packer_parking_.store(1u, std::memory_order_seq_cst);
        if (!host_io_active_.load(std::memory_order_seq_cst)) {
            while (run < capacity && TryLockUnit(u + run, words[run])) {
                if (static_cast<UnitState>(words[run] & kStateMask) != UnitState::Warm || IsUnitPinned(u + run)) {
                    UnlockUnit(u + run, words[run]);
                    break;
                }
                ++run;
            }
        }
        auto* view = lazy ? fastmem_base_ + lazy_va + (u - lazy_first) * kUnitSize : nullptr;
        const bool ok = run && ReserveUnitViews(u, run, words, view);
        for (size_t k = 0; k < run; ++k) {
            if (ok) {
                if (park_sec_[u + k] < now_sec) park_sec_[u + k] = now_sec;
                SetUnitIncompressible(u + k, false);
                words[k] = (words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                ++parked;
            }
            UnlockUnit(u + k, words[k]);
        }
        packer_parking_.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&park_io_mtx_);
        i += run ? run : 1;
    }
    return parked;
}

bool GuestMemory::MapFastmemUnit(uint64_t guest_va, size_t unit_index) {
    if (guest_va == 0 || (guest_va & (kUnitSize - 1)) != 0 || guest_va > kFastmemSize - kUnitSize) {
        return false;
    }
    return EnsureWarm(unit_index, guest_va);
}

bool GuestMemory::PinAndAliasUnit(size_t unit_index, uint64_t src_gva, uint64_t dst_gva) {
    if (unit_index >= kTotalUnits || src_gva == 0 || dst_gva == 0 ||
        (src_gva & (kUnitSize - 1)) != 0 || (dst_gva & (kUnitSize - 1)) != 0 ||
        src_gva > kFastmemSize - kUnitSize || dst_gva > kFastmemSize - kUnitSize) {
        return false;
    }
    // Pin first under LockUnit so no background park, pack, or DM block compaction can move or release
    // this unit between warming src_gva and mapping dst_gva.
    PinUnit(unit_index);
    if (!EnsureWarm(unit_index, src_gva) || !EnsureWarm(unit_index, dst_gva)) {
        UnpinUnit(unit_index);
        return false;
    }
    return true;
}

bool GuestMemory::ReserveFastmemRange(uint64_t guest_va, size_t size) {
    if (!fastmem_base_ || size == 0 || (guest_va & (kUnitSize - 1)) != 0 ||
        (size & (kUnitSize - 1)) != 0 || size > kFastmemSize || guest_va > kFastmemSize - size) {
        return false;
    }
    void* fva = fastmem_base_ + guest_va;
    return sceKernelReserveVirtualRange(&fva, size, PS5_KERNEL_MAP_FIXED, kUnitSize) == 0;
}

bool GuestMemory::EnsureFastmemRangeResident(uint64_t guest_va, size_t size) {
    if (size == 0) return true;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    if (end_va < guest_va) return true;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        if (end_va <= lva || guest_va >= lva + lsz) continue;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lva + lsz) ? end_va : (lva + lsz);
        const size_t first_rel = static_cast<size_t>((clip_lo - lva) >> kUnitShift);
        const size_t last_rel = static_cast<size_t>((clip_hi - 1 - lva) >> kUnitShift);
        for (size_t rel = first_rel; rel <= last_rel; ++rel) {
            const size_t u = lfirst + rel;
            if (u >= kTotalUnits) return false;
            const uint64_t w = unit_table_[u].load(std::memory_order_acquire);
            if ((w & kMissingFastmemBit) || static_cast<UnitState>(w & kStateMask) != UnitState::Warm) {
                if (w == 0 && rel < last_rel &&
                    TryWarmStockRun(u, lva + rel * kUnitSize, last_rel - rel + 1, nullptr)) continue;
                if (!EnsureWarm(u, lva + rel * kUnitSize)) return false;
            } else if ((w & kPrefetchedBit) && RecordPrefetchConsumed(u)) {
                ContinueReserveStride(u);
            }
        }
    }
    return true;
}

bool GuestMemory::HasPackedOverwrite(uint64_t guest_va, size_t size) const {
    if (!unit_table_ || size < kUnitSize) return false;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        const uint64_t lend = lva + lsz;
        if (end_va <= lva || guest_va >= lend) continue;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lend) ? end_va : lend;
        const size_t begin = lfirst + ((clip_lo - lva + kUnitSize - 1) >> kUnitShift);
        const size_t end = lfirst + ((clip_hi - lva) >> kUnitShift);
        if (end <= begin || end > kTotalUnits) continue;
        for (size_t u = begin; u < end; ++u) {
            const uint64_t w = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(w & kStateMask) == UnitState::Packed) return true;
        }
    }
    return false;
}

bool GuestMemory::PrivateIoSource(const uint8_t* src, size_t actual_size) const {
    const uintptr_t p = reinterpret_cast<uintptr_t>(src);
    auto overlaps = [&](const uint8_t* start, size_t bytes) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(start);
        return p < addr + bytes && p + actual_size > addr;
    };
    return src && p <= UINTPTR_MAX - actual_size && !overlaps(fastmem_base_, kFastmemSize) &&
           !overlaps(backing_base_, kGuestDramSize) &&
           !(dm_phys_view_base_ && overlaps(dm_phys_view_base_, kDmViewBytes));
}

size_t GuestMemory::WriteStagedHostIo(uint64_t guest_va, const uint8_t* src, size_t actual_size,
                                      WarmTimings* timings) {
    if (!actual_size || actual_size > kFastmemSize || guest_va > kFastmemSize - actual_size ||
        !PrivateIoSource(src, actual_size)) return 0;
    size_t done = 0;
    while (done < actual_size) {
        const uint64_t addr = guest_va + done;
        const size_t off = static_cast<size_t>(addr & (kUnitSize - 1));
        const size_t n = std::min(kUnitSize - off, actual_size - done);
        LazyRangeSnap lr{};
        const bool in_lazy = FindLazyRangeForVa(addr, n, &lr);
        if (in_lazy && n == kUnitSize) {
            const size_t uid = lr.first_unit + static_cast<size_t>((addr - lr.va) >> kUnitShift);
            if (uid >= kTotalUnits) break;
            const uint64_t start = platform::NowNs();
            const bool ok = WarmUnit(uid, addr, timings, src + done);
            residency_.pin_ns.fetch_add(platform::NowNs() - start, std::memory_order_relaxed);
            residency_.pins.fetch_add(1, std::memory_order_relaxed);
            if (!ok) break;
        } else {
            HostIoPin pin{};
            const bool ok = BeginHostIoRange(addr, n, &pin);
            if (timings) {
                timings->lock_ns += pin.timings.lock_ns;
                timings->alloc_ns += pin.timings.alloc_ns;
                timings->map_ns += pin.timings.map_ns;
                timings->swap_ns += pin.timings.swap_ns;
                timings->unpack_ns += pin.timings.unpack_ns;
                timings->swap_units += pin.timings.swap_units;
                timings->fallback_units += pin.timings.fallback_units;
            }
            if (!ok) break;
            std::memcpy(fastmem_base_ + addr, src + done, n);
            EndHostIoRange(pin);
        }
        done += n;
    }
    return done;
}

bool GuestMemory::BeginHostIoRange(uint64_t guest_va, size_t size, HostIoPin* out_pin) {
    if (out_pin == nullptr) return false;
    *out_pin = {};
    if (size == 0) return true;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    if (end_va < guest_va) return true;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    const uint64_t io_now_ns = platform::NowNs();
    const uint32_t io_now_sec = static_cast<uint32_t>(
        (io_now_ns > launch_ns_ ? (io_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    bool matched_any = false;
    auto finish = [&](bool ok) {
        if (matched_any) {
            residency_.pins.fetch_add(1, std::memory_order_relaxed);
            residency_.pin_ns.fetch_add(platform::NowNs() - io_now_ns, std::memory_order_relaxed);
        }
        return ok;
    };
    auto rollback = [&]() {
        EndHostIoRange(*out_pin);
        *out_pin = {};
    };
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        if (end_va <= lva || guest_va >= lva + lsz) continue;
        matched_any = true;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lva + lsz) ? end_va : (lva + lsz);
        const size_t first_rel = static_cast<size_t>((clip_lo - lva) >> kUnitShift);
        const size_t last_rel = static_cast<size_t>((clip_hi - 1 - lva) >> kUnitShift);
        size_t pinned = 0;
        for (size_t rel = first_rel; rel <= last_rel; ++rel) {
            const size_t u = lfirst + rel;
            if (u >= kTotalUnits) {
                for (size_t j = 0; j < pinned; ++j) UnpinUnit(lfirst + first_rel + j);
                rollback();
                return finish(false);
            }
            uint64_t w = 0;
            if (pin_count_ != nullptr) {
                const uint64_t start = platform::NowNs();
                w = LockUnit(u);
                const uint64_t wait = platform::NowNs() - start;
                out_pin->timings.lock_ns += wait;
                residency_.lock_ns.fetch_add(wait, std::memory_order_relaxed);
                NoteHostIo(u, io_now_sec);
                const uint16_t cur = pin_count_[u].load(std::memory_order_relaxed);
                if (cur < UINT16_MAX) {
                    pin_count_[u].store(static_cast<uint16_t>(cur + 1u), std::memory_order_release);
                }
                UnlockUnit(u, w);
                ++pinned;
            } else {
                w = unit_table_[u].load(std::memory_order_acquire);
            }
            if ((w & kMissingFastmemBit) || static_cast<UnitState>(w & kStateMask) != UnitState::Warm) {
                if (w == 0 && rel < last_rel &&
                    TryWarmStockRun(u, lva + rel * kUnitSize, last_rel - rel + 1, &out_pin->timings)) continue;
                if (!EnsureWarm(u, lva + rel * kUnitSize, &out_pin->timings)) {
                    for (size_t j = 0; j < pinned; ++j) UnpinUnit(lfirst + first_rel + j);
                    rollback();
                    return finish(false);
                }
            }
        }
        if (pinned > 0) {
            const HostIoPin::Span sp{lfirst + first_rel, pinned};
            if (out_pin->span_count == 0 && out_pin->overflow_spans.empty()) {
                out_pin->first_unit = sp.first_unit;
            }
            if (out_pin->span_count < HostIoPin::kInlineSpans) {
                out_pin->spans[out_pin->span_count++] = sp;
            } else {
                out_pin->overflow_spans.push_back(sp);
            }
            out_pin->count += pinned;
        }
    }
    return finish(true);
}

void GuestMemory::EndHostIoRange(const HostIoPin& pin) {
    for (size_t s = 0; s < pin.span_count; ++s) {
        for (size_t j = 0; j < pin.spans[s].count; ++j) {
            UnpinUnit(pin.spans[s].first_unit + j);
        }
    }
    for (const auto& sp : pin.overflow_spans) {
        for (size_t j = 0; j < sp.count; ++j) {
            UnpinUnit(sp.first_unit + j);
        }
    }
}


const uint8_t* GuestMemory::ReadFastmemNoUnpack(const uint8_t* fastmem_ptr, size_t len,
                                                uint8_t* dst_buf, size_t dst_cap,
                                                platform::GuestParallelForFn pfor, void* pctx) {
    if (fastmem_ptr == nullptr || dst_buf == nullptr || len == 0u || len > dst_cap ||
        fastmem_base_ == nullptr || unit_table_ == nullptr) {
        return fastmem_ptr;
    }
    const uintptr_t paddr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    const uintptr_t fbase = reinterpret_cast<uintptr_t>(fastmem_base_);
    if (paddr < fbase || paddr >= fbase + kFastmemSize) return fastmem_ptr;
    const uint64_t gva = static_cast<uint64_t>(paddr - fbase);
    if (len > kFastmemSize || gva > kFastmemSize - len) return fastmem_ptr;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr)) {
        // Multi-range or eager+lazy boundary read: check if any lazy range overlaps [gva, gva + len).
        const uint64_t end_va = gva + len;
        const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
        bool any_overlap = false;
        bool all_warm = true;
        for (size_t ri = 0; ri < hi; ++ri) {
            const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
            if (lsz == 0ull) continue;
            const uint64_t rlo = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
            const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
            const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
            if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
            const uint64_t rhi = rlo + lsz;
            if (end_va <= rlo || gva >= rhi) continue;
            any_overlap = true;
            const uint64_t clo = (gva > rlo) ? gva : rlo;
            const uint64_t chi = (end_va < rhi) ? end_va : rhi;
            const size_t u0 = lfirst + static_cast<size_t>((clo - rlo) >> kUnitShift);
            const size_t u1 = lfirst + static_cast<size_t>(((chi - 1ull) - rlo) >> kUnitShift);
            if (u1 >= kTotalUnits) return fastmem_ptr;
            for (size_t u = u0; u <= u1; ++u) {
                if (static_cast<UnitState>(unit_table_[u].load(std::memory_order_acquire) & kStateMask) !=
                    UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
        }
        if (!any_overlap || all_warm) return fastmem_ptr;
        // Assemble from lazy subranges (via single-range no-unpack path) and eager gaps.
        size_t pos = 0;
        while (pos < len) {
            const uint64_t cur = gva + pos;
            LazyRangeSnap sub{};
            if (FindLazyRangeForVa(cur, 1u, &sub)) {
                const uint64_t sub_end = std::min<uint64_t>(end_va, sub.va + sub.size);
                const size_t take = static_cast<size_t>(sub_end - cur);
                const uint8_t* src = ReadFastmemNoUnpack(fastmem_base_ + cur, take, dst_buf + pos, take, pfor, pctx);
                if (src != dst_buf + pos) {
                    std::memcpy(dst_buf + pos, src, take);
                }
                pos += take;
            } else {
                uint64_t next_lo = end_va;
                for (size_t ri = 0; ri < hi; ++ri) {
                    const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
                    if (lsz == 0ull) continue;
                    const uint64_t rlo = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
                    if (rlo > cur && rlo < next_lo) {
                        next_lo = rlo;
                    }
                }
                const size_t take = static_cast<size_t>(next_lo - cur);
                std::memcpy(dst_buf + pos, fastmem_base_ + cur, take);
                pos += take;
            }
        }
        return dst_buf;
    }
    const uint64_t lva = lr.va;
    const size_t lfirst = lr.first_unit;
    const size_t u0 = lfirst + static_cast<size_t>((gva - lva) >> kUnitShift);
    const size_t u1 = lfirst + static_cast<size_t>(((gva + len - 1ull) - lva) >> kUnitShift);
    if (u1 >= kTotalUnits) return fastmem_ptr;

    const uint64_t start = platform::NowNs();
    const uint32_t sec = static_cast<uint32_t>((start > launch_ns_ ? start - launch_ns_ : 0u) /
                                               1'000'000'000ull) + 1u;
    bool all_warm = true;
    for (size_t u = u0; u <= u1; ++u) {
        const uint32_t prev = history_[u].source_sec.exchange(sec, std::memory_order_relaxed);
        // Distinguish a one-shot upload from a source being reconstructed again.
        // A later cold hint may still permit RAM compression, but not an immediate spill.
        ProtectFromSwap(u, sec + (prev && prev + 30u >= sec ? 60u : 5u), sec);
        if (static_cast<UnitState>(unit_table_[u].load(std::memory_order_acquire) & kStateMask) != UnitState::Warm)
            all_warm = false;
        else
            RecordPrefetchConsumed(u);
    }
    if (all_warm) {
        return fastmem_ptr;
    }

    struct ReadRangeCtx {
        GuestMemory* self;
        uint64_t gva;
        size_t len;
        size_t u0;
        uint64_t lva;
        size_t lfirst;
        uint8_t* dst_buf;
        std::atomic<bool> failed{false};
    } rctx{this, gva, len, u0, lva, lfirst, dst_buf};

    auto process_slice = [](uint32_t begin, uint32_t end, uint32_t /*wid*/, void* raw) {
        auto* c = static_cast<ReadRangeCtx*>(raw);
        GuestMemory* self = c->self;
        const uint64_t lva_c = c->lva;
        const size_t lfirst_c = c->lfirst;
        uint8_t tmp64k[kUnitSize];
        for (uint32_t idx = begin; idx < end; ++idx) {
            const size_t u = c->u0 + idx;
            const uint64_t unit_gva = lva_c + (u - lfirst_c) * kUnitSize;
            const uint64_t seg_lo = (c->gva > unit_gva) ? c->gva : unit_gva;
            const uint64_t seg_hi = ((c->gva + c->len) < (unit_gva + kUnitSize))
                                        ? (c->gva + c->len)
                                        : (unit_gva + kUnitSize);
            if (seg_hi <= seg_lo) continue;
            const size_t chunk_off = static_cast<size_t>(seg_lo - unit_gva);
            const size_t chunk_len = static_cast<size_t>(seg_hi - seg_lo);
            uint8_t* dst_cur = c->dst_buf + static_cast<size_t>(seg_lo - c->gva);

            const uint64_t lock_start = platform::NowNs();
            const uint64_t w = self->LockUnit(u);
            self->residency_.lazy_lock_ns.fetch_add(platform::NowNs() - lock_start, std::memory_order_relaxed);
            const auto st = static_cast<UnitState>(w & kStateMask);
            if (st == UnitState::Warm && !(w & kMissingBackingBit)) {
                std::memcpy(dst_cur, self->backing_base_ + u * kUnitSize + chunk_off, chunk_len);
                self->UnlockUnit(u, w);
            } else if (st == UnitState::Unbacked) {
                std::memset(dst_cur, 0, chunk_len);
                self->UnlockUnit(u, w);
            } else if (st == UnitState::Parked || st == UnitState::Warm) {
                const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
                if (const uint8_t* pview = self->PhysViewPtr(phys)) {
                    std::memcpy(dst_cur, pview + chunk_off, chunk_len);
                    self->UnlockUnit(u, w);
                } else if (self->read_staging_ != nullptr) {
                    pthread_mutex_lock(&self->read_staging_mtx_);
                    void* rva = self->read_staging_;
                    if (sceKernelMapDirectMemory(&rva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0) {
                        std::memcpy(dst_cur, self->read_staging_ + chunk_off, chunk_len);
                        void* uva = self->read_staging_;
                        sceKernelReserveVirtualRange(&uva, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                    } else {
                        c->failed.store(true, std::memory_order_relaxed);
                    }
                    pthread_mutex_unlock(&self->read_staging_mtx_);
                    self->UnlockUnit(u, w);
                } else {
                    self->UnlockUnit(u, w);
                    std::memcpy(dst_cur, self->fastmem_base_ + seg_lo, chunk_len);
                }
            } else { // UnitState::Packed — decompress directly without allocating DM or remapping!
                const uint32_t slot = static_cast<uint32_t>(w >> kPhysShift);
                if (slot < kMaxPackedSlots) {
                    const auto& ps = self->packed_slots_[slot];
                    const uint32_t csz = ps.size;
                    if (csz == 0u) {
                        std::memset(dst_cur, 0, chunk_len);
                    } else if (csz == kCleanRoMarker) {
                        if (!self->ReadCleanRo(ps.slab_idx, reinterpret_cast<uintptr_t>(ps.data) + chunk_off,
                                               dst_cur, chunk_len, true) ||
                            (chunk_off == 0u && chunk_len == kUnitSize && !self->VerifyCleanRoUnit(u, dst_cur)))
                            c->failed.store(true, std::memory_order_relaxed);
                    } else if (csz == kSwapSizeMarker) {
                        if (!self->ReadSwap(ps.slab_idx, chunk_off, dst_cur, chunk_len, true))
                            c->failed.store(true, std::memory_order_relaxed);
                    } else if (IsSwapCompSize(csz)) {
                        const uint32_t off = SwapCompOffset(csz);
                        const uint32_t clen = SwapCompLen(csz);
                        uint8_t* decomp_dst = (chunk_off == 0u && chunk_len == kUnitSize) ? dst_cur : tmp64k;
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                            const bool read_ok = bounds_ok && self->ReadSwapCompressed(ps.slab_idx, off, sc->gathered, clen, true);
                            const uint64_t decomp_start = platform::NowNs();
                            drc = read_ok ? sc->Restore(ps.idle_reserve, decomp_dst, sc->gathered, clen) : 0;
                            sc->busy.store(false, std::memory_order_release);
                            self->residency_.lazy_unpack_ns.fetch_add(platform::NowNs() - decomp_start,
                                                                       std::memory_order_relaxed);
                        }
                        if (drc != kUnitSize) {
                            self->residency_.errors.fetch_add(1, std::memory_order_relaxed);
                            c->failed.store(true, std::memory_order_relaxed);
                        } else if (decomp_dst != dst_cur) {
                            std::memcpy(dst_cur, tmp64k + chunk_off, chunk_len);
                        }
                    } else {
                        uint8_t* decomp_dst = (chunk_off == 0u && chunk_len == kUnitSize) ? dst_cur : tmp64k;
                        const uint64_t decomp_start = platform::NowNs();
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const auto* source = self->PackedSource(ps, sc->gathered, sizeof(sc->gathered));
                            drc = sc->Restore(ps.idle_reserve, decomp_dst, source, csz);
                            sc->busy.store(false, std::memory_order_release);
                            self->residency_.lazy_unpack_ns.fetch_add(platform::NowNs() - decomp_start,
                                                                       std::memory_order_relaxed);
                        }
                        if (drc != kUnitSize) {
                            self->residency_.errors.fetch_add(1, std::memory_order_relaxed);
                            c->failed.store(true, std::memory_order_relaxed);
                        } else if (decomp_dst != dst_cur) {
                            std::memcpy(dst_cur, tmp64k + chunk_off, chunk_len);
                        }
                    }
                } else {
                    c->failed.store(true, std::memory_order_relaxed);
                }
                self->UnlockUnit(u, w);
            }
        }
    };

    const uint32_t n_units = static_cast<uint32_t>(u1 - u0 + 1u);
    if (pfor != nullptr && n_units >= 16u) {
        pfor(n_units, process_slice, &rctx, pctx);
    } else {
        process_slice(0u, n_units, 0u, &rctx);
    }
    residency_.lazy_ns.fetch_add(platform::NowNs() - start, std::memory_order_relaxed);
    // A direct guest read takes the normal fault path. Never expose partial,
    // stale or fabricated data on a short read or invalid compressed payload.
    if (rctx.failed.load(std::memory_order_relaxed)) return fastmem_ptr;
    return dst_buf;
}

bool GuestMemory::ReadFastmemSnapshotNoUnpack(const uint8_t* fastmem_ptr, size_t len,
                                              uint8_t* dst_buf, size_t dst_cap) {
    if (len == 0u) return true;
    if (dst_buf == nullptr || len > dst_cap) return false;
    if (fastmem_ptr == nullptr || fastmem_base_ == nullptr) {
        std::memset(dst_buf, 0, len);
        return false;
    }
    const uintptr_t paddr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    const uintptr_t fbase = reinterpret_cast<uintptr_t>(fastmem_base_);
    if (paddr < fbase || paddr >= fbase + kFastmemSize) {
        std::memset(dst_buf, 0, len);
        return false;
    }
    const uint64_t gva = static_cast<uint64_t>(paddr - fbase);
    if (len > kFastmemSize || gva > kFastmemSize - len) {
        std::memset(dst_buf, 0, len);
        return false;
    }
    const uint64_t end_va = gva + len;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    bool all_ok = true;
    uint8_t tmp64k[kUnitSize];
    size_t pos = 0u;
    while (pos < len) {
        const uint64_t cur = gva + pos;
        LazyRangeSnap sub{};
        if (unit_table_ != nullptr && FindLazyRangeForVa(cur, 1u, &sub)) {
            const size_t u = sub.first_unit + static_cast<size_t>((cur - sub.va) >> kUnitShift);
            const size_t chunk_off = static_cast<size_t>(cur & (kUnitSize - 1u));
            const size_t take = std::min<size_t>(len - pos, kUnitSize - chunk_off);
            uint8_t* dst_cur = dst_buf + pos;
            if (u >= kTotalUnits) {
                std::memset(dst_cur, 0, take);
                all_ok = false;
                pos += take;
                continue;
            }
            const uint64_t w = LockUnit(u);
            const auto st = static_cast<UnitState>(w & kStateMask);
            if (st == UnitState::Warm && !(w & kMissingBackingBit) && backing_base_ != nullptr) {
                std::memcpy(dst_cur, backing_base_ + u * kUnitSize + chunk_off, take);
            } else if (st == UnitState::Unbacked) {
                std::memset(dst_cur, 0, take);
            } else if (st == UnitState::Parked || st == UnitState::Warm) {
                const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
                if (const uint8_t* pview = PhysViewPtr(phys)) {
                    std::memcpy(dst_cur, pview + chunk_off, take);
                } else if (read_staging_ != nullptr) {
                    pthread_mutex_lock(&read_staging_mtx_);
                    void* rva = read_staging_;
                    if (sceKernelMapDirectMemory(&rva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0) {
                        std::memcpy(dst_cur, read_staging_ + chunk_off, take);
                        void* uva = read_staging_;
                        sceKernelReserveVirtualRange(&uva, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                    } else {
                        std::memset(dst_cur, 0, take);
                        all_ok = false;
                    }
                    pthread_mutex_unlock(&read_staging_mtx_);
                } else if (CanReadHostRange(fastmem_base_ + cur, take)) {
                    std::memcpy(dst_cur, fastmem_base_ + cur, take);
                } else {
                    std::memset(dst_cur, 0, take);
                    all_ok = false;
                }
            } else { // UnitState::Packed
                const uint32_t slot = static_cast<uint32_t>(w >> kPhysShift);
                bool ok_unit = false;
                if (slot < kMaxPackedSlots) {
                    const auto& ps = packed_slots_[slot];
                    const uint32_t csz = ps.size;
                    if (csz == 0u) {
                        std::memset(dst_cur, 0, take);
                        ok_unit = true;
                    } else if (csz == kCleanRoMarker) {
                        ok_unit = ReadCleanRo(ps.slab_idx, reinterpret_cast<uintptr_t>(ps.data) + chunk_off,
                                              dst_cur, take, true) &&
                                  !(chunk_off == 0u && take == kUnitSize && !VerifyCleanRoUnit(u, dst_cur));
                    } else if (csz == kSwapSizeMarker) {
                        ok_unit = ReadSwap(ps.slab_idx, chunk_off, dst_cur, take, true);
                    } else if (IsSwapCompSize(csz)) {
                        const uint32_t off = SwapCompOffset(csz);
                        const uint32_t clen = SwapCompLen(csz);
                        uint8_t* decomp_dst = (chunk_off == 0u && take == kUnitSize) ? dst_cur : tmp64k;
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                            const bool read_ok = bounds_ok && ReadSwapCompressed(ps.slab_idx, off, sc->gathered, clen, true);
                            drc = read_ok ? sc->Restore(ps.idle_reserve, decomp_dst, sc->gathered, clen) : 0;
                            sc->busy.store(false, std::memory_order_release);
                        }
                        if (drc == kUnitSize) {
                            if (decomp_dst != dst_cur) std::memcpy(dst_cur, tmp64k + chunk_off, take);
                            ok_unit = true;
                        }
                    } else {
                        uint8_t* decomp_dst = (chunk_off == 0u && take == kUnitSize) ? dst_cur : tmp64k;
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const auto* source = PackedSource(ps, sc->gathered, sizeof(sc->gathered));
                            drc = sc->Restore(ps.idle_reserve, decomp_dst, source, csz);
                            sc->busy.store(false, std::memory_order_release);
                        }
                        if (drc == kUnitSize) {
                            if (decomp_dst != dst_cur) std::memcpy(dst_cur, tmp64k + chunk_off, take);
                            ok_unit = true;
                        }
                    }
                }
                if (!ok_unit) {
                    std::memset(dst_cur, 0, take);
                    all_ok = false;
                }
            }
            UnlockUnit(u, w);
            pos += take;
            continue;
        }
        // Non-lazy span (eager mapping such as guest ELF/stack/TLS, or an unmapped/PROT_NONE hole).
        uint64_t next_lo = end_va;
        for (size_t ri = 0; ri < hi; ++ri) {
            const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
            if (lsz == 0ull) continue;
            const uint64_t rlo = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
            if (rlo > cur && rlo < next_lo) next_lo = rlo;
        }
        size_t span_rem = static_cast<size_t>(next_lo - cur);
        while (span_rem > 0u) {
            const uintptr_t cur_ptr = reinterpret_cast<uintptr_t>(fastmem_base_ + gva + pos);
            void* seg_start = nullptr;
            void* seg_end = nullptr;
            uint32_t prot = 0u;
            const int32_t qrc = sceKernelQueryMemoryProtection(
                reinterpret_cast<void*>(cur_ptr), &seg_start, &seg_end, &prot);
            if (qrc == 0 && (prot & PS5_KERNEL_PROT_CPU_READ) != 0u &&
                reinterpret_cast<uintptr_t>(seg_end) > cur_ptr) {
                const size_t seg_avail = static_cast<size_t>(reinterpret_cast<uintptr_t>(seg_end) - cur_ptr);
                const size_t n = std::min<size_t>(span_rem, seg_avail);
                std::memcpy(dst_buf + pos, fastmem_base_ + gva + pos, n);
                pos += n;
                span_rem -= n;
            } else {
                size_t skip_n = std::min<size_t>(span_rem, 4096u - static_cast<size_t>(cur_ptr & 4095u));
                if (qrc == 0 && reinterpret_cast<uintptr_t>(seg_end) > cur_ptr) {
                    const size_t seg_avail = static_cast<size_t>(reinterpret_cast<uintptr_t>(seg_end) - cur_ptr);
                    skip_n = std::min<size_t>(span_rem, seg_avail);
                }
                std::memset(dst_buf + pos, 0, skip_n);
                all_ok = false;
                pos += skip_n;
                span_rem -= skip_n;
            }
        }
    }
    return all_ok;
}

bool GuestMemory::HandleFault(void* fault_addr) {
    auto restore = [&](size_t u, uint64_t gva, bool primary_fault) {
        const uint64_t start = platform::NowNs();
        const bool ok = WarmUnit(u, gva, nullptr, nullptr, primary_fault);
        const uint64_t dt = platform::NowNs() - start;
        residency_.faults.fetch_add(1, std::memory_order_relaxed);
        residency_.fault_ns.fetch_add(dt, std::memory_order_relaxed);
        UpdateMax(residency_.max_fault_ns, dt);
        return ok;
    };
    const auto addr = reinterpret_cast<uintptr_t>(fault_addr);
    const auto base = reinterpret_cast<uintptr_t>(backing_base_);
    if (addr >= base && addr < base + kGuestDramSize) {
        const size_t unit_index = static_cast<size_t>((addr - base) >> kUnitShift);
        return restore(unit_index, 0, false);
    }
    const auto fbase = reinterpret_cast<uintptr_t>(fastmem_base_);
    if (addr >= fbase && addr < fbase + kFastmemSize) {
        const uint64_t gva = static_cast<uint64_t>(addr - fbase);
        LazyRangeSnap lr{};
        if (FindLazyRangeForVa(gva, 1u, &lr)) {
            const size_t rel_unit = static_cast<size_t>((gva - lr.va) >> kUnitShift);
            const size_t unit_index = lr.first_unit + rel_unit;
            if (unit_index < kTotalUnits) {
                return restore(unit_index, lr.va + rel_unit * kUnitSize, lr.slot == 0);
            }
        }
    }
    return false;
}


} // namespace mariachii::memory
