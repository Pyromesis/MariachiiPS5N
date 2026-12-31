// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/mcrash.h"

#ifndef MARIACHII_PUBLIC_BUILD

#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#ifdef MARIACHII_TESTER_BUILD
#include "platform/tester_client.h"
#endif

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
#include <dlfcn.h>
#include <ps5platform/kernel.h>
#include <ps5platform/libc.h>
#include <ps5platform/memory.h>
extern "C" int sceKernelUsleep(uint32_t microseconds);
extern "C" int sceKernelDebugOutText(int channel, const char* text);
#else
#include <sys/types.h>
#endif

#ifndef MARIACHII_GIT_REV
#define MARIACHII_GIT_REV "dev"
#endif

extern "C" __attribute__((used, noinline)) void mariachii_mcrash_host_anchor() {
    __asm__ volatile("" ::: "memory");
}

namespace mariachii::platform::mcrash {

namespace {

constexpr uint32_t kSvcMask = kSvcIpcRingSize - 1u;
constexpr uint32_t kNotableMask = kNotableIpcRingSize - 1u;
constexpr uint32_t kPcMask = kJitPcRingSize - 1u;

static_assert((kSvcIpcRingSize & kSvcMask) == 0u);
static_assert((kNotableIpcRingSize & kNotableMask) == 0u);
static_assert((kJitPcRingSize & kPcMask) == 0u);

struct alignas(64) CorePcRingSlot {
    std::atomic<uint32_t> write_idx{0u};
    uint32_t pad0 = 0u;
    uint64_t pcs[kJitPcRingSize]{};
};

struct McrashRuntime {
    std::atomic<uint32_t> armed{0u};
    std::atomic<uint32_t> written_guard{0u};
    std::atomic<uint64_t> program_id{0ull};
    std::atomic<uint64_t> present_count{0ull};
    std::atomic<uint32_t> dm_free_mib{0u};
    std::atomic<uint32_t> dm_largest_mib{0u};
    std::atomic<uint32_t> sim_dm_ballast_mib{0u};
    std::atomic<uint32_t> sim_gpu_scale_pct{100u};
    std::atomic<const uint8_t*> fastmem_base{nullptr};
    std::atomic<size_t> fastmem_size{0u};

    char output_path[256]{};
#ifdef MARIACHII_TESTER_BUILD
    char pending_dir[256]{};
#endif
    char build_tag[24]{};

    std::atomic<uint32_t> module_count{0u};
    McrashModuleEntry modules[kMaxModules]{};

    // Lockless SVC + IPC ring (256 entries).
    alignas(64) std::atomic<uint64_t> svc_seq{0ull};
    McrashSvcIpcEntry svc_ring[kSvcIpcRingSize]{};

    // Lockless sticky notable (stub/failed) IPC ring (64 entries).
    alignas(64) std::atomic<uint64_t> notable_seq{0ull};
    std::atomic<uint64_t> last_notable_key{0ull};
    McrashSvcIpcEntry notable_ring[kNotableIpcRingSize]{};

    // Lockless per-core recent JIT PC rings (8 cores x 64 PCs).
    CorePcRingSlot core_rings[kMaxCores]{};

    // Host image/PRX bounds captured once in BeginSession() (never allocated or dladdr'd in signal handler).
    uint64_t host_image_base{0ull};
    uint64_t host_image_end{0ull};
    uint64_t host_text_start{0ull};
    uint64_t host_text_end{0ull};
    uint64_t host_anchor_va{0ull};
    std::atomic<uint32_t> host_module_count{0u};
    McrashHostModule host_modules[kMaxHostModules]{};

#ifdef MARIACHII_HOST_BUILD
    int probe_pipe[2]{-1, -1};
#endif
};

McrashRuntime g_rt{};

// Preallocated static staging buffer so CaptureSignalFault uses minimal signal-stack space
// and ZERO dynamic memory allocations (protected by g_rt.written_guard CAS!).
constexpr size_t kStagingCap = 128u * 1024u;
alignas(16) uint8_t g_staging[kStagingCap]{};

void CopyStrFixed(char* dst, size_t dst_cap, const char* src) {
    if (dst_cap == 0u) return;
    if (src == nullptr) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0u;
    while (i + 1u < dst_cap && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    while (i < dst_cap) {
        dst[i++] = '\0';
    }
}

constexpr uint32_t GuestFlagsFromJit(uint32_t native) {
    return (((native & 0xc101u) * 0x10210000u) & 0xf0000000u) ^ 0x20000000u;
}

#ifdef MARIACHII_HOST_BUILD
void EnsureProbePipe() {
    if (g_rt.probe_pipe[0] >= 0 && g_rt.probe_pipe[1] >= 0) return;
    int fds[2]{-1, -1};
    if (::pipe(fds) == 0) {
        for (int i = 0; i < 2; ++i) {
            const int fl = ::fcntl(fds[i], F_GETFL, 0);
            if (fl >= 0) ::fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
            const int fdfl = ::fcntl(fds[i], F_GETFD, 0);
            if (fdfl >= 0) ::fcntl(fds[i], F_SETFD, fdfl | FD_CLOEXEC);
        }
        g_rt.probe_pipe[0] = fds[0];
        g_rt.probe_pipe[1] = fds[1];
    }
}
#endif

// Async-signal-safe readability probe (never double-faults on PROT_NONE or unmapped pages).
bool CanReadHostRangeSafe(const void* ptr, size_t len) {
    if (ptr == nullptr || len == 0u) return false;
    uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end_req = cur + len;
    if (end_req < cur) return false;
#ifndef MARIACHII_HOST_BUILD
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
        if (se <= cur) return false;
        cur = se;
    }
    return true;
#else
    if (g_rt.probe_pipe[0] < 0 || g_rt.probe_pipe[1] < 0) return false;
    while (cur < end_req) {
        const size_t step = (end_req - cur) < 4096u ? (end_req - cur) : 4096u;
        ssize_t w = -1;
        do {
            w = ::write(g_rt.probe_pipe[1], reinterpret_cast<const void*>(cur), 1u);
        } while (w < 0 && errno == EINTR);
        if (w != 1) {
            return false;
        }
        uint8_t sink = 0;
        ssize_t r = -1;
        do {
            r = ::read(g_rt.probe_pipe[0], &sink, 1u);
        } while (r < 0 && errno == EINTR);
        // Advance to next 4 KiB page boundary or end_req.
        const uintptr_t next_page = (cur + 4096u) & ~static_cast<uintptr_t>(4095u);
        if (next_page <= cur || next_page >= end_req) {
            // Also verify final byte when spanning page end within step.
            if (end_req - 1u > cur && ((end_req - 1u) >> 12) != (cur >> 12)) {
                do {
                    w = ::write(g_rt.probe_pipe[1], reinterpret_cast<const void*>(end_req - 1u), 1u);
                } while (w < 0 && errno == EINTR);
                if (w != 1) return false;
                do {
                    r = ::read(g_rt.probe_pipe[0], &sink, 1u);
                } while (r < 0 && errno == EINTR);
            }
            break;
        }
        cur = next_page;
        (void)step;
    }
    return true;
#endif
}

bool CanReadGuestRange(const uint8_t* fbase, size_t fsize, uint64_t gva, size_t len) {
    if (fbase == nullptr || len == 0u || fsize == 0u) return false;
    if (gva >= fsize || len > fsize - gva) return false;
    return CanReadHostRangeSafe(fbase + gva, len);
}

struct StageWriter {
    uint8_t* buf = nullptr;
    size_t cap = 0;
    size_t pos = 0;
    bool overflow = false;

    void Write(const void* data, size_t n) {
        if (n == 0u) return;
        if (n > cap - pos) {
            overflow = true;
            return;
        }
        std::memcpy(buf + pos, data, n);
        pos += n;
    }

    size_t BeginSection(const char tag[4]) {
        McrashSectionHeader sh{};
        std::memcpy(sh.tag, tag, 4);
        sh.size = 0;
        const size_t hdr_off = pos;
        Write(&sh, sizeof(sh));
        return hdr_off;
    }

    void EndSection(size_t hdr_off) {
        if (overflow || hdr_off + sizeof(McrashSectionHeader) > pos) return;
        const uint32_t payload = static_cast<uint32_t>(pos - (hdr_off + sizeof(McrashSectionHeader)));
        std::memcpy(buf + hdr_off + 4u, &payload, sizeof(payload));
    }
};

void FillCodeWindow(McrashCodeWindow& win, uint32_t kind, const uint8_t* fbase, size_t fsize,
                    uint64_t focus_va, uint64_t back_bytes) {
    win = {};
    win.kind = kind;
    win.focus_va = focus_va;
    if (fbase == nullptr || focus_va < 0x08000000ull || focus_va >= 0x100000000ull || (focus_va & 3ull) != 0ull) {
        return;
    }
    const uint64_t base = (focus_va > back_bytes) ? (focus_va - back_bytes) : 0ull;
    win.base_va = base;
    win.word_count = kCodeWindowWords;
    for (uint32_t i = 0u; i < kCodeWindowWords; ++i) {
        const uint64_t va = base + static_cast<uint64_t>(i) * 4ull;
        if (CanReadGuestRange(fbase, fsize, va, 4u)) {
            uint32_t w = 0u;
            std::memcpy(&w, fbase + va, 4u);
            win.words[i] = w;
            win.valid_mask |= (1ull << i);
        }
    }
}

void WriteMemProbe(StageWriter& sw, const char* label, const uint8_t* fbase, size_t fsize,
                   uint64_t focus_va, uint64_t back_bytes, size_t want_bytes, uint32_t& probe_count) {
    if (fbase == nullptr || focus_va < 0x100000ull || focus_va >= fsize) return;
    const uint64_t aligned_focus = focus_va & ~7ull;
    const uint64_t base = (aligned_focus > back_bytes) ? (aligned_focus - back_bytes) : aligned_focus;
    if (base >= fsize) return;

    // Read in 64-byte chunks so a single unmapped tail page still preserves preceding valid bytes.
    uint8_t tmp[1152]{};
    const size_t cap = want_bytes < sizeof(tmp) ? want_bytes : sizeof(tmp);
    size_t got = 0u;
    for (size_t off = 0u; off < cap; off += 64u) {
        const size_t chunk = (cap - off) < 64u ? (cap - off) : 64u;
        if (!CanReadGuestRange(fbase, fsize, base + off, chunk)) {
            break;
        }
        std::memcpy(tmp + off, fbase + base + off, chunk);
        got = off + chunk;
    }
    if (got == 0u) return;

    McrashMemProbeHeader ph{};
    CopyStrFixed(ph.label, sizeof(ph.label), label);
    ph.base_va = base;
    ph.focus_va = focus_va;
    ph.byte_len = static_cast<uint32_t>(got);
    ph.flags = 1u;
    sw.Write(&ph, sizeof(ph));
    sw.Write(tmp, got);
    ++probe_count;
}

bool WriteAllFd(int fd, const uint8_t* data, size_t len) {
    size_t off = 0u;
    while (off < len) {
        ssize_t n = -1;
        do {
            n = ::write(fd, data + off, len - off);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

#ifdef MARIACHII_HOST_BUILD
void ParseProcSelfMaps() {
    const int fd = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;

    struct ZeroOffEntry {
        uint64_t base_va = 0ull;
        char path[160]{};
    };
    ZeroOffEntry zero_offs[64]{};
    uint32_t zero_cnt = 0u;

    auto find_zero_base = [&](const char* path, uint64_t fallback_start, uint64_t file_off) -> uint64_t {
        if (file_off == 0ull) return fallback_start;
        if (path[0] != '\0') {
            for (uint32_t i = zero_cnt; i > 0u; --i) {
                if (std::strcmp(zero_offs[i - 1u].path, path) == 0) {
                    return zero_offs[i - 1u].base_va;
                }
            }
        }
        return (fallback_start >= file_off) ? (fallback_start - file_off) : fallback_start;
    };

    auto parse_hex = [](const char*& p, uint64_t& out) -> bool {
        out = 0ull;
        bool any = false;
        while (*p != '\0') {
            const char c = *p;
            uint64_t nib = 0ull;
            if (c >= '0' && c <= '9') nib = static_cast<uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') nib = static_cast<uint64_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') nib = static_cast<uint64_t>(c - 'A' + 10);
            else break;
            out = (out << 4) | nib;
            any = true;
            ++p;
        }
        return any;
    };

    auto skip_spaces = [](const char*& p) {
        while (*p == ' ' || *p == '\t') ++p;
    };
    auto skip_token = [](const char*& p) {
        while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
    };

    auto process_line = [&](const char* line) {
        const char* p = line;
        uint64_t start = 0ull;
        uint64_t end = 0ull;
        if (!parse_hex(p, start) || *p != '-') return;
        ++p;
        if (!parse_hex(p, end) || end <= start) return;
        skip_spaces(p);
        char perms[5]{};
        for (int i = 0; i < 4 && *p != '\0' && *p != ' '; ++i, ++p) {
            perms[i] = *p;
        }
        skip_spaces(p);
        uint64_t file_off = 0ull;
        if (!parse_hex(p, file_off)) return;
        skip_spaces(p);
        skip_token(p); // dev
        skip_spaces(p);
        skip_token(p); // inode
        skip_spaces(p);
        const char* path = p;

        if (file_off == 0ull && path[0] == '/' && zero_cnt < 64u) {
            zero_offs[zero_cnt].base_va = start;
            CopyStrFixed(zero_offs[zero_cnt].path, sizeof(zero_offs[zero_cnt].path), path);
            ++zero_cnt;
        }
        if (perms[0] == 'r' && perms[2] == 'x') {
            const uint64_t load_base = find_zero_base(path, start, file_off);
            if (g_rt.host_anchor_va >= start && g_rt.host_anchor_va < end) {
                g_rt.host_text_start = start;
                g_rt.host_text_end = end;
                g_rt.host_image_base = load_base;
                g_rt.host_image_end = end;
            } else if (path[0] == '/') {
                const uint32_t idx = g_rt.host_module_count.load(std::memory_order_relaxed);
                if (idx < kMaxHostModules) {
                    bool dup = false;
                    for (uint32_t i = 0u; i < idx; ++i) {
                        if (g_rt.host_modules[i].base_va == load_base) {
                            const uint64_t new_sz = (end > load_base) ? (end - load_base) : 0ull;
                            if (new_sz > g_rt.host_modules[i].size) {
                                g_rt.host_modules[i].size = new_sz;
                            }
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && end > load_base) {
                        const char* slash = std::strrchr(path, '/');
                        const char* base_name = (slash != nullptr && slash[1] != '\0') ? (slash + 1) : path;
                        McrashHostModule& hm = g_rt.host_modules[idx];
                        CopyStrFixed(hm.name, sizeof(hm.name), base_name);
                        hm.base_va = load_base;
                        hm.size = end - load_base;
                        g_rt.host_module_count.store(idx + 1u, std::memory_order_release);
                    }
                }
            }
        }
    };

    char buf[2048]{};
    char line[1024]{};
    size_t line_len = 0u;
    bool drop_line = false;
    for (;;) {
        ssize_t n = -1;
        do {
            n = ::read(fd, buf, sizeof(buf));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; ++i) {
            const char ch = buf[i];
            if (ch == '\n') {
                if (!drop_line && line_len > 0u) {
                    line[line_len] = '\0';
                    process_line(line);
                }
                line_len = 0u;
                drop_line = false;
            } else if (!drop_line) {
                if (line_len + 1u < sizeof(line)) {
                    line[line_len++] = ch;
                } else {
                    drop_line = true;
                }
            }
        }
    }
    if (!drop_line && line_len > 0u) {
        line[line_len] = '\0';
        process_line(line);
    }
    ::close(fd);
}
#endif

void DiscoverHostImageAndModules() {
    g_rt.host_anchor_va = reinterpret_cast<uint64_t>(&mariachii_mcrash_host_anchor);
    g_rt.host_image_base = 0ull;
    g_rt.host_image_end = 0ull;
    g_rt.host_text_start = 0ull;
    g_rt.host_text_end = 0ull;
    g_rt.host_module_count.store(0u, std::memory_order_release);
    for (auto& hm : g_rt.host_modules) hm = {};

#ifdef MARIACHII_HOST_BUILD
    ParseProcSelfMaps();
#else
    void* seg_start = nullptr;
    void* seg_end = nullptr;
    uint32_t seg_prot = 0u;
    if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(&mariachii_mcrash_host_anchor),
                                       &seg_start, &seg_end, &seg_prot) == 0) {
        const uint64_t s = reinterpret_cast<uint64_t>(seg_start);
        const uint64_t e = reinterpret_cast<uint64_t>(seg_end);
        g_rt.host_text_start = s;
        g_rt.host_text_end = e;
        g_rt.host_image_base = (s >= 0x400000ull) ? 0x400000ull : s;
        g_rt.host_image_end = e;
    } else {
        g_rt.host_image_base = 0x400000ull;
    }

    auto add_ps5_mod = [&](const void* fn_addr, const char* fallback_name) {
        const uint32_t idx = g_rt.host_module_count.load(std::memory_order_relaxed);
        if (idx >= kMaxHostModules || fn_addr == nullptr) return;
        Dl_info info{};
        uint64_t base_va = 0ull;
        const char* mname = fallback_name;
        if (ps5_dladdr(fn_addr, &info) != 0 && info.dli_fbase != nullptr) {
            base_va = reinterpret_cast<uint64_t>(info.dli_fbase);
            if (info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
                const char* slash = std::strrchr(info.dli_fname, '/');
                mname = (slash != nullptr && slash[1] != '\0') ? (slash + 1) : info.dli_fname;
            }
        }
        void* mstart = nullptr;
        void* mend = nullptr;
        uint32_t mprot = 0u;
        uint64_t seg_s = 0ull;
        uint64_t seg_e = 0ull;
        if (sceKernelQueryMemoryProtection(const_cast<void*>(fn_addr), &mstart, &mend, &mprot) == 0) {
            seg_s = reinterpret_cast<uint64_t>(mstart);
            seg_e = reinterpret_cast<uint64_t>(mend);
        }
        if (base_va == 0ull) {
            base_va = seg_s;
        }
        if (base_va == 0ull || (g_rt.host_text_start != 0ull && base_va == g_rt.host_text_start) ||
            (g_rt.host_image_base != 0ull && base_va == g_rt.host_image_base)) {
            return;
        }
        const uint64_t size = (seg_e > base_va) ? (seg_e - base_va) : 0x400000ull;
        for (uint32_t i = 0u; i < idx; ++i) {
            if (g_rt.host_modules[i].base_va == base_va) return;
        }
        McrashHostModule& hm = g_rt.host_modules[idx];
        CopyStrFixed(hm.name, sizeof(hm.name), mname);
        hm.base_va = base_va;
        hm.size = size;
        g_rt.host_module_count.store(idx + 1u, std::memory_order_release);
    };
    add_ps5_mod(reinterpret_cast<const void*>(&std::strlen), "libc.prx");
    add_ps5_mod(reinterpret_cast<const void*>(&sceKernelUsleep), "libkernel");
#endif
}

size_t BuildAndFlushBundle(const McrashFileHeader& base_hdr, const McrashRegs& regs,
                           const uint8_t* fbase, size_t fsize,
                           const uint64_t* thread_pcs, uint32_t thread_pc_idx,
                           const McrashHostInfo* host_info = nullptr,
                           const McrashHostBtFrame* host_bt = nullptr,
                           uint32_t host_bt_cnt = 0u,
                           uint32_t host_bt_flags = 0u) {
    StageWriter sw{g_staging, kStagingCap, 0u, false};
    McrashFileHeader hdr = base_hdr;
    std::memcpy(hdr.magic, kMagic, 8u);
    hdr.version = kFormatVersion;
    hdr.header_size = sizeof(McrashFileHeader);
    hdr.section_count = 0u;
    CopyStrFixed(hdr.git_rev, sizeof(hdr.git_rev), MARIACHII_GIT_REV);
    if (g_rt.build_tag[0] != '\0') {
        CopyStrFixed(hdr.build_tag, sizeof(hdr.build_tag), g_rt.build_tag);
    } else {
#ifdef MARIACHII_HOST_BUILD
        CopyStrFixed(hdr.build_tag, sizeof(hdr.build_tag), "Host-dev");
#else
        CopyStrFixed(hdr.build_tag, sizeof(hdr.build_tag), "PS5-dev");
#endif
    }
    if (hdr.sim_dm_ballast_mib > 0u || hdr.sim_gpu_scale_pct > 100u) {
        hdr.flags |= kHeaderFlagFatSlimSim;
    }
#ifdef MARIACHII_HOST_BUILD
    hdr.flags |= kHeaderFlagHostBuild;
#endif
    sw.Write(&hdr, sizeof(hdr));
    uint32_t section_count = 0u;

    // 1. REGS
    {
        const size_t s = sw.BeginSection("REGS");
        sw.Write(&regs, sizeof(regs));
        sw.EndSection(s);
        ++section_count;
    }

    // 2. MODS
    {
        const size_t s = sw.BeginSection("MODS");
        uint32_t mc = g_rt.module_count.load(std::memory_order_acquire);
        if (mc > kMaxModules) mc = kMaxModules;
        const uint32_t mhdr[2] = {mc, 0u};
        sw.Write(mhdr, sizeof(mhdr));
        for (uint32_t i = 0u; i < mc; ++i) {
            sw.Write(&g_rt.modules[i], sizeof(McrashModuleEntry));
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 3. CODE (PC, BlkPc if different, LR, Callee if LR-4 is BL, plus BT callers on FatalSvcBreak/UnmappedGva)
    {
        constexpr uint32_t kMaxCodeWins = 16u;
        McrashCodeWindow wins[kMaxCodeWins]{};
        uint32_t wc = 0u;
        FillCodeWindow(wins[wc], 0u, fbase, fsize, regs.pc, 64ull);
        if (wins[wc].valid_mask != 0ull) ++wc;

        if (regs.blk_pc != 0ull && regs.blk_pc != regs.pc) {
            FillCodeWindow(wins[wc], 3u, fbase, fsize, regs.blk_pc, 32ull);
            if (wins[wc].valid_mask != 0ull) ++wc;
        }

        const uint64_t lr = regs.x[30];
        if (lr != 0ull && lr != regs.pc) {
            FillCodeWindow(wins[wc], 1u, fbase, fsize, lr, 160ull);
            if (wins[wc].valid_mask != 0ull) ++wc;
        }

        if (fbase != nullptr && lr >= 0x08000004ull && lr < 0x100000000ull && (lr & 3ull) == 0ull &&
            CanReadGuestRange(fbase, fsize, lr - 4ull, 4u)) {
            uint32_t call_insn = 0u;
            std::memcpy(&call_insn, fbase + lr - 4ull, 4u);
            if ((call_insn & 0xFC000000u) == 0x94000000u) { // BL imm26
                int32_t imm26 = static_cast<int32_t>(call_insn & 0x03FFFFFFu);
                if (imm26 & 0x02000000) imm26 |= static_cast<int32_t>(0xFC000000u);
                const uint64_t callee = (lr - 4ull) + static_cast<int64_t>(imm26) * 4ll;
                if (callee != regs.pc && callee != regs.blk_pc && wc < 4u) {
                    FillCodeWindow(wins[wc], 2u, fbase, fsize, callee, 0ull);
                    if (wins[wc].valid_mask != 0ull) ++wc;
                }
            }
        }

        if ((hdr.fault_kind == static_cast<uint32_t>(FaultKind::FatalSvcBreak) ||
             hdr.fault_kind == static_cast<uint32_t>(FaultKind::UnmappedGva)) && fbase != nullptr) {
            uint64_t fp = regs.x[29];
            uint32_t added = 0u;
            for (uint32_t depth = 0u; depth < 20u && added < 12u && wc < kMaxCodeWins; ++depth) {
                if (fp < 0x100000ull || fp >= fsize - 16ull || (fp & 7ull) != 0ull) break;
                if (!CanReadGuestRange(fbase, fsize, fp, 16u)) break;
                uint64_t pair[2]{};
                std::memcpy(pair, fbase + fp, 16u);
                const uint64_t next_fp = pair[0];
                const uint64_t ret_lr = pair[1] & 0x000000FFFFFFFFFFull;
                if (depth >= 1u && ret_lr >= 0x08000000ull && ret_lr < 0x100000000ull &&
                    (ret_lr & 3ull) == 0ull && ret_lr != regs.pc && ret_lr != lr) {
                    bool covered = false;
                    for (uint32_t k = 0u; k < wc; ++k) {
                        const uint64_t w_end = wins[k].base_va + static_cast<uint64_t>(wins[k].word_count) * 4ull;
                        if (wins[k].focus_va == ret_lr ||
                            (wins[k].kind >= 4u && ret_lr >= wins[k].base_va + 16ull &&
                             w_end >= 16ull && ret_lr + 16ull <= w_end)) {
                            covered = true;
                            break;
                        }
                    }
                    if (!covered) {
                        FillCodeWindow(wins[wc], 4u + added, fbase, fsize, ret_lr, 160ull);
                        if (wins[wc].valid_mask != 0ull) { ++wc; ++added; }
                    }
                }
                if (next_fp <= fp || next_fp - fp > (16ull << 20)) break;
                fp = next_fp;
            }
        }

        const size_t s = sw.BeginSection("CODE");
        const uint32_t chdr[2] = {wc, 0u};
        sw.Write(chdr, sizeof(chdr));
        for (uint32_t i = 0u; i < wc; ++i) {
            sw.Write(&wins[i], sizeof(McrashCodeWindow));
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 4. MEMP (SP stack dump + FP + TLS + fault_gva + key registers)
    {
        const size_t s = sw.BeginSection("MEMP");
        const size_t cnt_off = sw.pos;
        const uint32_t phdr[2] = {0u, 0u};
        sw.Write(phdr, sizeof(phdr));
        uint32_t pcnt = 0u;

        WriteMemProbe(sw, "SP", fbase, fsize, regs.sp, 64ull, 1088u, pcnt);
        WriteMemProbe(sw, "FP", fbase, fsize, regs.x[29], 64ull, 256u, pcnt);
        WriteMemProbe(sw, "TLS", fbase, fsize, regs.tpidrro_el0, 0ull, 512u, pcnt);
        if (hdr.fault_gva != 0ull) {
            WriteMemProbe(sw, "FAULT_GVA", fbase, fsize, hdr.fault_gva, 64ull, 256u, pcnt);
        }
        struct RegProbe {
            const char* name;
            uint64_t val;
        };
        const RegProbe rprobes[] = {
            {"X0", regs.x[0]},
            {"X1", regs.x[1]},
            {"X2", regs.x[2]},
            {"X8", regs.x[8]},
            {"X19", regs.x[19]},
            {"X20", regs.x[20]},
            {"X21", regs.x[21]},
            {"X23", regs.x[23]},
        };
        for (const auto& rp : rprobes) {
            WriteMemProbe(sw, rp.name, fbase, fsize, rp.val, 0ull, 128u, pcnt);
        }
        if (!sw.overflow && cnt_off + 4u <= sw.cap) {
            std::memcpy(sw.buf + cnt_off, &pcnt, sizeof(pcnt));
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 5. BT64 (frame-pointer backtrace walk up to 32 frames)
    {
        McrashBtFrame frames[kMaxBacktraceFrames]{};
        uint32_t fcnt = 0u;
        uint64_t fp = regs.x[29];
        uint64_t prev_fp = 0ull;
        while (fcnt < kMaxBacktraceFrames && fp >= 0x01000000ull && fp < fsize && (fp & 7ull) == 0ull &&
               fp > prev_fp && CanReadGuestRange(fbase, fsize, fp, 16u)) {
            uint64_t next_fp = 0ull;
            uint64_t ret_lr = 0ull;
            std::memcpy(&next_fp, fbase + fp, 8u);
            std::memcpy(&ret_lr, fbase + fp + 8u, 8u);
            ret_lr &= 0x0000FFFFFFFFFFFFull;
            frames[fcnt++] = {fp, ret_lr};
            if (next_fp <= fp || next_fp - fp > 0x200000ull) break;
            prev_fp = fp;
            fp = next_fp;
        }
        const size_t s = sw.BeginSection("BT64");
        const uint32_t bhdr[2] = {fcnt, 0u};
        sw.Write(bhdr, sizeof(bhdr));
        for (uint32_t i = 0u; i < fcnt; ++i) {
            sw.Write(&frames[i], sizeof(McrashBtFrame));
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 6. JITP (faulting thread 64-entry basic-block PC ring + 8-core 64-entry rings)
    {
        const size_t s = sw.BeginSection("JITP");
        McrashJitPcSection jitp{};
        jitp.thread_write_idx = thread_pc_idx;
        jitp.core_count = kMaxCores;
        if (thread_pcs != nullptr) {
            std::memcpy(jitp.thread_pcs, thread_pcs, sizeof(jitp.thread_pcs));
        }
        for (uint32_t c = 0u; c < kMaxCores; ++c) {
            jitp.core_write_idx[c] = g_rt.core_rings[c].write_idx.load(std::memory_order_acquire);
            std::memcpy(jitp.core_pcs[c], g_rt.core_rings[c].pcs, sizeof(jitp.core_pcs[c]));
        }
        sw.Write(&jitp, sizeof(jitp));
        sw.EndSection(s);
        ++section_count;
    }

    // 7. SVCI (last 256 SVCs + IPC HLE calls)
    {
        const size_t s = sw.BeginSection("SVCI");
        const uint64_t total = g_rt.svc_seq.load(std::memory_order_acquire);
        const uint32_t count = total < kSvcIpcRingSize ? static_cast<uint32_t>(total) : kSvcIpcRingSize;
        const McrashSvcIpcSectionHeader sh{total, count, sizeof(McrashSvcIpcEntry)};
        sw.Write(&sh, sizeof(sh));
        if (count > 0u) {
            const uint64_t start = total - static_cast<uint64_t>(count);
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = static_cast<uint32_t>((start + i) & kSvcMask);
                sw.Write(&g_rt.svc_ring[slot], sizeof(McrashSvcIpcEntry));
            }
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 8. NIPC (sticky last 64 notable failing/stub IPC calls)
    {
        const size_t s = sw.BeginSection("NIPC");
        const uint64_t total = g_rt.notable_seq.load(std::memory_order_acquire);
        const uint32_t count = total < kNotableIpcRingSize ? static_cast<uint32_t>(total) : kNotableIpcRingSize;
        const McrashSvcIpcSectionHeader sh{total, count, sizeof(McrashSvcIpcEntry)};
        sw.Write(&sh, sizeof(sh));
        if (count > 0u) {
            const uint64_t start = total - static_cast<uint64_t>(count);
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t slot = static_cast<uint32_t>((start + i) & kNotableMask);
                sw.Write(&g_rt.notable_ring[slot], sizeof(McrashSvcIpcEntry));
            }
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 9. HOST (optional host image/anchor/HotLoader/PRX/GPR info for signal crashes)
    if (host_info != nullptr) {
        const size_t s = sw.BeginSection("HOST");
        sw.Write(host_info, sizeof(McrashHostInfo));
        uint32_t hmc = host_info->mod_count;
        if (hmc > kMaxHostModules) hmc = kMaxHostModules;
        for (uint32_t i = 0u; i < hmc; ++i) {
            sw.Write(&g_rt.host_modules[i], sizeof(McrashHostModule));
        }
        sw.EndSection(s);
        ++section_count;
    }

    // 10. HBT6 (optional host x86-64 backtrace frames)
    if (host_info != nullptr) {
        const size_t s = sw.BeginSection("HBT6");
        const uint32_t cnt = host_bt_cnt <= kMaxHostBacktraceFrames ? host_bt_cnt : kMaxHostBacktraceFrames;
        const McrashHostBtSectionHeader bhdr{cnt, host_bt_flags};
        sw.Write(&bhdr, sizeof(bhdr));
        for (uint32_t i = 0u; i < cnt; ++i) {
            sw.Write(&host_bt[i], sizeof(McrashHostBtFrame));
        }
        sw.EndSection(s);
        ++section_count;
    }

    if (sw.overflow) {
#ifdef MARIACHII_TESTER_BUILD
        tester::SaveCrashContextFromSignal(nullptr);
#endif
        static constexpr char kOvfMsg[] = "mcrash: ERROR capture buffer overflow, bundle dropped\n";
        (void)::write(2, kOvfMsg, sizeof(kOvfMsg) - 1u);
#ifndef MARIACHII_HOST_BUILD
        (void)sceKernelDebugOutText(0, kOvfMsg);
#endif
        return 0u;
    }

    // Patch final section_count in header.
    hdr.section_count = section_count;
    std::memcpy(sw.buf, &hdr, sizeof(hdr));

    const char* out_path = g_rt.output_path[0] != '\0' ? g_rt.output_path : kDefaultPs5Path;
    int fd = -1;
    do {
        fd = ::open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        static constexpr char kOpenMsg[] = "mcrash: ERROR open(output_path) failed\n";
        (void)::write(2, kOpenMsg, sizeof(kOpenMsg) - 1u);
#ifndef MARIACHII_HOST_BUILD
        (void)sceKernelDebugOutText(0, kOpenMsg);
#endif
    }
    const bool ok = fd >= 0 && WriteAllFd(fd, sw.buf, sw.pos);
    if (fd >= 0) ::close(fd);

#ifdef MARIACHII_TESTER_BUILD
    bool pending_ok = false;
    const char* pdir = g_rt.pending_dir;
#ifndef MARIACHII_HOST_BUILD
    if (pdir[0] == '\0') {
        (void)::mkdir("/data/mariachii", 0777);
        pdir = "/data/mariachii/pending_crashes";
        (void)::mkdir(pdir, 0777);
    }
#endif
    if (pdir[0] != '\0') {
        char pending_path[320]{};
        size_t p = 0u;
        while (p + 1u < sizeof(pending_path) && pdir[p] != '\0') {
            pending_path[p] = pdir[p];
            ++p;
        }
        if (p > 0u && pending_path[p - 1u] != '/' && p + 1u < sizeof(pending_path)) {
            pending_path[p++] = '/';
        }
        // Mark the queue entry before creating the bundle.
        constexpr auto& kPrefix = tester::kContextCrashPrefix;
        for (size_t i = 0u; i < sizeof(kPrefix) - 1u && p + 1u < sizeof(pending_path); ++i) {
            pending_path[p++] = kPrefix[i];
        }
        char digits[24]{};
        size_t dlen = 0u;
        uint64_t ts = hdr.timestamp_ns;
        if (ts == 0ull) {
            digits[dlen++] = '0';
        } else {
            while (ts > 0ull && dlen < sizeof(digits)) {
                digits[dlen++] = static_cast<char>('0' + (ts % 10ull));
                ts /= 10ull;
            }
        }
        while (dlen > 0u && p + 1u < sizeof(pending_path)) {
            pending_path[p++] = digits[--dlen];
        }
        static constexpr char kSuffix[] = ".mcrash";
        bool fit = (p + sizeof(kSuffix) <= sizeof(pending_path));
        if (fit) {
            for (size_t i = 0u; i < sizeof(kSuffix) - 1u; ++i) {
                pending_path[p++] = kSuffix[i];
            }
            pending_path[p] = '\0';
            int pfd = -1;
            do {
                pfd = ::open(pending_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            } while (pfd < 0 && errno == EINTR);
            if (pfd >= 0) {
                pending_ok = WriteAllFd(pfd, sw.buf, sw.pos);
                if (pending_ok) (void)::fsync(pfd);
                (void)::close(pfd);
                if (pending_ok) {
                    tester::SaveCrashContextFromSignal(pending_path);
                    // Also save an origin-bound crash-time log tail sidecar (<bundle>.log)
                    // using only lock-free/stack-free async-signal-safe primitives.
                    static char g_crash_log_buf[16384];
                    const size_t log_len = platform::CopyLogTailAsyncSafe(g_crash_log_buf, sizeof(g_crash_log_buf));
                    if (log_len > 0u && p + 4u < sizeof(pending_path)) {
                        char log_path[328]{};
                        std::memcpy(log_path, pending_path, p);
                        log_path[p] = '.';
                        log_path[p + 1u] = 'l';
                        log_path[p + 2u] = 'o';
                        log_path[p + 3u] = 'g';
                        log_path[p + 4u] = '\0';
                        int lfd = -1;
                        do {
                            lfd = ::open(log_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
                        } while (lfd < 0 && errno == EINTR);
                        if (lfd >= 0) {
                            const bool lok = WriteAllFd(lfd, reinterpret_cast<const uint8_t*>(g_crash_log_buf), log_len);
                            if (lok) (void)::fsync(lfd);
                            (void)::close(lfd);
                            if (!lok) (void)::unlink(log_path);
                        }
                    }
                } else {
                    (void)::unlink(pending_path);
                }
            }
        }
    }
    if (!pending_ok) tester::SaveCrashContextFromSignal(nullptr);
#endif

    return ok ? sw.pos : 0u;
}

void FillCommonHeader(McrashFileHeader& hdr, FaultKind fault_kind) {
    hdr = {};
    hdr.program_id = g_rt.program_id.load(std::memory_order_acquire);
    hdr.timestamp_ns = platform::NowNs();
    hdr.present_count = g_rt.present_count.load(std::memory_order_acquire);
    hdr.dm_free_mib = g_rt.dm_free_mib.load(std::memory_order_acquire);
    hdr.dm_largest_mib = g_rt.dm_largest_mib.load(std::memory_order_acquire);
    // Read live HotConfig simulator settings lock-free if runtime stats weren't explicitly overridden.
    uint32_t sim_dm = g_rt.sim_dm_ballast_mib.load(std::memory_order_acquire);
    uint32_t sim_gpu = g_rt.sim_gpu_scale_pct.load(std::memory_order_acquire);
    const auto& hc = mariachii::hot::GlobalHotConfig().Active();
    if (hc.sim_dm_ballast_mib > 0u || hc.sim_gpu_scale_pct > 100u) {
        sim_dm = hc.sim_dm_ballast_mib;
        sim_gpu = hc.sim_gpu_scale_pct;
    }
    hdr.sim_dm_ballast_mib = sim_dm;
    hdr.sim_gpu_scale_pct = sim_gpu;
    hdr.fault_kind = static_cast<uint32_t>(fault_kind);
}

} // namespace

void BeginSession(uint64_t program_id, const uint8_t* fastmem_base, size_t fastmem_size,
                  const char* build_tag) {
#ifdef MARIACHII_HOST_BUILD
    EnsureProbePipe();
#endif
    g_rt.armed.store(0u, std::memory_order_release);
    g_rt.written_guard.store(0u, std::memory_order_release);
    g_rt.program_id.store(program_id, std::memory_order_release);
    g_rt.present_count.store(0ull, std::memory_order_release);
    g_rt.dm_free_mib.store(0u, std::memory_order_release);
    g_rt.dm_largest_mib.store(0u, std::memory_order_release);
    g_rt.fastmem_base.store(fastmem_base, std::memory_order_release);
    g_rt.fastmem_size.store(fastmem_size, std::memory_order_release);
    g_rt.module_count.store(0u, std::memory_order_release);
    g_rt.svc_seq.store(0ull, std::memory_order_release);
    g_rt.notable_seq.store(0ull, std::memory_order_release);
    g_rt.last_notable_key.store(0ull, std::memory_order_release);
    for (auto& m : g_rt.modules) m = {};
    for (auto& s : g_rt.svc_ring) s = {};
    for (auto& n : g_rt.notable_ring) n = {};
    for (uint32_t c = 0u; c < kMaxCores; ++c) {
        g_rt.core_rings[c].write_idx.store(0u, std::memory_order_relaxed);
        std::memset(g_rt.core_rings[c].pcs, 0, sizeof(g_rt.core_rings[c].pcs));
    }
    DiscoverHostImageAndModules();
    if (build_tag != nullptr && build_tag[0] != '\0') {
        CopyStrFixed(g_rt.build_tag, sizeof(g_rt.build_tag), build_tag);
    } else {
        g_rt.build_tag[0] = '\0';
    }
    if (g_rt.output_path[0] == '\0') {
        const char* env_path = std::getenv("MARIACHII_MCRASH_PATH");
        if (env_path != nullptr && env_path[0] != '\0') {
            CopyStrFixed(g_rt.output_path, sizeof(g_rt.output_path), env_path);
        } else {
            CopyStrFixed(g_rt.output_path, sizeof(g_rt.output_path), kDefaultPs5Path);
        }
    }
#ifdef MARIACHII_TESTER_BUILD
    if (g_rt.pending_dir[0] == '\0') {
        (void)::mkdir("/data/mariachii", 0777);
        CopyStrFixed(g_rt.pending_dir, sizeof(g_rt.pending_dir), "/data/mariachii/pending_crashes");
    }
    (void)::mkdir(g_rt.pending_dir, 0777);
#endif
    g_rt.armed.store(1u, std::memory_order_release);
}

void UpdateProgramId(uint64_t program_id) {
    if (program_id != 0ull) {
        g_rt.program_id.store(program_id, std::memory_order_release);
    }
}

void EndSession() {
    g_rt.armed.store(0u, std::memory_order_release);
}

void SetOutputPath(const char* path) {
    if (path != nullptr && path[0] != '\0') {
        CopyStrFixed(g_rt.output_path, sizeof(g_rt.output_path), path);
    } else {
        CopyStrFixed(g_rt.output_path, sizeof(g_rt.output_path), kDefaultPs5Path);
    }
}

#ifdef MARIACHII_TESTER_BUILD
void SetPendingCrashesDir(const char* dir) {
    if (dir != nullptr && dir[0] != '\0') {
        CopyStrFixed(g_rt.pending_dir, sizeof(g_rt.pending_dir), dir);
        (void)::mkdir(g_rt.pending_dir, 0777);
    } else {
        g_rt.pending_dir[0] = '\0';
    }
}
#endif

const char* OutputPath() {
    return g_rt.output_path[0] != '\0' ? g_rt.output_path : kDefaultPs5Path;
}

bool IsAutoCaptureArmed() {
    return g_rt.armed.load(std::memory_order_acquire) != 0u;
}

void RegisterModule(const char* name, uint64_t base_va, uint64_t size,
                    uint32_t text_offset, uint32_t text_size,
                    uint32_t ro_size, uint32_t data_size) {
    if (size == 0ull) return;
    const uint32_t idx = g_rt.module_count.fetch_add(1u, std::memory_order_acq_rel);
    if (idx >= kMaxModules) {
        g_rt.module_count.store(kMaxModules, std::memory_order_release);
        return;
    }
    McrashModuleEntry& e = g_rt.modules[idx];
    CopyStrFixed(e.name, sizeof(e.name), (name && name[0]) ? name : "module");
    e.base_va = base_va;
    e.size = size;
    e.text_offset = text_offset;
    e.text_size = text_size;
    e.ro_size = ro_size;
    e.data_size = data_size;
}

void UpdatePresentCount(uint64_t present_count) {
    g_rt.present_count.store(present_count, std::memory_order_relaxed);
}

void UpdateMemoryStats(uint32_t dm_free_mib, uint32_t dm_largest_mib) {
    g_rt.dm_free_mib.store(dm_free_mib, std::memory_order_relaxed);
    g_rt.dm_largest_mib.store(dm_largest_mib, std::memory_order_relaxed);
}

void UpdateSimStats(uint32_t sim_dm_ballast_mib, uint32_t sim_gpu_scale_pct) {
    g_rt.sim_dm_ballast_mib.store(sim_dm_ballast_mib, std::memory_order_relaxed);
    g_rt.sim_gpu_scale_pct.store(sim_gpu_scale_pct, std::memory_order_relaxed);
}

void RecordCorePc(uint32_t core_id, uint64_t pc) {
    if (pc == 0ull) return;
    CorePcRingSlot& slot = g_rt.core_rings[core_id & (kMaxCores - 1u)];
    const uint32_t idx = slot.write_idx.fetch_add(1u, std::memory_order_relaxed);
    slot.pcs[idx & kPcMask] = pc;
}

void RecordSvcIpc(RecordKind kind, uint32_t core_id, uint32_t thread_handle,
                  uint32_t svc_or_cmd_id, uint32_t handle_or_obj, uint32_t result,
                  uint16_t flags, const uint64_t in_args[4], const uint64_t out_args[2],
                  const char* service_name) {
    const uint64_t seq0 = g_rt.svc_seq.fetch_add(1ull, std::memory_order_acq_rel);
    McrashSvcIpcEntry& dst = g_rt.svc_ring[seq0 & kSvcMask];
    dst.timestamp_ns = platform::NowNs();
    dst.present_count = g_rt.present_count.load(std::memory_order_relaxed);
    dst.core_id = core_id;
    dst.thread_handle = thread_handle;
    dst.kind = static_cast<uint16_t>(kind);
    dst.flags = flags | (result != 0u ? kRecordFlagFailed : 0u);
    dst.svc_or_cmd_id = svc_or_cmd_id;
    dst.handle_or_obj = handle_or_obj;
    dst.result = result;
    if (in_args != nullptr) {
        dst.in_args[0] = in_args[0];
        dst.in_args[1] = in_args[1];
        dst.in_args[2] = in_args[2];
        dst.in_args[3] = in_args[3];
    } else {
        dst.in_args[0] = dst.in_args[1] = dst.in_args[2] = dst.in_args[3] = 0ull;
    }
    if (out_args != nullptr) {
        dst.out_args[0] = out_args[0];
        dst.out_args[1] = out_args[1];
    } else {
        dst.out_args[0] = dst.out_args[1] = 0ull;
    }
    CopyStrFixed(dst.service_name, sizeof(dst.service_name), service_name);
    __atomic_store_n(&dst.seq, seq0 + 1ull, __ATOMIC_RELEASE);

    // Sticky notable ring: preserve failing/stub IPCs even if subsequent polling floods svc_ring.
    if (kind != RecordKind::Svc && ((dst.flags & (kRecordFlagStub | kRecordFlagFailed)) != 0u)) {
        // Simple FNV-like dedup key against consecutive identical spam.
        uint64_t key = (static_cast<uint64_t>(svc_or_cmd_id) << 32) ^ static_cast<uint64_t>(result);
        for (size_t i = 0u; i < 16u && dst.service_name[i] != '\0'; ++i) {
            key = (key * 1099511628211ull) ^ static_cast<uint8_t>(dst.service_name[i]);
        }
        const uint64_t prev_key = g_rt.last_notable_key.exchange(key, std::memory_order_relaxed);
        if (key != prev_key || g_rt.notable_seq.load(std::memory_order_relaxed) == 0ull) {
            const uint64_t nseq = g_rt.notable_seq.fetch_add(1ull, std::memory_order_acq_rel);
            McrashSvcIpcEntry& ndst = g_rt.notable_ring[nseq & kNotableMask];
            ndst = dst;
            __atomic_store_n(&ndst.seq, nseq + 1ull, __ATOMIC_RELEASE);
        }
    }
}

size_t CaptureCpuFault(FaultKind fault_kind, const cpu::CpuState& state,
                       uint32_t thread_handle, uint64_t fault_gva,
                       uint64_t esr_or_reason, uint32_t svc_break_res,
                       uint64_t svc_break_info1, uint64_t svc_break_info2,
                       bool force_overwrite) {
    if (!force_overwrite && g_rt.armed.load(std::memory_order_acquire) == 0u) return 0u;
    uint32_t expected = 0u;
    if (!force_overwrite) {
        if (!g_rt.written_guard.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
            return 0u;
        }
    } else {
        g_rt.written_guard.store(1u, std::memory_order_release);
    }

    McrashFileHeader hdr{};
    FillCommonHeader(hdr, fault_kind);
    hdr.core_id = state.core_id;
    hdr.thread_handle = thread_handle;
    hdr.fault_gva = fault_gva;
    hdr.esr_or_reason = esr_or_reason;
    hdr.svc_break_res = svc_break_res;
    hdr.svc_break_info1 = svc_break_info1;
    hdr.svc_break_info2 = svc_break_info2;

    McrashRegs regs{};
    std::memcpy(regs.x, state.x, sizeof(regs.x));
    regs.sp = state.sp;
    regs.pc = state.pc;
    regs.blk_pc = state.pc;
    if (state.mcrash_pc_idx > 0u) {
        const uint64_t last_blk = state.mcrash_pc_ring[(state.mcrash_pc_idx - 1u) & kPcMask];
        if (last_blk != 0ull) regs.blk_pc = last_blk;
    }
    regs.tpidr_el0 = state.tpidr_el0;
    regs.tpidrro_el0 = state.tpidrro_el0;
    regs.nzcv = state.nzcv;
    regs.fpcr = 0u;
    regs.fpsr = 0u;
    regs.rsb_idx = state.rsb_idx;
    std::memcpy(regs.rsb_guest, state.rsb_guest, sizeof(regs.rsb_guest));

    const uint8_t* fbase = state.fastmem_base != nullptr ? state.fastmem_base
                                                         : g_rt.fastmem_base.load(std::memory_order_acquire);
    const size_t fsize = g_rt.fastmem_size.load(std::memory_order_acquire);
    return BuildAndFlushBundle(hdr, regs, fbase, fsize, state.mcrash_pc_ring, state.mcrash_pc_idx);
}

size_t CaptureSignalFault(const SignalFaultContext& ctx) {
    uint32_t expected = 0u;
    if (!g_rt.written_guard.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
        return 0u;
    }

    McrashFileHeader hdr{};
    FillCommonHeader(hdr, ctx.fault_kind);
    hdr.signal_num = static_cast<uint32_t>(ctx.signal_num);
    if (ctx.is_jit) hdr.flags |= kHeaderFlagIsJit;
    hdr.fault_gva = ctx.fault_gva;
    hdr.host_rip = ctx.host_rip;
    hdr.esr_or_reason = ctx.esr_or_reason;

    McrashRegs regs{};
    uint64_t thread_pcs[kJitPcRingSize]{};
    uint32_t thread_pc_idx = 0u;

    if (ctx.is_jit && ctx.jit_cpu_state != nullptr &&
        CanReadHostRangeSafe(ctx.jit_cpu_state, sizeof(cpu::CpuState))) {
        const auto* st = static_cast<const cpu::CpuState*>(ctx.jit_cpu_state);
        std::memcpy(regs.x, st->x, sizeof(regs.x));
        // Overlay live pinned x86-64 GPRs from ucontext.
        regs.x[0] = ctx.host_rbx;
        regs.x[1] = ctx.host_rbp;
        regs.x[2] = ctx.host_r12;
        regs.x[3] = ctx.host_r13;
        regs.x[8] = ctx.host_r11;
        regs.x[19] = ctx.host_r9;
        regs.x[29] = ctx.host_rdi;
        regs.sp = ctx.host_rsi;
        regs.pc = st->pc;
        regs.blk_pc = st->pc;
        regs.tpidr_el0 = st->tpidr_el0;
        regs.tpidrro_el0 = st->tpidrro_el0;
        regs.nzcv = GuestFlagsFromJit(st->jit_flags);
        regs.rsb_idx = st->rsb_idx;
        std::memcpy(regs.rsb_guest, st->rsb_guest, sizeof(regs.rsb_guest));
        hdr.core_id = st->core_id;

        const uint64_t orig_st_pc = st->pc;
        thread_pc_idx = st->mcrash_pc_idx;
        std::memcpy(thread_pcs, st->mcrash_pc_ring, sizeof(thread_pcs));
        if (thread_pc_idx > 0u) {
            const uint64_t last_blk = thread_pcs[(thread_pc_idx - 1u) & kPcMask];
            if (last_blk != 0ull) {
                // On direct-chained blocks state->pc can be stale; promote true block PC to regs.pc
                // while preserving any distinct state->pc (e.g., post-RET continuation) in regs.blk_pc
                // so BOTH windows are kept in REGS and CODE sections.
                regs.blk_pc = (orig_st_pc != 0ull && orig_st_pc != last_blk) ? orig_st_pc : last_blk;
                if (regs.pc == 0ull || regs.pc != last_blk) {
                    regs.pc = last_blk;
                }
            }
        }
    } else if (ctx.is_jit) {
        regs.x[0] = ctx.host_rbx;
        regs.x[1] = ctx.host_rbp;
        regs.x[2] = ctx.host_r12;
        regs.x[3] = ctx.host_r13;
        regs.x[8] = ctx.host_r11;
        regs.x[19] = ctx.host_r9;
        regs.x[29] = ctx.host_rdi;
        regs.sp = ctx.host_rsi;
    }

    const uint8_t* fbase = ctx.fastmem_base != nullptr ? ctx.fastmem_base
                                                       : g_rt.fastmem_base.load(std::memory_order_acquire);
    const size_t fsize = ctx.fastmem_size != 0u ? ctx.fastmem_size
                                                : g_rt.fastmem_size.load(std::memory_order_acquire);

    const bool emit_host = (!ctx.is_jit || ctx.host_rip != 0ull);
    McrashHostInfo host_info{};
    McrashHostBtFrame host_bt[kMaxHostBacktraceFrames]{};
    uint32_t host_bt_cnt = 0u;
    uint32_t host_bt_flags = 0u;

    if (emit_host) {
        const uint32_t hmc_raw = g_rt.host_module_count.load(std::memory_order_acquire);
        const uint32_t hmc = hmc_raw > kMaxHostModules ? kMaxHostModules : hmc_raw;

        host_info.version = 1u;
        host_info.image_base = g_rt.host_image_base;
        host_info.image_end = g_rt.host_image_end;
        host_info.anchor_runtime_va = g_rt.host_anchor_va != 0ull
            ? g_rt.host_anchor_va
            : reinterpret_cast<uint64_t>(&mariachii_mcrash_host_anchor);
        CopyStrFixed(host_info.anchor_symbol, sizeof(host_info.anchor_symbol), "mariachii_mcrash_host_anchor");
        if (host_info.anchor_runtime_va != 0ull) {
            host_info.flags |= kHostInfoFlagHasAnchor;
        }

        mariachii::hot::HotFaultInfo hot_info{};
        if (ctx.host_rip != 0ull &&
            mariachii::hot::GlobalHotLoader().ContainsCodeAddress(static_cast<uintptr_t>(ctx.host_rip), &hot_info)) {
            host_info.flags |= kHostInfoFlagHasHotSlot;
            host_info.hot_rx_base = static_cast<uint64_t>(hot_info.rx_base);
            host_info.hot_slot = static_cast<uint32_t>(hot_info.slot);
            host_info.hot_gen = hot_info.gen;
            host_info.hot_offset = static_cast<uint32_t>(hot_info.offset);
        }

        host_info.flags |= kHostInfoFlagHasHostRegs;
        host_info.mod_count = hmc;
        host_info.host_rbp = ctx.host_rbp;
        host_info.host_rdi = ctx.host_rdi;
        host_info.host_rsi = ctx.host_rsi;
        host_info.host_rbx = ctx.host_rbx;
        host_info.host_r9 = ctx.host_r9;
        host_info.host_r11 = ctx.host_r11;
        host_info.host_r12 = ctx.host_r12;
        host_info.host_r13 = ctx.host_r13;

        auto is_host_code_addr = [&](uint64_t addr) -> bool {
            if (addr < 0x10000ull || addr >= 0x0000800000000000ull) return false;
            if (g_rt.host_text_end > g_rt.host_text_start) {
                if (addr >= g_rt.host_text_start && addr < g_rt.host_text_end) return true;
            } else if (g_rt.host_image_end > g_rt.host_image_base) {
                if (addr >= g_rt.host_image_base && addr < g_rt.host_image_end) return true;
            }
            for (uint32_t i = 0u; i < hmc; ++i) {
                const uint64_t b = g_rt.host_modules[i].base_va;
                const uint64_t sz = g_rt.host_modules[i].size;
                if (sz > 0ull && addr >= b && addr < b + sz) return true;
            }
            if (mariachii::hot::GlobalHotLoader().ContainsCodeAddress(static_cast<uintptr_t>(addr), nullptr)) {
                return true;
            }
            return false;
        };

        // Source 0: faulting RIP
        if (ctx.host_rip != 0ull) {
            host_bt[host_bt_cnt++] = {ctx.host_rbp, ctx.host_rip, kHostBtSourceFaultRip, 0u};
        }

        // Source 1: RBP frame-chain walk
        uint32_t rbp_frames = 0u;
        uint64_t fp = ctx.host_rbp;
        uint64_t prev_fp = 0ull;
        while (host_bt_cnt < kMaxHostBacktraceFrames &&
               fp >= 0x10000ull && (fp & 7ull) == 0ull && fp > prev_fp &&
               CanReadHostRangeSafe(reinterpret_cast<const void*>(fp), 16u)) {
            uint64_t next_fp = 0ull;
            uint64_t ret_rip = 0ull;
            std::memcpy(&next_fp, reinterpret_cast<const void*>(fp), 8u);
            std::memcpy(&ret_rip, reinterpret_cast<const void*>(fp + 8ull), 8u);
            if (ret_rip < 0x10000ull || ret_rip >= 0x0000800000000000ull) break;
            const bool known_ranges = (g_rt.host_text_end > g_rt.host_text_start) ||
                                      (g_rt.host_image_end > g_rt.host_image_base) ||
                                      (hmc > 0u);
            if (known_ranges && !is_host_code_addr(ret_rip)) {
                const bool plausible_next = (!ctx.is_jit && next_fp > fp && next_fp - fp <= 0x100000ull &&
                                             (next_fp & 7ull) == 0ull &&
                                             CanReadHostRangeSafe(reinterpret_cast<const void*>(next_fp), 16u));
                if (!plausible_next) break;
            }
            host_bt[host_bt_cnt++] = {fp, ret_rip, kHostBtSourceRbpChain, 0u};
            ++rbp_frames;
            if (next_fp <= fp || next_fp - fp > 0x200000ull) break;
            prev_fp = fp;
            fp = next_fp;
        }

        // Source 2: async-signal-safe stack-scan fallback starting from __builtin_frame_address(0)
        // (NEVER ctx.host_rsi — SignalFaultContext has no host_rsp, and signal handlers don't use SA_ONSTACK!)
        if (rbp_frames == 0u && host_bt_cnt < kMaxHostBacktraceFrames) {
            host_bt_flags |= 1u;
            uintptr_t scan = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
            scan = (scan + 7ull) & ~static_cast<uintptr_t>(7ull);
            const uintptr_t scan_end = scan + 16384u;
            uintptr_t verified_page = 0u;
            uint64_t last_pushed = ctx.host_rip;
            const uint64_t anchor_va = host_info.anchor_runtime_va;
            while (scan < scan_end && host_bt_cnt < kMaxHostBacktraceFrames) {
                const uintptr_t page = scan & ~static_cast<uintptr_t>(4095ull);
                if (page != verified_page) {
                    if (!CanReadHostRangeSafe(reinterpret_cast<const void*>(page), 8u)) {
                        break;
                    }
                    verified_page = page;
                }
                uint64_t val = 0ull;
                std::memcpy(&val, reinterpret_cast<const void*>(scan), 8u);
                if (val != last_pushed && val != anchor_va && is_host_code_addr(val)) {
                    host_bt[host_bt_cnt++] = {0ull, val, kHostBtSourceStackScan, 0u};
                    last_pushed = val;
                }
                scan += 8u;
            }
        }
    }

    return BuildAndFlushBundle(hdr, regs, fbase, fsize, thread_pcs, thread_pc_idx,
                               emit_host ? &host_info : nullptr,
                               emit_host ? host_bt : nullptr,
                               host_bt_cnt, host_bt_flags);
}

} // namespace mariachii::platform::mcrash

#endif // !MARIACHII_PUBLIC_BUILD
