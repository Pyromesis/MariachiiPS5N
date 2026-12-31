// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/cpu_state.h"
#include "platform/mcrash.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace mariachii::platform::mcrash;

struct ParsedBundle {
    McrashFileHeader hdr{};
    McrashRegs regs{};
    bool has_regs = false;
    std::vector<McrashModuleEntry> mods;
    std::vector<McrashCodeWindow> code_wins;
    std::vector<McrashMemProbeHeader> probes;
    std::vector<std::vector<uint8_t>> probe_data;
    std::vector<McrashBtFrame> bt;
    McrashJitPcSection jitp{};
    bool has_jitp = false;
    McrashSvcIpcSectionHeader svci_hdr{};
    std::vector<McrashSvcIpcEntry> svci;
    McrashSvcIpcSectionHeader nipc_hdr{};
    std::vector<McrashSvcIpcEntry> nipc;
    McrashHostInfo host_info{};
    bool has_host = false;
    std::vector<McrashHostModule> host_mods;
    McrashHostBtSectionHeader hbt_hdr{};
    bool has_hbt = false;
    std::vector<McrashHostBtFrame> hbt;
};

bool ReadAndParse(const char* path, ParsedBundle& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(sizeof(McrashFileHeader))) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;

    std::memcpy(&out.hdr, buf.data(), sizeof(McrashFileHeader));
    if (std::memcmp(out.hdr.magic, kMagic, 8) != 0) return false;
    if (out.hdr.version != kFormatVersion) return false;

    size_t pos = out.hdr.header_size;
    for (uint32_t s = 0; s < out.hdr.section_count; ++s) {
        if (pos + sizeof(McrashSectionHeader) > buf.size()) return false;
        McrashSectionHeader sh{};
        std::memcpy(&sh, buf.data() + pos, sizeof(sh));
        pos += sizeof(sh);
        if (pos + sh.size > buf.size()) return false;
        const uint8_t* p = buf.data() + pos;
        pos += sh.size;

        if (std::memcmp(sh.tag, "REGS", 4) == 0 && sh.size >= sizeof(McrashRegs)) {
            std::memcpy(&out.regs, p, sizeof(McrashRegs));
            out.has_regs = true;
        } else if (std::memcmp(sh.tag, "MODS", 4) == 0 && sh.size >= 8u) {
            uint32_t cnt = 0;
            std::memcpy(&cnt, p, 4);
            size_t off = 8u;
            for (uint32_t i = 0; i < cnt && off + sizeof(McrashModuleEntry) <= sh.size; ++i) {
                McrashModuleEntry me{};
                std::memcpy(&me, p + off, sizeof(me));
                off += sizeof(me);
                out.mods.push_back(me);
            }
        } else if (std::memcmp(sh.tag, "CODE", 4) == 0 && sh.size >= 8u) {
            uint32_t cnt = 0;
            std::memcpy(&cnt, p, 4);
            size_t off = 8u;
            for (uint32_t i = 0; i < cnt && off + sizeof(McrashCodeWindow) <= sh.size; ++i) {
                McrashCodeWindow cw{};
                std::memcpy(&cw, p + off, sizeof(cw));
                off += sizeof(cw);
                out.code_wins.push_back(cw);
            }
        } else if (std::memcmp(sh.tag, "MEMP", 4) == 0 && sh.size >= 8u) {
            uint32_t cnt = 0;
            std::memcpy(&cnt, p, 4);
            size_t off = 8u;
            for (uint32_t i = 0; i < cnt && off + sizeof(McrashMemProbeHeader) <= sh.size; ++i) {
                McrashMemProbeHeader ph{};
                std::memcpy(&ph, p + off, sizeof(ph));
                off += sizeof(ph);
                if (off + ph.byte_len > sh.size) return false;
                out.probes.push_back(ph);
                out.probe_data.emplace_back(p + off, p + off + ph.byte_len);
                off += ph.byte_len;
            }
        } else if (std::memcmp(sh.tag, "BT64", 4) == 0 && sh.size >= 8u) {
            uint32_t cnt = 0;
            std::memcpy(&cnt, p, 4);
            size_t off = 8u;
            for (uint32_t i = 0; i < cnt && off + sizeof(McrashBtFrame) <= sh.size; ++i) {
                McrashBtFrame fr{};
                std::memcpy(&fr, p + off, sizeof(fr));
                off += sizeof(fr);
                out.bt.push_back(fr);
            }
        } else if (std::memcmp(sh.tag, "JITP", 4) == 0 && sh.size >= sizeof(McrashJitPcSection)) {
            std::memcpy(&out.jitp, p, sizeof(McrashJitPcSection));
            out.has_jitp = true;
        } else if (std::memcmp(sh.tag, "SVCI", 4) == 0 && sh.size >= sizeof(McrashSvcIpcSectionHeader)) {
            std::memcpy(&out.svci_hdr, p, sizeof(McrashSvcIpcSectionHeader));
            size_t off = sizeof(McrashSvcIpcSectionHeader);
            for (uint32_t i = 0; i < out.svci_hdr.count && off + out.svci_hdr.entry_size <= sh.size; ++i) {
                McrashSvcIpcEntry e{};
                std::memcpy(&e, p + off, sizeof(e));
                off += out.svci_hdr.entry_size;
                out.svci.push_back(e);
            }
        } else if (std::memcmp(sh.tag, "NIPC", 4) == 0 && sh.size >= sizeof(McrashSvcIpcSectionHeader)) {
            std::memcpy(&out.nipc_hdr, p, sizeof(McrashSvcIpcSectionHeader));
            size_t off = sizeof(McrashSvcIpcSectionHeader);
            for (uint32_t i = 0; i < out.nipc_hdr.count && off + out.nipc_hdr.entry_size <= sh.size; ++i) {
                McrashSvcIpcEntry e{};
                std::memcpy(&e, p + off, sizeof(e));
                off += out.nipc_hdr.entry_size;
                out.nipc.push_back(e);
            }
        } else if (std::memcmp(sh.tag, "HOST", 4) == 0 && sh.size >= sizeof(McrashHostInfo)) {
            std::memcpy(&out.host_info, p, sizeof(McrashHostInfo));
            out.has_host = true;
            size_t off = sizeof(McrashHostInfo);
            for (uint32_t i = 0; i < out.host_info.mod_count && off + sizeof(McrashHostModule) <= sh.size; ++i) {
                McrashHostModule hm{};
                std::memcpy(&hm, p + off, sizeof(hm));
                off += sizeof(hm);
                out.host_mods.push_back(hm);
            }
        } else if (std::memcmp(sh.tag, "HBT6", 4) == 0 && sh.size >= sizeof(McrashHostBtSectionHeader)) {
            std::memcpy(&out.hbt_hdr, p, sizeof(McrashHostBtSectionHeader));
            out.has_hbt = true;
            size_t off = sizeof(McrashHostBtSectionHeader);
            for (uint32_t i = 0; i < out.hbt_hdr.count && off + sizeof(McrashHostBtFrame) <= sh.size; ++i) {
                McrashHostBtFrame fr{};
                std::memcpy(&fr, p + off, sizeof(fr));
                off += sizeof(fr);
                out.hbt.push_back(fr);
            }
        }
    }
    return true;
}

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "mcrash_test FAIL at line %d: %s\n", __LINE__, #cond);  \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int EmitAndVerify(const char* out_path, bool keep_file) {
    // Allocate a synthetic sparse guest address space covering code (0x08000000) + stack/TLS (0x08200000)
    // using a 0x08300000-byte PROT_NONE reservation with small RW sub-windows mapped inside!
    constexpr size_t kArenaSize = 0x08300000u;
    uint8_t* arena = static_cast<uint8_t*>(
        ::mmap(nullptr, kArenaSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(arena != MAP_FAILED);

    auto map_rw = [&](uint64_t va, size_t len) -> bool {
        return ::mprotect(arena + va, len, PROT_READ | PROT_WRITE) == 0;
    };
    constexpr uint64_t kMainBase = 0x08004000ull;
    constexpr uint64_t kSdkBase = 0x08100000ull;
    constexpr uint64_t kStackBase = 0x08200000ull;
    constexpr uint64_t kTlsVa = 0x08210000ull;
    constexpr uint64_t kObjVa = 0x08220000ull;

    CHECK(map_rw(kMainBase, 0x10000u));
    CHECK(map_rw(kSdkBase, 0x10000u));
    CHECK(map_rw(kStackBase, 0x4000u));
    CHECK(map_rw(kTlsVa, 0x1000u));
    CHECK(map_rw(kObjVa, 0x1000u));

    // Populate A64 code at main+0x100 (PC), sdk+0x200 (LR with BL main+0x100 at LR-4).
    const uint64_t pc_va = kMainBase + 0x100ull;
    const uint64_t lr_va = kSdkBase + 0x200ull;
    // BL from (lr_va - 4) to pc_va:
    const int64_t bl_diff = (static_cast<int64_t>(pc_va) - static_cast<int64_t>(lr_va - 4ull)) / 4;
    const uint32_t bl_insn = 0x94000000u | (static_cast<uint32_t>(bl_diff) & 0x03FFFFFFu);
    const uint32_t pc_code[4] = {
        0xD503201Fu, // nop
        0xF9400000u, // ldr x0, [x0]
        0xD40004C1u, // svc #0x26 (Break)
        0xD65F03C0u, // ret
    };
    std::memcpy(arena + pc_va, pc_code, sizeof(pc_code));
    std::memcpy(arena + lr_va - 4ull, &bl_insn, 4u);
    const uint32_t ret_insn = 0xD65F03C0u;
    std::memcpy(arena + lr_va, &ret_insn, 4u);

    // Populate stack frame chain + ASCII & UTF-16LE abort strings.
    const uint64_t sp_va = kStackBase + 0x400ull;
    const uint64_t fp0 = sp_va + 0x40ull;
    const uint64_t fp1 = sp_va + 0x80ull;
    const uint64_t lr0 = lr_va;
    const uint64_t lr1 = kMainBase + 0x40ull;
    std::memcpy(arena + fp0, &fp1, 8u);
    std::memcpy(arena + fp0 + 8u, &lr0, 8u);
    const uint64_t zero64 = 0ull;
    std::memcpy(arena + fp1, &zero64, 8u);
    std::memcpy(arena + fp1 + 8u, &lr1, 8u);

    const char* abort_ascii = "FATAL: unimplemented service cmd 999";
    std::memcpy(arena + sp_va + 0x100u, abort_ascii, std::strlen(abort_ascii) + 1u);
    const char* abort_u16_src = "AbortWideMarkerOK";
    for (size_t i = 0; i < std::strlen(abort_u16_src); ++i) {
        arena[sp_va + 0x200u + i * 2u] = static_cast<uint8_t>(abort_u16_src[i]);
        arena[sp_va + 0x200u + i * 2u + 1u] = 0u;
    }
    const char* obj_tag = "GuestObjectPayload";
    std::memcpy(arena + kObjVa, obj_tag, std::strlen(obj_tag) + 1u);

    // 1. Arm session, register modules, simulate PS5 Fat/Slim badge.
    SetOutputPath(out_path);
    BeginSession(0x0100ABCD00001000ull, arena, kArenaSize, "Host-unit");
    CHECK(IsAutoCaptureArmed());
    RegisterModule("main", kMainBase, 0x10000u, 0u, 0x8000u, 0x4000u, 0x4000u);
    RegisterModule("sdk", kSdkBase, 0x10000u, 0u, 0x8000u, 0x4000u, 0x4000u);
    UpdatePresentCount(4242ull);
    UpdateMemoryStats(3150u, 2048u);
    UpdateSimStats(2048u, 145u);

    // 2. Push > 350 SVC/IPC entries to verify 256-entry ring wraparound + sticky notable IPC survival!
    {
        const uint64_t in_a[4] = {0x11u, 0x22u, 0x33u, 0x44u};
        const uint64_t out_a[2] = {0u, 0u};
        // Early stub + failing IPC that MUST survive 350 later successful calls via sticky NIPC ring!
        RecordSvcIpc(RecordKind::Cmif, 2u, 0x30002u, 0u, 0x10005u, 0x000002A2u,
                     kRecordFlagStub | kRecordFlagFailed, in_a, out_a, "acc:u0");
    }
    for (uint32_t i = 0; i < 349u; ++i) {
        const uint64_t in_a[4] = {i, i + 1u, 0u, 0u};
        const uint64_t out_a[2] = {0u, 0u};
        RecordSvcIpc(RecordKind::Svc, i % 6u, 0x30001u, 0x18u, 0u, 0u, 0u, in_a, out_a, nullptr);
    }

    // 3. Push > 80 per-core PCs across cores 0 and 3 to verify 64-entry core PC wraparound.
    for (uint32_t i = 0; i < 85u; ++i) {
        RecordCorePc(0u, kMainBase + static_cast<uint64_t>(i) * 4ull);
        RecordCorePc(3u, kSdkBase + static_cast<uint64_t>(i) * 4ull);
    }

    // 4. Populate CpuState + 80 thread basic-block PCs (> 64 wraparound).
    mariachii::cpu::CpuState st{};
    st.core_id = 1u;
    st.fastmem_base = arena;
    st.pc = pc_va;
    st.sp = sp_va;
    st.tpidr_el0 = 0x12345678ull;
    st.tpidrro_el0 = kTlsVa;
    st.nzcv = 0x60000000u;
    st.x[0] = kObjVa;
    st.x[1] = 0xDEADBEEFull;
    st.x[29] = fp0;
    st.x[30] = lr_va;
    for (uint32_t i = 0; i < 80u; ++i) {
        st.mcrash_pc_ring[st.mcrash_pc_idx & 63u] = kMainBase + static_cast<uint64_t>(i) * 4ull;
        ++st.mcrash_pc_idx;
    }

    const size_t nbytes = CaptureCpuFault(
        FaultKind::FatalSvcBreak, st, 0x30001u, 0ull, 0u,
        (1u << 9) | 162u, // 2162-0001
        0xCAFE0001ull, 4ull);
    CHECK(nbytes > sizeof(McrashFileHeader));

    // Second capture without force_overwrite MUST be skipped by atomic guard.
    CHECK(CaptureCpuFault(FaultKind::BadPc, st) == 0u);

    ParsedBundle pb{};
    CHECK(ReadAndParse(out_path, pb));
    CHECK(pb.hdr.program_id == 0x0100ABCD00001000ull);
    CHECK(pb.hdr.present_count == 4242ull);
    CHECK(pb.hdr.dm_free_mib == 3150u);
    CHECK(pb.hdr.sim_dm_ballast_mib == 2048u);
    CHECK(pb.hdr.sim_gpu_scale_pct == 145u);
    CHECK((pb.hdr.flags & kHeaderFlagFatSlimSim) != 0u);
    CHECK(pb.hdr.fault_kind == static_cast<uint32_t>(FaultKind::FatalSvcBreak));
    CHECK(pb.hdr.svc_break_res == ((1u << 9) | 162u));

    CHECK(pb.has_regs);
    CHECK(pb.regs.pc == pc_va);
    CHECK(pb.regs.x[30] == lr_va);
    CHECK(pb.regs.x[0] == kObjVa);
    CHECK(pb.regs.sp == sp_va);
    CHECK(pb.regs.blk_pc == kMainBase + 79ull * 4ull);

    CHECK(pb.mods.size() == 2u);
    CHECK(std::strcmp(pb.mods[0].name, "main") == 0);
    CHECK(std::strcmp(pb.mods[1].name, "sdk") == 0);

    // Code windows: PC + BlkPc + LR (Callee == PC so deduplicated)
    CHECK(pb.code_wins.size() >= 2u);
    CHECK(pb.code_wins[0].focus_va == pc_va);
    CHECK(pb.code_wins[0].valid_mask != 0ull);

    // Backtrace: 2 frames (fp0 -> lr0, fp1 -> lr1)
    CHECK(pb.bt.size() == 2u);
    CHECK(pb.bt[0].lr == lr0);
    CHECK(pb.bt[1].lr == lr1);

    // Probes: SP, FP, TLS, X0 should be readable; unmapped X1 must NOT crash or appear
    bool found_sp = false, found_x0 = false, found_x1 = false;
    for (size_t i = 0; i < pb.probes.size(); ++i) {
        if (std::strcmp(pb.probes[i].label, "SP") == 0) found_sp = true;
        if (std::strcmp(pb.probes[i].label, "X0") == 0) found_x0 = true;
        if (std::strcmp(pb.probes[i].label, "X1") == 0) found_x1 = true;
    }
    CHECK(found_sp);
    CHECK(found_x0);
    CHECK(!found_x1);

    // Ring wraparound: 350 pushed -> 256 kept, seq 95..350 strictly chronological!
    CHECK(pb.svci_hdr.total_seq == 350ull);
    CHECK(pb.svci.size() == kSvcIpcRingSize);
    CHECK(pb.svci.front().seq == 95ull);
    CHECK(pb.svci.back().seq == 350ull);
    for (size_t i = 1; i < pb.svci.size(); ++i) {
        CHECK(pb.svci[i].seq == pb.svci[i - 1].seq + 1ull);
    }

    // Sticky notable ring preserved the early acc:u0 stub/fail call!
    CHECK(pb.nipc.size() == 1u);
    CHECK(std::strcmp(pb.nipc[0].service_name, "acc:u0") == 0);
    CHECK((pb.nipc[0].flags & kRecordFlagStub) != 0u);
    CHECK(pb.nipc[0].result == 0x000002A2u);

    // JIT PC ring wraparound check
    CHECK(pb.has_jitp);
    CHECK(pb.jitp.thread_write_idx == 80u);
    CHECK(pb.jitp.thread_pcs[79u & 63u] == kMainBase + 79ull * 4ull);
    CHECK(pb.jitp.core_write_idx[0] == 85u);
    CHECK(pb.jitp.core_pcs[0][84u & 63u] == kMainBase + 84ull * 4ull);
    CHECK(pb.jitp.core_write_idx[3] == 85u);
    CHECK(pb.jitp.core_pcs[3][84u & 63u] == kSdkBase + 84ull * 4ull);

    // 5. Also verify async-signal-safe CaptureSignalFault pinned-register reconstruction!
    if (!keep_file) {
        std::string sig_path = std::string(out_path) + ".sig";
        SetOutputPath(sig_path.c_str());
        BeginSession(0x0100123400005678ull, arena, kArenaSize, "Host-sig");
        RegisterModule("main", kMainBase, 0x10000u, 0u, 0x8000u, 0x4000u, 0x4000u);
        st.jit_flags = 0x4000u; // packed Z flag? Let's test round-trip with known x86 flags.
        SignalFaultContext sctx{};
        sctx.fault_kind = FaultKind::UnmappedGva;
        sctx.signal_num = 11;
        sctx.is_jit = true;
        sctx.fault_gva = 0x20ull;
        sctx.host_rip = 0x7FFF00001234ull;
        sctx.fastmem_base = arena;
        sctx.fastmem_size = kArenaSize;
        sctx.jit_cpu_state = &st;
        sctx.host_rbx = 0x1111ull; // X0
        sctx.host_rbp = 0x2222ull; // X1
        sctx.host_r12 = 0x3333ull; // X2
        sctx.host_r13 = 0x4444ull; // X3
        sctx.host_r11 = 0x8888ull; // X8
        sctx.host_r9 = 0x1919ull;  // X19
        sctx.host_rdi = fp0;       // X29 (FP)
        sctx.host_rsi = sp_va;     // SP
        CHECK(CaptureSignalFault(sctx) > sizeof(McrashFileHeader));
        ParsedBundle spb{};
        CHECK(ReadAndParse(sig_path.c_str(), spb));
        CHECK((spb.hdr.flags & kHeaderFlagIsJit) != 0u);
        CHECK(spb.hdr.fault_kind == static_cast<uint32_t>(FaultKind::UnmappedGva));
        CHECK(spb.hdr.fault_gva == 0x20ull);
        CHECK(spb.regs.x[0] == 0x1111ull);
        CHECK(spb.regs.x[1] == 0x2222ull);
        CHECK(spb.regs.x[2] == 0x3333ull);
        CHECK(spb.regs.x[3] == 0x4444ull);
        CHECK(spb.regs.x[8] == 0x8888ull);
        CHECK(spb.regs.x[19] == 0x1919ull);
        CHECK(spb.regs.x[29] == fp0);
        CHECK(spb.regs.sp == sp_va);
        CHECK(spb.regs.pc == kMainBase + 79ull * 4ull); // promoted from mcrash_pc_ring!
        std::filesystem::remove(sig_path);
        std::filesystem::remove(out_path);
    }

    EndSession();
    CHECK(!IsAutoCaptureArmed());
    ::munmap(arena, kArenaSize);
    return 0;
}

extern "C" __attribute__((used, noinline)) void mcrash_test_host_outer() {
    __asm__ volatile("" ::: "memory");
}

extern "C" __attribute__((used, noinline)) void mcrash_test_host_inner() {
    __asm__ volatile("nop" ::: "memory");
}

extern "C" __attribute__((used, noinline)) void mcrash_test_host_fault_site() {
    __asm__ volatile("nop; nop" ::: "memory");
}

__attribute__((noinline)) size_t InvokeHostSignalStackScan(const uint8_t* fbase, size_t fsize,
                                                            uint64_t fault_rip) {
    volatile uint64_t caller_marker = reinterpret_cast<uint64_t>(&mcrash_test_host_outer) + 1ull;
    (void)caller_marker;
    SignalFaultContext sctx{};
    sctx.fault_kind = FaultKind::SigSegv;
    sctx.signal_num = 11;
    sctx.is_jit = false;
    sctx.fault_gva = 0xDEADBEEFull;
    sctx.host_rip = fault_rip;
    sctx.fastmem_base = fbase;
    sctx.fastmem_size = fsize;
    sctx.host_rbp = 0ull; // Force stack-scan fallback!
    sctx.host_rsi = 0x1234ull; // Not RSP — must never be dereferenced as stack!
    return CaptureSignalFault(sctx);
}

int EmitAndVerifyHostSignal(const char* out_path, bool keep_file) {
    // 1. Test jit=0 host signal fault with HOST + HBT6 (RBP frame-chain walk + anchor + GPRs).
    SetOutputPath(out_path);
    BeginSession(0x0100ABCD00002000ull, nullptr, 0u, "Host-sig-cpp");
    CHECK(IsAutoCaptureArmed());

    const uint64_t fault_rip = reinterpret_cast<uint64_t>(&mcrash_test_host_fault_site) + 1ull;
    const uint64_t inner_va = reinterpret_cast<uint64_t>(&mcrash_test_host_inner);
    const uint64_t outer_va = reinterpret_cast<uint64_t>(&mcrash_test_host_outer);

    struct alignas(16) FakeFramePair {
        uint64_t frame0[2];
        uint64_t frame1[2];
    } frames{};
    frames.frame1[0] = 0ull;
    frames.frame1[1] = outer_va;
    frames.frame0[0] = reinterpret_cast<uint64_t>(frames.frame1);
    frames.frame0[1] = inner_va;

    SignalFaultContext sctx{};
    sctx.fault_kind = FaultKind::SigSegv;
    sctx.signal_num = 11;
    sctx.is_jit = false;
    sctx.fault_gva = 0x0ull;
    sctx.host_rip = fault_rip;
    sctx.esr_or_reason = 1u;
    sctx.host_rbp = reinterpret_cast<uint64_t>(frames.frame0);
    sctx.host_rbx = 0xAAAABBBBCCCCDDDDull;
    sctx.host_rdi = 0x1111222233334444ull;
    sctx.host_rsi = 0x5555666677778888ull;
    sctx.host_r9  = 0x9999000011112222ull;
    sctx.host_r11 = 0x3333444455556666ull;
    sctx.host_r12 = 0x777788889999AAAAull;
    sctx.host_r13 = 0xBBBBCCCCDDDDEEEEull;

    const size_t nbytes = CaptureSignalFault(sctx);
    CHECK(nbytes > sizeof(McrashFileHeader));

    ParsedBundle pb{};
    CHECK(ReadAndParse(out_path, pb));
    CHECK((pb.hdr.flags & kHeaderFlagIsJit) == 0u);
    CHECK((pb.hdr.flags & kHeaderFlagHostBuild) != 0u);
    CHECK(pb.hdr.host_rip == fault_rip);
    CHECK(pb.has_host);
    CHECK(pb.host_info.version == 1u);
    CHECK((pb.host_info.flags & kHostInfoFlagHasAnchor) != 0u);
    CHECK((pb.host_info.flags & kHostInfoFlagHasHostRegs) != 0u);
    CHECK(std::strcmp(pb.host_info.anchor_symbol, "mariachii_mcrash_host_anchor") == 0);
    CHECK(pb.host_info.anchor_runtime_va == reinterpret_cast<uint64_t>(&mariachii_mcrash_host_anchor));
    CHECK(pb.host_info.image_base != 0ull);
    CHECK(pb.host_info.image_end > pb.host_info.image_base);
    CHECK(pb.host_info.anchor_runtime_va >= pb.host_info.image_base);
    CHECK(pb.host_info.anchor_runtime_va < pb.host_info.image_end);
    CHECK(pb.host_info.host_rbp == sctx.host_rbp);
    CHECK(pb.host_info.host_rbx == sctx.host_rbx);
    CHECK(pb.host_info.host_rdi == sctx.host_rdi);
    CHECK(pb.host_info.host_rsi == sctx.host_rsi);
    CHECK(pb.host_info.host_r13 == sctx.host_r13);
    CHECK(pb.host_mods.size() == pb.host_info.mod_count);

    CHECK(pb.has_hbt);
    CHECK(pb.hbt.size() >= 3u);
    CHECK(pb.hbt[0].source == kHostBtSourceFaultRip);
    CHECK(pb.hbt[0].rip == fault_rip);
    CHECK(pb.hbt[1].source == kHostBtSourceRbpChain);
    CHECK(pb.hbt[1].fp == reinterpret_cast<uint64_t>(frames.frame0));
    CHECK(pb.hbt[1].rip == inner_va);
    CHECK(pb.hbt[2].source == kHostBtSourceRbpChain);
    CHECK(pb.hbt[2].fp == reinterpret_cast<uint64_t>(frames.frame1));
    CHECK(pb.hbt[2].rip == outer_va);

    if (keep_file) {
        EndSession();
        return 0;
    }

    // 2. Test stack-scan fallback when host_rbp == 0 (and host_rsi is bogus non-stack address).
    std::string scan_path = std::string(out_path) + ".scan";
    SetOutputPath(scan_path.c_str());
    BeginSession(0x0100ABCD00002001ull, nullptr, 0u, "Host-sig-scan");
    CHECK(InvokeHostSignalStackScan(nullptr, 0u, fault_rip) > sizeof(McrashFileHeader));

    ParsedBundle spb{};
    CHECK(ReadAndParse(scan_path.c_str(), spb));
    CHECK(spb.has_host);
    CHECK(spb.has_hbt);
    CHECK((spb.hbt_hdr.flags & 1u) != 0u);
    CHECK(spb.hbt.size() >= 2u);
    CHECK(spb.hbt[0].source == kHostBtSourceFaultRip);
    CHECK(spb.hbt[0].rip == fault_rip);
    bool found_scan = false;
    for (size_t i = 1u; i < spb.hbt.size(); ++i) {
        if (spb.hbt[i].source == kHostBtSourceStackScan && spb.hbt[i].fp == 0ull && spb.hbt[i].rip != 0ull) {
            found_scan = true;
            break;
        }
    }
    CHECK(found_scan);

    std::filesystem::remove(scan_path);
    std::filesystem::remove(out_path);
    EndSession();
    return 0;
}

int EmitAndVerifyDeepAbortCallers(const char* out_path) {
    constexpr size_t kArenaSize = 0x08300000u;
    uint8_t* arena = static_cast<uint8_t*>(
        ::mmap(nullptr, kArenaSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(arena != MAP_FAILED);
    auto map_rw = [&](uint64_t va, size_t len) -> bool {
        return ::mprotect(arena + va, len, PROT_READ | PROT_WRITE) == 0;
    };
    constexpr uint64_t kSdkBase = 0x08100000ull;
    constexpr uint64_t kStackBase = 0x08200000ull;
    CHECK(map_rw(kSdkBase, 0x10000u));
    CHECK(map_rw(kStackBase, 0x4000u));

    const uint32_t nop = 0xD503201Fu;
    for (uint64_t off = 0; off < 0x10000u; off += 4u) {
        std::memcpy(arena + kSdkBase + off, &nop, 4u);
    }

    // Build a 6-frame chain where depth 1..3 are clustered abort thunks (+0x200, +0x220, +0x240)
    // and depth 4..5 are distant real callers (+0x3000, +0x5000). Deduplication must keep the
    // clustered thunks in one BT_CALLER_0 window and still capture both distant callers.
    const uint64_t lrs[6] = {
        kSdkBase + 0x100ull,
        kSdkBase + 0x200ull,
        kSdkBase + 0x220ull,
        kSdkBase + 0x240ull,
        kSdkBase + 0x3000ull,
        kSdkBase + 0x5000ull,
    };
    const uint64_t sp_va = kStackBase + 0x200ull;
    for (int i = 0; i < 6; ++i) {
        const uint64_t fp = sp_va + static_cast<uint64_t>(i) * 0x40ull;
        const uint64_t next_fp = (i + 1 < 6) ? (sp_va + static_cast<uint64_t>(i + 1) * 0x40ull) : 0ull;
        std::memcpy(arena + fp, &next_fp, 8u);
        std::memcpy(arena + fp + 8u, &lrs[i], 8u);
    }

    SetOutputPath(out_path);
    BeginSession(0x0100ABCD00004000ull, arena, kArenaSize, "Host-deep-bt");
    RegisterModule("sdk", kSdkBase, 0x10000u, 0u, 0x10000u, 0u, 0u);
    mariachii::cpu::CpuState st{};
    st.core_id = 0u;
    st.fastmem_base = arena;
    st.pc = kSdkBase + 0x080ull;
    st.sp = sp_va;
    st.x[29] = sp_va;
    st.x[30] = lrs[0];
    CHECK(CaptureCpuFault(FaultKind::FatalSvcBreak, st, 0x30001u) > sizeof(McrashFileHeader));

    ParsedBundle pb{};
    CHECK(ReadAndParse(out_path, pb));
    bool saw_thunk0 = false, saw_thunk_dup = false, saw_caller4 = false, saw_caller5 = false;
    for (const auto& w : pb.code_wins) {
        if (w.kind >= 4u) {
            if (w.focus_va == lrs[1]) saw_thunk0 = true;
            if (w.focus_va == lrs[2] || w.focus_va == lrs[3]) saw_thunk_dup = true;
            if (w.focus_va == lrs[4]) saw_caller4 = true;
            if (w.focus_va == lrs[5]) saw_caller5 = true;
        }
    }
    CHECK(saw_thunk0);
    CHECK(!saw_thunk_dup);
    CHECK(saw_caller4);
    CHECK(saw_caller5);

    std::filesystem::remove(out_path);
    EndSession();
    ::munmap(arena, kArenaSize);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) {
        return EmitAndVerify(argv[2], true);
    }
    if (argc == 3 && std::strcmp(argv[1], "--emit-host") == 0) {
        return EmitAndVerifyHostSignal(argv[2], true);
    }
    char tmp_path[128]{};
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_mcrash_unit_%d.mcrash", static_cast<int>(::getpid()));
    int rc = EmitAndVerify(tmp_path, false);
    if (rc != 0) return rc;
    char host_path[128]{};
    std::snprintf(host_path, sizeof(host_path), "/tmp/mariachii_mcrash_host_%d.mcrash", static_cast<int>(::getpid()));
    rc = EmitAndVerifyHostSignal(host_path, false);
    if (rc != 0) return rc;
    char deep_path[128]{};
    std::snprintf(deep_path, sizeof(deep_path), "/tmp/mariachii_mcrash_deep_%d.mcrash", static_cast<int>(::getpid()));
    rc = EmitAndVerifyDeepAbortCallers(deep_path);
    if (rc == 0) {
        std::printf("mcrash_test: PASS (256-SVC wraparound, 64-notable sticky IPC, 64-PC ring, deep BT caller windows, signal-safe pinned regs + HOST/HBT6)\n");
    }
    return rc;
}
