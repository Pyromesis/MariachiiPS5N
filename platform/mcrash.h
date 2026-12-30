// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"

#include <cstddef>
#include <cstdint>

namespace mariachii::platform::mcrash {

inline constexpr char kMagic[8] = {'M', 'C', 'R', 'S', 'H', '0', '0', '1'};
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kMaxModules = 32u;
inline constexpr uint32_t kSvcIpcRingSize = 256u;
inline constexpr uint32_t kNotableIpcRingSize = 64u;
inline constexpr uint32_t kJitPcRingSize = 64u;
inline constexpr uint32_t kMaxCores = 8u;
inline constexpr uint32_t kMaxBacktraceFrames = 32u;
inline constexpr uint32_t kMaxHostModules = 32u;
inline constexpr uint32_t kMaxHostBacktraceFrames = 32u;
inline constexpr uint32_t kCodeWindowWords = 64u;

inline constexpr const char* kDefaultPs5Path = "/data/mariachii/latest.mcrash";

enum class FaultKind : uint32_t {
    Unknown = 0,
    SigSegv = 1,
    SigBus = 2,
    SigIll = 3,
    SigFpe = 4,
    UnmappedGva = 5,
    BadPc = 6,
    InvalidInsn = 7,
    FatalSvcBreak = 8,
    FatalAbort = 9,
    GpuHang = 10,
};

enum class RecordKind : uint16_t {
    Svc = 0,
    Cmif = 1,
    Tipc = 2,
    Domain = 3,
    Control = 4,
    NvIoctl = 5,
};

inline constexpr uint16_t kRecordFlagStub = 1u << 0;
inline constexpr uint16_t kRecordFlagFailed = 1u << 1;
inline constexpr uint16_t kRecordFlagFastSvc = 1u << 2;

inline constexpr uint32_t kHeaderFlagIsJit = 1u << 0;
inline constexpr uint32_t kHeaderFlagFatSlimSim = 1u << 1;
inline constexpr uint32_t kHeaderFlagHostBuild = 1u << 2;

struct McrashFileHeader {
    char magic[8]{};
    uint32_t version = kFormatVersion;
    uint32_t header_size = 0;
    uint32_t section_count = 0;
    uint32_t flags = 0;
    uint64_t program_id = 0;
    uint64_t timestamp_ns = 0;
    uint64_t present_count = 0;
    uint32_t dm_free_mib = 0;
    uint32_t dm_largest_mib = 0;
    uint32_t sim_dm_ballast_mib = 0;
    uint32_t sim_gpu_scale_pct = 100u;
    uint32_t fault_kind = 0;
    uint32_t signal_num = 0;
    uint32_t core_id = 0;
    uint32_t thread_handle = 0;
    uint64_t fault_gva = 0;
    uint64_t host_rip = 0;
    uint64_t esr_or_reason = 0;
    uint32_t svc_break_res = 0;
    uint32_t reserved0 = 0;
    uint64_t svc_break_info1 = 0;
    uint64_t svc_break_info2 = 0;
    char git_rev[24]{};
    char build_tag[24]{};
};
static_assert(sizeof(McrashFileHeader) == 0xB0);

struct McrashSectionHeader {
    char tag[4]{};
    uint32_t size = 0;
};
static_assert(sizeof(McrashSectionHeader) == 8);

struct McrashRegs {
    uint64_t x[31]{};
    uint64_t sp = 0;
    uint64_t pc = 0;
    uint64_t blk_pc = 0;
    uint64_t tpidr_el0 = 0;
    uint64_t tpidrro_el0 = 0;
    uint32_t nzcv = 0;
    uint32_t fpcr = 0;
    uint32_t fpsr = 0;
    uint32_t rsb_idx = 0;
    uint64_t rsb_guest[16]{};
};
static_assert(sizeof(McrashRegs) == 0x1B0);

struct McrashModuleEntry {
    char name[32]{};
    uint64_t base_va = 0;
    uint64_t size = 0;
    uint32_t text_offset = 0;
    uint32_t text_size = 0;
    uint32_t ro_size = 0;
    uint32_t data_size = 0;
};
static_assert(sizeof(McrashModuleEntry) == 64);

struct McrashCodeWindow {
    uint32_t kind = 0;       // 0=PC, 1=LR, 2=Callee, 3=BlkPc
    uint32_t word_count = 0; // <= kCodeWindowWords
    uint64_t base_va = 0;
    uint64_t focus_va = 0;
    uint64_t valid_mask = 0; // bit i == 1 => words[i] valid
    uint32_t words[kCodeWindowWords]{};
};
static_assert(sizeof(McrashCodeWindow) == 288);

struct McrashMemProbeHeader {
    char label[16]{};
    uint64_t base_va = 0;
    uint64_t focus_va = 0;
    uint32_t byte_len = 0;
    uint32_t flags = 0; // bit0=readable
};
static_assert(sizeof(McrashMemProbeHeader) == 40);

struct McrashBtFrame {
    uint64_t fp = 0;
    uint64_t lr = 0;
};
static_assert(sizeof(McrashBtFrame) == 16);

inline constexpr uint32_t kHostInfoFlagHasAnchor = 1u << 0;
inline constexpr uint32_t kHostInfoFlagHasHotSlot = 1u << 1;
inline constexpr uint32_t kHostInfoFlagHasHostRegs = 1u << 2;

inline constexpr uint32_t kHostBtSourceFaultRip = 0u;
inline constexpr uint32_t kHostBtSourceRbpChain = 1u;
inline constexpr uint32_t kHostBtSourceStackScan = 2u;

struct McrashHostInfo {
    uint32_t version = 1u;
    uint32_t flags = 0u;
    uint64_t image_base = 0ull;
    uint64_t image_end = 0ull;
    uint64_t anchor_runtime_va = 0ull;
    uint64_t hot_rx_base = 0ull;
    uint32_t hot_slot = 0u;
    uint32_t hot_gen = 0u;
    uint32_t hot_offset = 0u;
    uint32_t mod_count = 0u;
    uint64_t host_rbp = 0ull;
    uint64_t host_rdi = 0ull;
    uint64_t host_rsi = 0ull;
    uint64_t host_rbx = 0ull;
    uint64_t host_r9 = 0ull;
    uint64_t host_r11 = 0ull;
    uint64_t host_r12 = 0ull;
    uint64_t host_r13 = 0ull;
    char anchor_symbol[64]{};
};
static_assert(sizeof(McrashHostInfo) == 184);

struct McrashHostModule {
    char name[64]{};
    uint64_t base_va = 0ull;
    uint64_t size = 0ull;
};
static_assert(sizeof(McrashHostModule) == 80);

struct McrashHostBtSectionHeader {
    uint32_t count = 0u;
    uint32_t flags = 0u;
};
static_assert(sizeof(McrashHostBtSectionHeader) == 8);

struct McrashHostBtFrame {
    uint64_t fp = 0ull;
    uint64_t rip = 0ull;
    uint32_t source = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(McrashHostBtFrame) == 24);

struct McrashJitPcSection {
    uint32_t thread_write_idx = 0;
    uint32_t core_count = kMaxCores;
    uint64_t thread_pcs[kJitPcRingSize]{};
    uint32_t core_write_idx[kMaxCores]{};
    uint64_t core_pcs[kMaxCores][kJitPcRingSize]{};
};
static_assert(sizeof(McrashJitPcSection) == 8 + kJitPcRingSize * 8 + kMaxCores * 4 + kMaxCores * kJitPcRingSize * 8);

struct McrashSvcIpcEntry {
    uint64_t seq = 0;
    uint64_t timestamp_ns = 0;
    uint64_t present_count = 0;
    uint32_t core_id = 0;
    uint32_t thread_handle = 0;
    uint16_t kind = 0;
    uint16_t flags = 0;
    uint32_t svc_or_cmd_id = 0;
    uint32_t handle_or_obj = 0;
    uint32_t result = 0;
    uint64_t in_args[4]{};
    uint64_t out_args[2]{};
    char service_name[16]{};
};
static_assert(sizeof(McrashSvcIpcEntry) == 112);

struct McrashSvcIpcSectionHeader {
    uint64_t total_seq = 0;
    uint32_t count = 0;
    uint32_t entry_size = sizeof(McrashSvcIpcEntry);
};
static_assert(sizeof(McrashSvcIpcSectionHeader) == 16);

struct SignalFaultContext {
    FaultKind fault_kind = FaultKind::SigSegv;
    int signal_num = 0;
    bool is_jit = false;
    uint64_t fault_gva = 0;
    uint64_t host_rip = 0;
    uint64_t esr_or_reason = 0;
    const uint8_t* fastmem_base = nullptr;
    size_t fastmem_size = 0;
    const void* jit_cpu_state = nullptr; // valid when is_jit == true
    // Pinned host x86-64 GPRs from ucontext when is_jit == true:
    uint64_t host_rbx = 0; // X0
    uint64_t host_rbp = 0; // X1
    uint64_t host_r12 = 0; // X2
    uint64_t host_r13 = 0; // X3
    uint64_t host_r11 = 0; // X8
    uint64_t host_r9 = 0;  // X19
    uint64_t host_rdi = 0; // X29 (FP)
    uint64_t host_rsi = 0; // SP
};

#ifdef MARIACHII_PUBLIC_BUILD

inline void BeginSession(uint64_t, const uint8_t*, size_t, const char* = nullptr) {}
inline void UpdateProgramId(uint64_t) {}
inline void EndSession() {}
inline void SetOutputPath(const char*) {}
inline void SetPendingCrashesDir(const char*) {}
inline const char* OutputPath() { return ""; }
inline bool IsAutoCaptureArmed() { return false; }
inline void RegisterModule(const char*, uint64_t, uint64_t, uint32_t = 0, uint32_t = 0, uint32_t = 0, uint32_t = 0) {}
inline void UpdatePresentCount(uint64_t) {}
inline void UpdateMemoryStats(uint32_t, uint32_t) {}
inline void UpdateSimStats(uint32_t, uint32_t) {}
inline void RecordCorePc(uint32_t, uint64_t) {}
inline void RecordSvcIpc(RecordKind, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint16_t,
                         const uint64_t[4], const uint64_t[2], const char* = nullptr) {}
inline size_t CaptureCpuFault(FaultKind, const cpu::CpuState&, uint32_t = 0, uint64_t = 0,
                              uint64_t = 0, uint32_t = 0, uint64_t = 0, uint64_t = 0,
                              bool = false) { return 0; }
inline size_t CaptureSignalFault(const SignalFaultContext&) { return 0; }

#else

void BeginSession(uint64_t program_id, const uint8_t* fastmem_base, size_t fastmem_size,
                  const char* build_tag = nullptr);
void UpdateProgramId(uint64_t program_id);
void EndSession();
void SetOutputPath(const char* path);
#ifdef MARIACHII_TESTER_BUILD
void SetPendingCrashesDir(const char* dir);
#else
inline void SetPendingCrashesDir(const char*) {}
#endif
const char* OutputPath();
bool IsAutoCaptureArmed();

void RegisterModule(const char* name, uint64_t base_va, uint64_t size,
                    uint32_t text_offset = 0, uint32_t text_size = 0,
                    uint32_t ro_size = 0, uint32_t data_size = 0);

void UpdatePresentCount(uint64_t present_count);
void UpdateMemoryStats(uint32_t dm_free_mib, uint32_t dm_largest_mib);
void UpdateSimStats(uint32_t sim_dm_ballast_mib, uint32_t sim_gpu_scale_pct);

// Lockless per-core recent JIT PC recorder (zero thread_local).
void RecordCorePc(uint32_t core_id, uint64_t pc);

// Lockless 256-entry SVC/IPC ring + 64-entry notable (stub/failed) IPC ring (zero thread_local).
void RecordSvcIpc(RecordKind kind, uint32_t core_id, uint32_t thread_handle,
                  uint32_t svc_or_cmd_id, uint32_t handle_or_obj, uint32_t result,
                  uint16_t flags, const uint64_t in_args[4], const uint64_t out_args[2],
                  const char* service_name = nullptr);

// Capture a .mcrash bundle from a CpuState (svcBreak, BadPc, InvalidInsn, FatalAbort).
// Returns total bytes written (>0 on success, 0 if skipped/failed).
size_t CaptureCpuFault(FaultKind fault_kind, const cpu::CpuState& state,
                       uint32_t thread_handle = 0, uint64_t fault_gva = 0,
                       uint64_t esr_or_reason = 0, uint32_t svc_break_res = 0,
                       uint64_t svc_break_info1 = 0, uint64_t svc_break_info2 = 0,
                       bool force_overwrite = false);

// 100% async-signal-safe capture invoked directly from SigsegvHandler (SIGSEGV/SIGBUS/SIGILL/SIGFPE).
// Returns total bytes written (>0 on success, 0 if skipped/failed).
size_t CaptureSignalFault(const SignalFaultContext& ctx);

extern "C" void mariachii_mcrash_host_anchor();

#endif

} // namespace mariachii::platform::mcrash
