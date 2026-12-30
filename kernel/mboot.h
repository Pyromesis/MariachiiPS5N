// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <span>
#include <string>
#include <vector>

namespace mariachii::kernel {

#ifdef MARIACHII_PUBLIC_BUILD

// Public builds compile out all .mboot trace recording structures and symbols.
class MbootRecorder {
public:
    bool IsRecording() const { return false; }
};

#else

constexpr char kMbootMagic[8] = {'M', 'B', 'O', 'O', 'T', '0', '0', '1'};
constexpr uint32_t kMbootVersion = 2u; // same container magic, extended SendSyncRequest payload
enum class ServiceKind : uint32_t;

constexpr uint32_t kMbootFlagTruncated = 1u << 0;
constexpr uint32_t kMbootFlagHasGpfifo = 1u << 1;

constexpr uint16_t kMbootEvDomain     = 1u << 0;
constexpr uint16_t kMbootEvTipc       = 1u << 1;
constexpr uint16_t kMbootEvNvIoctl    = 1u << 2;
constexpr uint16_t kMbootEvAllowError = 1u << 3;

constexpr uint32_t kMbootMaxEvents = 65536u;
constexpr size_t kMbootMaxPayloadBytes = 12u << 20;
constexpr size_t kMbootMaxInBufBytes = 4096u;
constexpr size_t kMbootMaxGpfifoSampleEntries = 32u;

struct MbootHeader {
    char magic[8] = {'M', 'B', 'O', 'O', 'T', '0', '0', '1'};
    uint32_t version = kMbootVersion;
    uint32_t flags = 0u;
    uint8_t program_id_class = 0x04u; // 0x04 = NX2, 0x01 = Switch 1 (never raw commercial Program ID)
    uint8_t reserved[3]{};
    uint32_t event_count = 0u;
    uint64_t anon_title_hash = 0ull;  // irreversible salted hash (never raw commercial Program ID)
    uint64_t target_presents = 0ull;
    uint64_t total_gpfifo_checks = 0ull;
    uint64_t total_unmapped_gpfifo = 0ull;
    uint64_t total_fatal_errors = 0ull;
    char build_rev[32]{};
};
static_assert(sizeof(MbootHeader) == 96, "MbootHeader layout must stay 96 bytes");

enum class MbootEventKind : uint16_t {
    ConnectPort      = 1,
    CloseHandle      = 2,
    SendSyncRequest  = 3,
    CpuMemoryUnmap   = 4,
    GpfifoValidate   = 5,
    PresentMilestone = 6,
    VaProbe          = 7,
};

enum class MbootPostKind : uint8_t {
    None        = 0,
    NvOpen      = 1,
    NvIoctl     = 2,
    Nx2GpuReg   = 3,
    Nx2GsvObj   = 4,
    AudOutOpen  = 5,
};

struct MbootInBuf {
    uint8_t desc_type = 0u; // 0 = A (send), 1 = X (static send)
    uint8_t desc_idx = 0u;
    std::vector<uint8_t> data;
};

struct MbootGpfifoEntry {
    uint64_t gva = 0ull;
    uint64_t len = 0ull;
    uint64_t expected_cva = 0ull;
};

struct MbootPostAssert {
    MbootPostKind kind = MbootPostKind::None;
    uint32_t rec_id = 0u;         // nv_fd / nvmap_handle / nx2:gpu handle / nx2:gsv obj id
    uint32_t aux0 = 0u;           // expected nv_err / gsv cmd / audout channels
    uint32_t aux1 = 0u;           // ioctl_code / audout sample_rate
    uint64_t gpu_va = 0ull;       // mapped GPU VA or shim va_end
    uint64_t expected_cva = 0ull; // expected translated CPU VA
    std::vector<uint8_t> out_prefix;
    std::vector<uint8_t> inl_prefix;
};

struct MbootReplyCheck {
    uint32_t mask = 0;
    uint32_t value = 0;
    uint64_t digest = 0;
    uint8_t copies = 0;
    uint8_t words = 0;

    bool operator==(const MbootReplyCheck&) const = default;
};

struct MbootEvent {
    MbootEventKind kind = MbootEventKind::ConnectPort;
    uint16_t flags = 0u;
    uint32_t seq_index = 0u;
    uint32_t session_handle = 0u;
    uint32_t aux0 = 0u; // ServiceKind / domain_obj_id / nv_fd
    uint32_t aux1 = 0u; // cmd_id / ioctl_code
    uint64_t expected_rc = 0ull;

    // ConnectPort
    std::string port_name;
    uint32_t rec_out_handle = 0u;

    // SendSyncRequest
    uint32_t expected_ipc_res = 0u;
    std::vector<uint32_t> tls_in; // 0..64 words (trailing zeros omitted)
    std::vector<MbootInBuf> in_bufs;
    std::vector<uint32_t> rec_out_handles;
    std::vector<uint32_t> rec_out_domain_objs;
    MbootPostAssert post{};
    MbootReplyCheck reply{};

    // CpuMemoryUnmap / VaProbe / PresentMilestone
    uint64_t addr0 = 0ull; // cpu_va / gpu_va / present_seq
    uint64_t addr1 = 0ull; // size / expected_cva / rt_va
    uint64_t addr2 = 0ull; // 0 / expected_contig / expected_rt_cva
    uint32_t meta0 = 0u;   // swap_interval
    uint32_t meta1 = 0u;   // req_hz
    uint32_t meta2 = 0u;   // shown_size
    uint32_t meta3 = 0u;   // flags

    // GpfifoValidate
    std::vector<MbootGpfifoEntry> gpfifo_entries;
};

struct MbootTrace {
    MbootHeader header{};
    std::vector<MbootEvent> events;
};

// Views into the 64-word TLS reply, valid until the next IPC call.
struct MbootReply {
    uint32_t result = 0;
    uint32_t copies = 0;
    std::span<const uint32_t> handles;
    std::span<const uint32_t> data;
    std::span<const uint32_t> objects;
};

const char* DecodeMbootReply(const MbootEvent& ev, const uint32_t* tls, MbootReply& reply);
MbootReplyCheck CheckMbootReply(const MbootEvent& ev, ServiceKind service, const MbootReply& reply,
                               std::span<const uint8_t> out, std::span<const uint8_t> inl);

uint64_t AnonProgramHash(uint64_t program_id);

bool SerializeMboot(const MbootTrace& trace, std::vector<uint8_t>& out,
                    bool compress_zstd = true, std::string* err = nullptr);
bool DeserializeMboot(const uint8_t* data, size_t size, MbootTrace& out,
                      std::string* err = nullptr);
bool SaveMbootFile(const std::string& path, const MbootTrace& trace,
                   bool compress_zstd = true, std::string* err = nullptr);
bool LoadMbootFile(const std::string& path, MbootTrace& out,
                   std::string* err = nullptr);

class MbootRecorder {
public:
    MbootRecorder();
    ~MbootRecorder();

    void Start(uint64_t program_id, uint32_t max_presents, const char* build_rev);
    void Stop();
    void Clear();

    bool IsRecording() const { return recording_.load(std::memory_order_acquire); }
    bool HasTrace() const;

    void RecordConnectPort(const char* name, uint64_t rc, uint32_t out_handle);
    void RecordCloseHandle(uint32_t handle, uint64_t rc);
    void RecordCpuMemoryUnmap(uint64_t cpu_va, uint64_t size);
    void RecordGpfifoValidate(uint32_t nv_fd, const MbootGpfifoEntry* entries, size_t count,
                              uint32_t total_entries_checked, uint32_t unmapped_count);
    void RecordPresentMilestone(uint64_t present_seq, uint64_t rt_va, uint64_t expected_rt_cva,
                                uint32_t swap_interval, uint32_t req_hz,
                                uint32_t shown_size, uint32_t flags);
    void RecordSendSyncRequest(MbootEvent&& ev, ServiceKind service, const uint32_t* tls);

    bool ExportCompressed(std::vector<uint8_t>& out, std::string* err = nullptr);
    std::string StatusJson(uint32_t armed_presents) const;

private:
    bool CanAppendLocked(size_t extra_bytes);

    mutable pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::atomic<bool> recording_{false};
    uint32_t max_presents_ = 180u;
    size_t approx_payload_bytes_ = 0u;
    MbootTrace trace_{};
};

#endif // MARIACHII_PUBLIC_BUILD

} // namespace mariachii::kernel
