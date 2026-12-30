// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Layer 6A Offline Deterministic Boot-to-Title Choreography Replayer (`mariachii-boot-trace`).
// Replays recorded MBOOT001 (.mboot / .mboot.zst) boot traces directly against kernel::IpcHle
// in-memory on Linux (zero ROMs, zero CPU JIT, zero Vulkan, zero PS5 hardware).

#include "kernel/ipc_hle.h"
#include "kernel/mboot.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fnmatch.h>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace mariachii::kernel;

namespace {

constexpr uint32_t kSfciMagic = 0x49434653u;
constexpr uint32_t kSfcoMagic = 0x4F434653u;
// Demand-zero sparse 512 GiB reservation (0 RSS until touched; covers full 39-bit guest VA space).
constexpr size_t kScratchFastmemBytes = 512ull << 30;
constexpr uint64_t kScratchArenaLimit = 16ull << 20;
constexpr uint64_t kTlsVa = 0x00100000ull;
constexpr uint64_t kPortNameVa = 0x00101000ull;
constexpr uint64_t kBufArenaBase = 0x00200000ull;
constexpr uint64_t kBufSlotStride = 0x00080000ull; // 512 KiB per rewritten descriptor slot
constexpr uint64_t kBufSlotMaxLen = 0x00040000ull; // 256 KiB cap per scratch receive buffer

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v = 0u;
    std::memcpy(&v, p, 4u);
    return v;
}

uint64_t ReadU64(const uint8_t* p) {
    uint64_t v = 0ull;
    std::memcpy(&v, p, 8u);
    return v;
}

void WriteU32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4u); }
void WriteU64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8u); }

void EncodeABDesc(uint32_t* dst3, uint64_t addr, uint64_t sz, uint32_t old_flags) {
    dst3[0] = static_cast<uint32_t>(sz & 0xFFFFFFFFull);
    dst3[1] = static_cast<uint32_t>(addr & 0xFFFFFFFFull);
    const uint32_t hi32 = static_cast<uint32_t>((addr >> 32) & 0xFu);
    const uint32_t hi36 = static_cast<uint32_t>((addr >> 36) & 0x7u);
    const uint32_t sz_hi = static_cast<uint32_t>((sz >> 32) & 0xFu);
    dst3[2] = (old_flags & 0x3u) | (hi36 << 2) | (sz_hi << 24) | (hi32 << 28);
}

void EncodeXDesc(uint32_t* dst2, uint64_t addr, uint64_t sz, uint32_t old_w0) {
    const uint32_t hi32 = static_cast<uint32_t>((addr >> 32) & 0xFu);
    const uint32_t hi36 = static_cast<uint32_t>((addr >> 36) & 0x7u);
    dst2[0] = (old_w0 & 0x3Fu) | (hi36 << 6) | (hi32 << 12) |
              (static_cast<uint32_t>(sz & 0xFFFFu) << 16);
    dst2[1] = static_cast<uint32_t>(addr & 0xFFFFFFFFull);
}

void EncodeCDesc(uint32_t* dst2, uint64_t addr, uint64_t sz) {
    dst2[0] = static_cast<uint32_t>(addr & 0xFFFFFFFFull);
    dst2[1] = static_cast<uint32_t>((addr >> 32) & 0xFFFFu) |
              (static_cast<uint32_t>(sz & 0xFFFFu) << 16);
}

uint64_t DecodeABSize(const uint32_t* d3) {
    return static_cast<uint64_t>(d3[0]) | (static_cast<uint64_t>((d3[2] >> 24) & 0xFu) << 32);
}

struct ReplayResult {
    std::string id;
    std::string path;
    bool ok = false;
    uint32_t events_replayed = 0u;
    uint32_t total_events = 0u;
    uint32_t unresolved_audio = 0u;
    uint32_t unresolved_storage = 0u;
    uint32_t untracked_closes = 0u;
    uint32_t hid_transfer_waived = 0u;
    uint32_t hid_buffer_waived = 0u;
    uint32_t hid_style_checks = 0u;
    IpcHle::HidDefaultStats hid_defaults{};
    uint64_t gpfifo_entries_checked = 0ull;
    uint64_t present_milestones = 0ull;
    int32_t fail_event_index = -1;
    double elapsed_ms = 0.0;
    std::string error;

    uint32_t Waived() const {
        return unresolved_audio + unresolved_storage + untracked_closes + hid_transfer_waived + hid_buffer_waived;
    }
};

// No microkernel is attached to this fixture. Only waive InvalidHandle for
// complete requests that rely on its buffer reads or transfer-memory table.
bool IsMissingHidFixture(const MbootEvent& ev, const MbootReply& reply) {
    if (ev.flags || ev.aux0 != static_cast<uint32_t>(ServiceKind::Hid) || ev.expected_rc ||
        ev.expected_ipc_res || ev.post.kind != MbootPostKind::None || reply.result != 0xE401u ||
        !reply.data.empty() || !reply.handles.empty() || !reply.objects.empty()) return false;
    const auto word = [&](size_t pos) { return pos < ev.tls_in.size() ? ev.tls_in[pos] : 0u; };
    if (word(8) != kSfciMagic || word(10) != ev.aux1) return false;
    if (ev.aux1 == 206) {
        if (word(0) != (6u | (2u << 16)) || (word(1) & 0x80003FFFu) != 10 || ev.in_bufs.size() != 2)
            return false;
        const auto& handles = ev.in_bufs[0];
        const auto& values = ev.in_bufs[1];
        const auto bytes = handles.data.size();
        return handles.desc_type == 1 && handles.desc_idx == 0 && values.desc_type == 1 &&
               values.desc_idx == 1 && bytes && !(bytes % 4) &&
               bytes / 4 <= 2 * mariachii::platform::kMaxControllers &&
               bytes == word(2) >> 16 && values.data.size() == word(4) >> 16 &&
               values.data.size() == bytes / 4 * sizeof(pad::Vibration);
    }
    if (word(0) != 6 || !(word(1) >> 31) || word(2) != 3 || !word(5) || !ev.in_bufs.empty()) return false;
    const auto words = word(1) & 0x3FFFu;
    return (ev.aux1 == 3110 && words == 12 && word(14) == 0x4000 && !word(15)) ||
           (ev.aux1 == 3139 && words == 16 && word(18) == pad::Pointer::kTransferSize && !word(19));
}

// Legacy traces filtered the audio manager's cmd 4 along with renderer updates.
// Only allow the resulting device queries with their original output shapes.
bool IsLegacyAudioGap(const MbootEvent& ev) {
    if (ev.aux0 != static_cast<uint32_t>(ServiceKind::AudRen) || ev.flags || ev.tls_in.empty() ||
        ev.expected_ipc_res || !ev.rec_out_domain_objs.empty() || ev.post.kind != MbootPostKind::None) return false;
    const uint32_t type = ev.tls_in[0] & 0xFFFFu;
    if (type == 2u) return ev.aux1 == 0u && ev.expected_rc == 0xF601u && ev.rec_out_handles.empty();
    const auto sf = std::find(ev.tls_in.begin(), ev.tls_in.end(), kSfciMagic);
    if (ev.expected_rc || ev.tls_in.end() - sf < 3 || sf[2] != ev.aux1) return false;
    if (type == 7u) return ev.aux1 == 3u && ev.rec_out_handles.empty();
    if (type != 6u) return false;
    switch (ev.aux1) {
    case 5: case 6: case 7: case 8: case 13: case 14: case 19: case 20:
        return ev.rec_out_handles.empty();
    case 11: case 12: case 17:
        return ev.rec_out_handles.size() == 1 && ev.rec_out_handles.front() != 0;
    default:
        return false;
    }
}

// Self-tests can corrupt one returned word after the service runs, before validation.
struct ReplyFault {
    uint32_t event = UINT32_MAX;
    uint32_t word = 0;
    uint32_t bits = 0;
};

ReplayResult ReplayMbootTrace(const std::string& id, const std::string& path, const MbootTrace& trace,
                             ReplyFault fault = {}) {
    ReplayResult res{};
    res.id = id;
    res.path = path;
    res.total_events = static_cast<uint32_t>(trace.events.size());
    const auto t0 = std::chrono::steady_clock::now();

    struct FastmemArena {
        uint8_t* ptr = nullptr;
        size_t len = 0u;
        FastmemArena() {
            void* m = mmap(nullptr, kScratchFastmemBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (m != MAP_FAILED) {
                ptr = static_cast<uint8_t*>(m);
                len = kScratchFastmemBytes;
            }
        }
        ~FastmemArena() {
            if (ptr != nullptr) munmap(ptr, len);
        }
        uint8_t* data() const { return ptr; }
    } fastmem;
    if (fastmem.data() == nullptr) {
        res.error = "failed to reserve sparse scratch fastmem";
        return res;
    }
    auto ipc = std::make_unique<IpcHle>();
    ipc->Init(fastmem.data(), nullptr, nullptr, nullptr, nullptr);
    const uint64_t synth_pid = (static_cast<uint64_t>(trace.header.program_id_class) << 56) | 0x00100000000000ull;
    ipc->SetProgramId(synth_pid);

    std::unordered_map<uint32_t, uint32_t> handle_map;
    // Session handles can be reused while a clone still owns the domain.
    struct ReplayDomain {
        ServiceKind service;
        std::unordered_map<uint32_t, uint32_t> objects; // recorded ID -> live ID
    };
    std::unordered_map<uint32_t, std::shared_ptr<ReplayDomain>> domains;
    std::optional<uint32_t> hid_styles;
    std::unordered_map<uint32_t, uint32_t> nv_fd_map;
    std::unordered_map<uint32_t, uint32_t> nvmap_map;
    std::unordered_map<uint32_t, uint32_t> gpu_reg_map;
    std::unordered_map<uint32_t, uint32_t> gsv_obj_map;

    auto map_nvmap = [&](uint32_t rec_h) -> uint32_t {
        if (rec_h == 0u) return 0u;
        auto it = nvmap_map.find(rec_h);
        return (it != nvmap_map.end()) ? it->second : rec_h;
    };
    auto map_gpu_reg = [&](uint32_t rec_h) -> uint32_t {
        if (rec_h == 0u) return 0u;
        auto it = gpu_reg_map.find(rec_h);
        return (it != gpu_reg_map.end()) ? it->second : rec_h;
    };
    auto map_gsv_obj = [&](uint32_t rec_id) -> uint32_t {
        if (rec_id == 0u) return 0u;
        auto it = gsv_obj_map.find(rec_id);
        return (it != gsv_obj_map.end()) ? it->second : rec_id;
    };

    auto fail = [&](uint32_t idx, const std::string& msg) -> ReplayResult {
        const auto t1 = std::chrono::steady_clock::now();
        res.ok = false;
        res.fail_event_index = static_cast<int32_t>(idx);
        res.error = msg;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.hid_defaults = ipc->SnapshotHidDefaults();
        ipc->Shutdown();
        return res;
    };

    for (uint32_t i = 0u; i < trace.events.size(); ++i) {
        const auto& ev = trace.events[i];
        ++res.events_replayed;

        switch (ev.kind) {
        case MbootEventKind::ConnectPort: {
            std::memset(fastmem.data() + kPortNameVa, 0, 64u);
            const size_t n = std::min<size_t>(ev.port_name.size(), 63u);
            std::memcpy(fastmem.data() + kPortNameVa, ev.port_name.data(), n);
            uint32_t live_h = 0u;
            const uint64_t rc = ipc->ConnectToNamedPort(&live_h, kPortNameVa);
            if (rc != ev.expected_rc) {
                return fail(i, "ConnectPort(\"" + ev.port_name + "\") rc mismatch: got=0x" +
                                   std::to_string(rc) + " expected=0x" + std::to_string(ev.expected_rc));
            }
            if ((ev.rec_out_handle == 0) != (live_h == 0)) return fail(i, "port handle mismatch");
            if (live_h != 0u) {
                handle_map[ev.rec_out_handle] = live_h;
            }
            break;
        }
        case MbootEventKind::CloseHandle: {
            auto it = handle_map.find(ev.session_handle);
            if (it != handle_map.end()) {
                const uint32_t live_h = it->second;
                if (ipc->CloseHandle(live_h) != ev.expected_rc) return fail(i, "CloseHandle result mismatch");
                handle_map.erase(it);
                domains.erase(live_h);
            } else {
                // CloseHandle is recorded even for services outside the capture filter.
                if (ev.expected_rc || ev.session_handle <= 0x10000u ||
                    ev.session_handle >= 0x10000u + IpcHle::kMaxHandles) return fail(i, "invalid untracked close");
                ++res.untracked_closes;
            }
            break;
        }
        case MbootEventKind::CpuMemoryUnmap: {
            ipc->OnCpuMemoryUnmap(ev.addr0, ev.addr1);
            break;
        }
        case MbootEventKind::VaProbe: {
            uint64_t contig = 0ull;
            const uint64_t cva = ipc->TestTranslateGpuVaSpanIpc(ev.addr0, &contig);
            if (cva != ev.addr1) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "VaProbe(gva=0x%llx) cva mismatch: got=0x%llx expected=0x%llx",
                              static_cast<unsigned long long>(ev.addr0),
                              static_cast<unsigned long long>(cva),
                              static_cast<unsigned long long>(ev.addr1));
                return fail(i, msg);
            }
            if (ev.addr2 != 0ull && contig != ev.addr2) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "VaProbe(gva=0x%llx) contig mismatch: got=0x%llx expected=0x%llx",
                              static_cast<unsigned long long>(ev.addr0),
                              static_cast<unsigned long long>(contig),
                              static_cast<unsigned long long>(ev.addr2));
                return fail(i, msg);
            }
            break;
        }
        case MbootEventKind::GpfifoValidate: {
            for (size_t ei = 0u; ei < ev.gpfifo_entries.size(); ++ei) {
                const auto& ge = ev.gpfifo_entries[ei];
                ++res.gpfifo_entries_checked;
                if (ge.expected_cva == 0ull) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "GpfifoValidate entry %zu had unmapped GVA=0x%llx at capture time",
                                  ei, static_cast<unsigned long long>(ge.gva));
                    return fail(i, msg);
                }
                uint64_t off = 0ull;
                uint64_t first_cva = 0ull;
                while (off < ge.len) {
                    uint64_t contig = 0ull;
                    const uint64_t cva = ipc->TestTranslateGpuVaSpanIpc(ge.gva + off, &contig);
                    if (cva == 0ull || contig == 0ull) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "GpfifoValidate unmapped span at gva=0x%llx+0x%llx (len=0x%llx expected_cva=0x%llx)",
                                      static_cast<unsigned long long>(ge.gva),
                                      static_cast<unsigned long long>(off),
                                      static_cast<unsigned long long>(ge.len),
                                      static_cast<unsigned long long>(ge.expected_cva));
                        return fail(i, msg);
                    }
                    if (off == 0ull) first_cva = cva;
                    off += std::min<uint64_t>(contig, ge.len - off);
                }
                if (first_cva != ge.expected_cva) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "GpfifoValidate cva mismatch at gva=0x%llx: got=0x%llx expected=0x%llx",
                                  static_cast<unsigned long long>(ge.gva),
                                  static_cast<unsigned long long>(first_cva),
                                  static_cast<unsigned long long>(ge.expected_cva));
                    return fail(i, msg);
                }
            }
            // The recorder counts unmapped spans even after its sample fills.
            if (ev.aux1 != 0u) return fail(i, "GpfifoValidate recorded unmapped spans outside the sample");
            break;
        }
        case MbootEventKind::PresentMilestone: {
            ++res.present_milestones;
            if (ev.addr1 != 0ull && ev.addr2 != 0ull) {
                const uint64_t live_rt_cva = ipc->TestTranslateGpuVa(ev.addr1);
                if (live_rt_cva != ev.addr2) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "PresentMilestone #%llu rt_va=0x%llx cva mismatch: got=0x%llx expected=0x%llx",
                                  static_cast<unsigned long long>(ev.addr0),
                                  static_cast<unsigned long long>(ev.addr1),
                                  static_cast<unsigned long long>(live_rt_cva),
                                  static_cast<unsigned long long>(ev.addr2));
                    return fail(i, msg);
                }
            }
            break;
        }
        case MbootEventKind::SendSyncRequest: {
            auto hit = handle_map.find(ev.session_handle);
            if (hit == handle_map.end()) {
                if (trace.header.version != 1 || !IsLegacyAudioGap(ev)) return fail(i, "unresolved IPC session");
                ++res.unresolved_audio;
                continue;
            }
            const uint32_t live_sess = hit->second;
            auto* tls = reinterpret_cast<uint32_t*>(fastmem.data() + kTlsVa);
            std::memset(tls, 0, 256u);
            const size_t nw = std::min<size_t>(ev.tls_in.size(), 64u);
            if (nw > 0u) std::memcpy(tls, ev.tls_in.data(), nw * 4u);

            const uint32_t msg_type = tls[0] & 0xFFFFu;
            const bool is_tipc = (msg_type >= 16u);
            const bool is_domain = (ev.flags & kMbootEvDomain) != 0u;
            std::shared_ptr<ReplayDomain> domain;
            if (is_domain) {
                const auto it = domains.find(live_sess);
                if (it == domains.end()) return fail(i, "unresolved IPC domain");
                domain = it->second;
            }
            const auto service = is_domain ? domain->service : static_cast<ServiceKind>(ev.aux0);
            const uint32_t num_x = (tls[0] >> 16) & 0xFu;
            const uint32_t num_a = (tls[0] >> 20) & 0xFu;
            const uint32_t num_b = (tls[0] >> 24) & 0xFu;
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;

            uint32_t w = 2u;
            if ((tls[1] >> 31) & 1u) {
                const uint32_t sh = tls[w++];
                if (sh & 1u) w += 2u;
                const uint32_t nc = (sh >> 1) & 0xFu;
                const uint32_t nm = (sh >> 5) & 0xFu;
                // Remap any passed copy/move handles inside incoming TLS.
                for (uint32_t hi = 0u; hi < nc + nm && w + hi < 64u; ++hi) {
                    auto h2 = handle_map.find(tls[w + hi]);
                    if (h2 != handle_map.end()) tls[w + hi] = h2->second;
                }
                w += nc + nm;
            }
            const uint32_t x_off = w;
            const uint32_t a_off = x_off + num_x * 2u;
            const uint32_t b_off = a_off + num_a * 3u;
            const uint32_t w_off = b_off + num_b * 3u;
            const uint32_t raw_off = w_off + num_w * 3u;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            const uint32_t c_off = raw_off + raw_words;

            // Rewrite all A/B/X/W/C descriptors into safe scratch slots inside our 16 MiB fastmem.
            uint32_t next_slot = 0u;
            auto alloc_slot = [&](uint64_t req_sz, uint64_t* out_sz) -> uint64_t {
                const uint64_t sz = std::min<uint64_t>(req_sz, kBufSlotMaxLen);
                const uint64_t va = kBufArenaBase + static_cast<uint64_t>(next_slot++) * kBufSlotStride;
                if (va + kBufSlotMaxLen <= kScratchArenaLimit && sz > 0ull) {
                    std::memset(fastmem.data() + va, 0, static_cast<size_t>(sz));
                }
                if (out_sz) *out_sz = sz;
                return va;
            };

            uint64_t a_addrs[16]{};
            uint64_t a_sizes[16]{};
            uint64_t b_addrs[16]{};
            uint64_t b_sizes[16]{};
            uint64_t c_addrs[16]{};
            uint64_t c_sizes[16]{};
            uint64_t x_addrs[16]{};
            uint64_t x_sizes[16]{};

            for (uint32_t xi = 0u; xi < num_x && x_off + xi * 2u + 1u < 64u; ++xi) {
                const uint32_t old_w0 = tls[x_off + xi * 2u];
                const uint64_t rsz = static_cast<uint64_t>((old_w0 >> 16) & 0xFFFFu);
                if (rsz > 0ull) {
                    x_addrs[xi] = alloc_slot(rsz, &x_sizes[xi]);
                    EncodeXDesc(&tls[x_off + xi * 2u], x_addrs[xi], x_sizes[xi], old_w0);
                }
            }
            for (uint32_t ai = 0u; ai < num_a && a_off + ai * 3u + 2u < 64u; ++ai) {
                const uint64_t rsz = DecodeABSize(&tls[a_off + ai * 3u]);
                if (rsz > 0ull) {
                    a_addrs[ai] = alloc_slot(rsz, &a_sizes[ai]);
                    EncodeABDesc(&tls[a_off + ai * 3u], a_addrs[ai], a_sizes[ai], tls[a_off + ai * 3u + 2u]);
                }
            }
            for (uint32_t bi = 0u; bi < num_b && b_off + bi * 3u + 2u < 64u; ++bi) {
                const uint64_t rsz = DecodeABSize(&tls[b_off + bi * 3u]);
                if (rsz > 0ull) {
                    b_addrs[bi] = alloc_slot(rsz, &b_sizes[bi]);
                    EncodeABDesc(&tls[b_off + bi * 3u], b_addrs[bi], b_sizes[bi], tls[b_off + bi * 3u + 2u]);
                }
            }
            for (uint32_t wi = 0u; wi < num_w && w_off + wi * 3u + 2u < 64u; ++wi) {
                const uint64_t rsz = DecodeABSize(&tls[w_off + wi * 3u]);
                if (rsz > 0ull) {
                    uint64_t wsz = 0ull;
                    const uint64_t wva = alloc_slot(rsz, &wsz);
                    EncodeABDesc(&tls[w_off + wi * 3u], wva, wsz, tls[w_off + wi * 3u + 2u]);
                }
            }
            for (uint32_t ci = 0u; ci < num_c && c_off + ci * 2u + 1u < 64u; ++ci) {
                const uint64_t rsz = static_cast<uint64_t>((tls[c_off + ci * 2u + 1u] >> 16) & 0xFFFFu);
                if (rsz > 0ull) {
                    c_addrs[ci] = alloc_slot(rsz, &c_sizes[ci]);
                    EncodeCDesc(&tls[c_off + ci * 2u], c_addrs[ci], c_sizes[ci]);
                }
            }

            // Populate recorded A / X input buffer payloads into their rewritten scratch slots.
            for (const auto& ib : ev.in_bufs) {
                if (ib.desc_type == 0u && ib.desc_idx < num_a && a_addrs[ib.desc_idx] != 0ull) {
                    const size_t n = std::min<size_t>(ib.data.size(), static_cast<size_t>(a_sizes[ib.desc_idx]));
                    if (n > 0u) std::memcpy(fastmem.data() + a_addrs[ib.desc_idx], ib.data.data(), n);
                } else if (ib.desc_type == 1u && ib.desc_idx < num_x && x_addrs[ib.desc_idx] != 0ull) {
                    const size_t n = std::min<size_t>(ib.data.size(), static_cast<size_t>(x_sizes[ib.desc_idx]));
                    if (n > 0u) std::memcpy(fastmem.data() + x_addrs[ib.desc_idx], ib.data.data(), n);
                }
            }

            // Remap domain object IDs, nvdrv fds/nvmap handles, and nx2:gpu/gsv object IDs in incoming payloads.
            uint32_t cmif_cmd = 0u;
            uint32_t nv_io = 0u;
            std::optional<uint32_t> set_styles;
            bool get_styles = false;
            if (!is_tipc && (msg_type == 4u || msg_type == 6u)) {
                uint32_t sp = 0u;
                for (uint32_t k = raw_off; k + 3u < 64u; ++k) {
                    if (tls[k] == kSfciMagic) { sp = k; break; }
                }
                if (sp == 0u && is_domain) {
                    // DomainClose (domain_cmd == 2): remap closing domain object ID.
                    const uint32_t dw = (raw_off + 3u) & ~3u;
                    if (dw + 4u <= 64u && (tls[dw] & 0xFFu) == 2u) {
                        const uint32_t rec_dom = tls[dw + 1u];
                        auto dit = domain->objects.find(rec_dom);
                        if (dit != domain->objects.end()) {
                            tls[dw + 1u] = dit->second;
                            domain->objects.erase(dit);
                        }
                    }
                }
                if (sp != 0u) {
                    cmif_cmd = tls[sp + 2u];
                    if (is_domain && sp >= 4u) {
                        const uint32_t rec_dom = tls[sp - 3u];
                        auto dit = domain->objects.find(rec_dom);
                        if (dit == domain->objects.end()) {
                            // The v1 applet polling filter could omit IStorage::Open.
                            // Never dispatch a missing accessor as an unrelated root object.
                            const bool read = cmif_cmd == 11u && tls[0] >> 16 == 0x100u && num_c == 1 &&
                                              ev.in_bufs.empty();
                            const bool write = cmif_cmd == 10u && tls[0] >> 16 == 0x11u && !num_c &&
                                               ev.in_bufs.size() == 1 && ev.in_bufs[0].desc_type == 1 &&
                                               ev.in_bufs[0].desc_idx == 0;
                            if (trace.header.version != 1 || service != ServiceKind::Am ||
                                rec_dom < 2 || ev.aux0 != rec_dom || ev.aux1 != cmif_cmd || msg_type != 6 ||
                                (!read && !write) || ev.expected_rc || ev.expected_ipc_res ||
                                !ev.rec_out_handles.empty() || !ev.rec_out_domain_objs.empty() ||
                                ev.post.kind != MbootPostKind::None) return fail(i, "unresolved domain object");
                            ++res.unresolved_storage;
                            continue;
                        }
                        tls[sp - 3u] = dit->second;
                    }
                    const bool hid = service == ServiceKind::Hid &&
                                     (!is_domain || (sp >= 4u && tls[sp - 3u] == 1u));
                    if (hid && cmif_cmd == 100) {
                        // A trailing zero can be omitted from the capture, but
                        // the raw section and domain payload must include it.
                        if (sp + 4u >= 64u || sp + 4u >= raw_off + raw_words ||
                            (is_domain && (tls[sp - 4u] >> 16) < 5u * sizeof(uint32_t)))
                            return fail(i, "missing HID style input");
                        set_styles = tls[sp + 4u];
                    }
                    get_styles = hid && cmif_cmd == 101;
                    const bool is_nvdrv = (!is_domain && ev.aux0 == static_cast<uint32_t>(ServiceKind::NvDrv)) ||
                                          ((ev.flags & kMbootEvNvIoctl) != 0u);
                    if (is_nvdrv && (cmif_cmd == 1u || cmif_cmd == 2u || cmif_cmd == 4u || cmif_cmd == 11u || cmif_cmd == 12u) &&
                        sp + 4u < 64u) {
                        auto fit = nv_fd_map.find(tls[sp + 4u]);
                        if (fit != nv_fd_map.end()) tls[sp + 4u] = fit->second;
                        if ((cmif_cmd == 1u || cmif_cmd == 11u || cmif_cmd == 12u) && sp + 5u < 64u) {
                            nv_io = tls[sp + 5u] & 0xFFFFu;
                            uint8_t* in_ptr = (num_a > 0u && a_addrs[0] != 0ull) ? (fastmem.data() + a_addrs[0])
                                            : ((num_x > 0u && x_addrs[0] != 0ull) ? (fastmem.data() + x_addrs[0]) : nullptr);
                            const uint64_t in_len = (num_a > 0u && a_addrs[0] != 0ull) ? a_sizes[0]
                                                  : ((num_x > 0u && x_addrs[0] != 0ull) ? x_sizes[0] : 0ull);
                            if (in_ptr != nullptr) {
                                if ((nv_io == 0x0104u || nv_io == 0x0105u || nv_io == 0x0109u) && in_len >= 4u) {
                                    WriteU32(in_ptr, map_nvmap(ReadU32(in_ptr)));
                                } else if (nv_io == 0x4106u && in_len >= 12u) {
                                    WriteU32(in_ptr + 8u, map_nvmap(ReadU32(in_ptr + 8u)));
                                } else if (nv_io == 0x4114u && in_len >= 20u) {
                                    for (size_t off = 0u; off + 20u <= in_len; off += 20u) {
                                        WriteU32(in_ptr + off + 4u, map_nvmap(ReadU32(in_ptr + off + 4u)));
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (is_tipc) {
                const uint32_t tcmd = msg_type - 16u;
                if (ev.aux0 == static_cast<uint32_t>(ServiceKind::Nx2Gpu)) {
                    if (tcmd == 102u && raw_off < 64u) tls[raw_off] = map_gpu_reg(tls[raw_off]);
                    else if (tcmd == 211u && raw_off + 5u < 64u) tls[raw_off + 5u] = map_gpu_reg(tls[raw_off + 5u]);
                } else if (ev.aux0 == static_cast<uint32_t>(ServiceKind::Nx2Gsv)) {
                    if ((tcmd == 112u || tcmd == 114u || tcmd == 423u || tcmd == 426u ||
                         tcmd == 427u || tcmd == 428u || tcmd == 912u || tcmd == 961u ||
                         tcmd == 361u || tcmd == 861u) && raw_off < 64u) {
                        tls[raw_off] = map_gsv_obj(tls[raw_off]);
                    } else if ((tcmd == 429u || tcmd == 911u || tcmd == 1211u) && raw_off + 17u < 64u) {
                        tls[raw_off + 17u] = map_gsv_obj(tls[raw_off + 17u]);
                    }
                }
            }

            // Execute against live IpcHle!
            const uint64_t live_rc = ipc->SendSyncRequest(live_sess, kTlsVa);
            if (fault.event == i && fault.word < 64u) tls[fault.word] ^= fault.bits;
            const uint64_t want_rc = ev.expected_rc;
            if (live_rc != want_rc) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "SendSyncRequest(svc/dom=%u cmd=0x%x mt=%u) SVC rc mismatch: got=0x%llx expected=0x%llx",
                              ev.aux0, ev.aux1, msg_type,
                              static_cast<unsigned long long>(live_rc),
                              static_cast<unsigned long long>(want_rc));
                return fail(i, msg);
            }

            MbootReply reply;
            if (const char* err = DecodeMbootReply(ev, tls, reply)) {
                return fail(i, std::string(err) + " (svc/dom=" + std::to_string(ev.aux0) +
                                   " cmd=" + std::to_string(ev.aux1) + ")");
            }
            if (reply.handles.size() != ev.rec_out_handles.size()) return fail(i, "handle count mismatch");
            if (reply.objects.size() != ev.rec_out_domain_objs.size()) return fail(i, "domain object count mismatch");
            if (msg_type == 2u || msg_type == 15u) {
                // Older recorders can attach service-specific metadata to a close.
                // Only the session status and the empty reply apply here.
                if (live_rc != 0xF601u || ev.expected_ipc_res || reply.result ||
                    !reply.handles.empty() || !reply.objects.empty() || !reply.data.empty() ||
                    (trace.header.version >= 2 && ev.reply != MbootReplyCheck{}))
                    return fail(i, "invalid session close reply");
                break;
            }
            const uint32_t live_ipc_res = reply.result;
            const bool missing_fixture = live_ipc_res != ev.expected_ipc_res && cmif_cmd == ev.aux1 &&
                                         IsMissingHidFixture(ev, reply);
            if (live_ipc_res != ev.expected_ipc_res && !missing_fixture) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "SendSyncRequest(svc/dom=%u cmd=0x%x) IPC result mismatch: got=0x%x expected=0x%x",
                              ev.aux0, ev.aux1, live_ipc_res, ev.expected_ipc_res);
                return fail(i, msg);
            }

            if (set_styles && !live_ipc_res) hid_styles = set_styles;
            if (get_styles && !live_ipc_res && hid_styles) {
                if (reply.data.empty() || reply.data.front() != *hid_styles)
                    return fail(i, "HID 101 style mask disagrees with the last successful HID 100");
                ++res.hid_style_checks;
            }
            for (size_t hi = 0; hi < reply.handles.size(); ++hi) {
                // A denied TIPC GetService reserves a null move-handle slot.
                if (msg_type == 17u && ev.aux0 == static_cast<uint32_t>(ServiceKind::Sm) &&
                    live_ipc_res == 0x1015u && !ev.rec_out_handles[hi] && !reply.handles[hi]) continue;
                if (!ev.rec_out_handles[hi] || !reply.handles[hi]) return fail(i, "null outgoing handle");
                handle_map[ev.rec_out_handles[hi]] = reply.handles[hi];
            }
            if ((msg_type == 5u || msg_type == 7u) && !live_ipc_res) {
                if (ev.aux1 == 0u && !is_domain) {
                    domain = std::make_shared<ReplayDomain>();
                    domain->service = service;
                    domains[live_sess] = domain;
                } else if ((ev.aux1 == 2u || ev.aux1 == 4u) && is_domain && reply.handles.size() == 1) {
                    domains[reply.handles[0]] = domain;
                }
            }
            for (size_t di = 0; di < reply.objects.size(); ++di) {
                if (!ev.rec_out_domain_objs[di] || !reply.objects[di]) return fail(i, "null domain object");
                if (!domain) return fail(i, "object outside IPC domain");
                domain->objects[ev.rec_out_domain_objs[di]] = reply.objects[di];
            }

            // Verify post-condition assertions.
            std::span<const uint8_t> stable_out, stable_inl;
            switch (ev.post.kind) {
            case MbootPostKind::None:
                break;
            case MbootPostKind::NvOpen: {
                if (reply.data.size() < 2u) return fail(i, "missing nvdrv Open result");
                const uint32_t live_fd = reply.data[0];
                const uint32_t live_err = reply.data[1];
                if (live_err != ev.post.aux0) {
                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "nvdrv Open error mismatch: got=%u expected=%u",
                                  live_err, ev.post.aux0);
                    return fail(i, msg);
                }
                if (ev.post.rec_id != 0u && live_fd != 0u) nv_fd_map[ev.post.rec_id] = live_fd;
                break;
            }
            case MbootPostKind::NvIoctl: {
                if (reply.data.empty()) return fail(i, "missing nvdrv ioctl result");
                const uint32_t live_err = reply.data[0];
                if (live_err != ev.post.aux0) {
                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "nvdrv ioctl 0x%04x error mismatch: got=%u expected=%u",
                                  ev.post.aux1, live_err, ev.post.aux0);
                    return fail(i, msg);
                }
                const uint64_t live_out_va = (num_b >= 1u && b_addrs[0] != 0ull) ? b_addrs[0]
                                           : ((num_c >= 1u && c_addrs[0] != 0ull) ? c_addrs[0] : 0ull);
                const uint64_t live_out_sz = (num_b >= 1u && b_addrs[0] != 0ull) ? b_sizes[0]
                                           : ((num_c >= 1u && c_addrs[0] != 0ull) ? c_sizes[0] : 0ull);
                uint64_t live_inl_va = 0ull, live_inl_sz = 0ull;
                if (cmif_cmd == 12u) {
                    if (num_b >= 2u && b_addrs[1] != 0ull) { live_inl_va = b_addrs[1]; live_inl_sz = b_sizes[1]; }
                    else if (num_c >= 2u && c_addrs[1] != 0ull) { live_inl_va = c_addrs[1]; live_inl_sz = c_sizes[1]; }
                    else if (num_c == 1u && num_b >= 1u && c_addrs[0] != 0ull) { live_inl_va = c_addrs[0]; live_inl_sz = c_sizes[0]; }
                }

                const uint32_t io = ev.post.aux1;
                if (io == 0x0101u && ev.post.rec_id != 0u && live_out_va != 0ull && live_out_sz >= 8u) {
                    const uint32_t live_h = ReadU32(fastmem.data() + live_out_va + 4u);
                    if (live_h == 0u) return fail(i, "NVMAP_IOC_CREATE returned handle=0");
                    nvmap_map[ev.post.rec_id] = live_h;
                } else if (io == 0x4705u) {
                    if (live_out_va && live_out_sz >= 16u)
                        stable_out = {fastmem.data() + live_out_va, std::min<uint64_t>(live_out_sz, 232u)};
                    if (live_inl_va && live_inl_sz)
                        stable_inl = {fastmem.data() + live_inl_va, std::min<uint64_t>(live_inl_sz, 216u)};
                    if (!ev.post.out_prefix.empty() && live_out_va != 0ull && live_out_sz >= ev.post.out_prefix.size()) {
                        const uint8_t* got = fastmem.data() + live_out_va;
                        for (size_t b = 0u; b < ev.post.out_prefix.size(); ++b) {
                            // Bytes 8..15 mirror caller's baddr pointer, skip exact compare there.
                            if (b >= 8u && b < 16u) continue;
                            if (got[b] != ev.post.out_prefix[b]) {
                                char msg[192];
                                std::snprintf(msg, sizeof(msg),
                                              "0x4705 out_buf mismatch at byte 0x%zx: got=0x%02x expected=0x%02x",
                                              b, got[b], ev.post.out_prefix[b]);
                                return fail(i, msg);
                            }
                        }
                    }
                    if (!ev.post.inl_prefix.empty() && live_inl_va != 0ull && live_inl_sz >= ev.post.inl_prefix.size()) {
                        const uint8_t* got = fastmem.data() + live_inl_va;
                        if (std::memcmp(got, ev.post.inl_prefix.data(), ev.post.inl_prefix.size()) != 0) {
                            return fail(i, "0x4705 GPU characteristics inline buffer mismatch");
                        }
                    }
                } else if (io == 0x4108u) {
                    auto is_valid_nvn2_2region_upgrade = [](const uint8_t* rec, size_t rec_sz,
                                                            const uint8_t* got, size_t got_sz) -> bool {
                        if (rec_sz < 40u || got_sz < 64u) return false;
                        const uint32_t rec_bsz = ReadU32(rec + 8u);
                        const uint32_t got_bsz = ReadU32(got + 8u);
                        if (rec_bsz != 24u || got_bsz != 48u) return false;
                        const uint64_t r0_off = ReadU64(rec + 16u);
                        const uint32_t r0_ps = ReadU32(rec + 24u);
                        const uint64_t r0_pg = ReadU64(rec + 32u);
                        const uint64_t g0_off = ReadU64(got + 16u);
                        const uint32_t g0_ps = ReadU32(got + 24u);
                        const uint64_t g0_pg = ReadU64(got + 32u);
                        const uint64_t g1_off = ReadU64(got + 40u);
                        const uint32_t g1_ps = ReadU32(got + 48u);
                        const uint64_t g1_pg = ReadU64(got + 56u);
                        if (r0_ps != 0x1000u || g0_ps != 0x1000u || g1_ps < 0x10000u || (g1_ps & (g1_ps - 1u)) != 0u) {
                            return false;
                        }
                        if (g0_off != r0_off || g0_pg == 0ull || g1_pg == 0ull) return false;
                        const uint64_t rec_end = r0_off + r0_pg * r0_ps;
                        const uint64_t g0_end = g0_off + g0_pg * g0_ps;
                        const uint64_t g1_end = g1_off + g1_pg * g1_ps;
                        return (g0_end == g1_off && g1_end == rec_end);
                    };
                    if (!ev.post.out_prefix.empty() && live_out_va != 0ull && live_out_sz >= ev.post.out_prefix.size()) {
                        const uint8_t* got = fastmem.data() + live_out_va;
                        // Compare from +8 (buf_size + VaRegion[0..1]), skipping +0..+7 (caller buf_addr).
                        const size_t start = std::min<size_t>(8u, ev.post.out_prefix.size());
                        if (std::memcmp(got + start, ev.post.out_prefix.data() + start,
                                        ev.post.out_prefix.size() - start) != 0 &&
                            !is_valid_nvn2_2region_upgrade(ev.post.out_prefix.data(), ev.post.out_prefix.size(),
                                                           got, static_cast<size_t>(live_out_sz))) {
                            return fail(i, "0x4108 GET_VA_REGIONS out_buf mismatch (region count/layout regressed)");
                        }
                    }
                    if (!ev.post.inl_prefix.empty() && live_inl_va != 0ull && live_inl_sz >= ev.post.inl_prefix.size()) {
                        const uint8_t* got_inl = fastmem.data() + live_inl_va;
                        bool ok_inl = (std::memcmp(got_inl, ev.post.inl_prefix.data(), ev.post.inl_prefix.size()) == 0);
                        if (!ok_inl && ev.post.inl_prefix.size() == 24u && live_inl_sz >= 24u) {
                            // Legacy NVN2 trace requested only 24B (1 region); partial copy fills Region 0
                            // with matching base offset and 4 KiB page size (split below big-page region).
                            const uint64_t r0_off = ReadU64(ev.post.inl_prefix.data() + 0u);
                            const uint32_t r0_ps = ReadU32(ev.post.inl_prefix.data() + 8u);
                            const uint64_t r0_pg = ReadU64(ev.post.inl_prefix.data() + 16u);
                            const uint64_t g0_off = ReadU64(got_inl + 0u);
                            const uint32_t g0_ps = ReadU32(got_inl + 8u);
                            const uint64_t g0_pg = ReadU64(got_inl + 16u);
                            ok_inl = (r0_ps == 0x1000u && g0_ps == 0x1000u && g0_off == r0_off &&
                                      g0_pg > 0ull && g0_pg <= r0_pg);
                        }
                        if (!ok_inl) {
                            return fail(i, "0x4108 GET_VA_REGIONS inline buffer mismatch");
                        }
                    }
                } else if (io == 0x410Bu) {
                    if (ev.post.out_prefix.size() >= 16u && live_out_va != 0ull && live_out_sz >= 16u) {
                        const uint8_t* got = fastmem.data() + live_out_va;
                        const uint64_t shim_addr = ReadU64(got);
                        const uint32_t stride = ReadU32(got + 8u);
                        const uint32_t count = ReadU32(got + 12u);
                        if (stride < 0x1000u || (stride & (stride - 1u)) != 0u || count == 0u || shim_addr == 0ull) {
                            return fail(i, "0x410B GET_SYNCPOINT_SHIM_INFO invalid stride/count/addr");
                        }
                        if (std::memcmp(got, ev.post.out_prefix.data(), 16u) != 0) {
                            return fail(i, "0x410B GET_SYNCPOINT_SHIM_INFO mismatch vs recorded baseline");
                        }
                    }
                } else if (io == 0x4106u && ev.post.gpu_va != 0ull && ev.post.expected_cva != 0ull) {
                    const uint64_t live_gva = (live_out_va != 0ull && live_out_sz >= 40u)
                                                  ? ReadU64(fastmem.data() + live_out_va + 32u)
                                                  : ev.post.gpu_va;
                    const uint64_t live_cva = ipc->TestTranslateGpuVa(live_gva);
                    if (live_cva != ev.post.expected_cva) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "0x4106 MAP_BUFFER_EX post-translate mismatch at gva=0x%llx: got=0x%llx expected=0x%llx",
                                      static_cast<unsigned long long>(live_gva),
                                      static_cast<unsigned long long>(live_cva),
                                      static_cast<unsigned long long>(ev.post.expected_cva));
                        return fail(i, msg);
                    }
                }
                break;
            }
            case MbootPostKind::Nx2GpuReg: {
                if (ev.post.rec_id != 0u) {
                    if (!is_tipc || reply.data.empty()) return fail(i, "missing TIPC object");
                    const uint32_t live_gh = reply.data[0];
                    if (live_gh == 0u) return fail(i, "nx2:gpu cmd=101 returned handle=0");
                    gpu_reg_map[ev.post.rec_id] = live_gh;
                }
                break;
            }
            case MbootPostKind::Nx2GsvObj: {
                if (ev.post.rec_id != 0u) {
                    if (!is_tipc || reply.data.empty()) return fail(i, "missing TIPC object");
                    const uint32_t live_id = reply.data[0];
                    if (live_id == 0u) return fail(i, "nx2:gsv returned object id=0");
                    gsv_obj_map[ev.post.rec_id] = live_id;
                }
                break;
            }
            case MbootPostKind::AudOutOpen: {
                if (ev.post.aux0 != 0u && ipc->TestAudOutChannels() != ev.post.aux0) {
                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "audout:u channel count mismatch: got=%u expected=%u",
                                  ipc->TestAudOutChannels(), ev.post.aux0);
                    return fail(i, msg);
                }
                break;
            }
            }
            if (trace.header.version >= 2) {
                const auto live = CheckMbootReply(ev, service, reply, stable_out, stable_inl);
                if (live != ev.reply) {
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "reply mismatch (svc=%u cmd=%u words=%u/%u copies=%u/%u value=%x/%x digest=%llx/%llx)",
                                  static_cast<uint32_t>(service), ev.aux1, live.words, ev.reply.words,
                                  live.copies, ev.reply.copies, live.value, ev.reply.value,
                                  static_cast<unsigned long long>(live.digest),
                                  static_cast<unsigned long long>(ev.reply.digest));
                    return fail(i, msg);
                }
            }
            if (missing_fixture) {
                if (cmif_cmd == 206u) ++res.hid_buffer_waived;
                else ++res.hid_transfer_waived;
            }
            break;
        }
        }
    }
    if (trace.header.total_unmapped_gpfifo != 0u) {
        return fail(UINT32_MAX, "capture reports unmapped GPFIFO spans");
    }

    const auto t1 = std::chrono::steady_clock::now();
    // Keep the replayed prefix and its diagnostics, but require a complete capture for coverage.
    res.ok = (trace.header.flags & kMbootFlagTruncated) == 0;
    if (!res.ok) res.error = "capture truncated by recorder";
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.hid_defaults = ipc->SnapshotHidDefaults();
    ipc->Shutdown();
    return res;
}

// -----------------------------------------------------------------------------
// Synthetic Clean-Room Self-Test Suite (`mariachii_boot_trace_unit`)
// -----------------------------------------------------------------------------
#define MB_CHECK(cond)                                                                        \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

struct SynthIpcHarness {
    std::vector<uint8_t> fastmem;
    std::unique_ptr<IpcHle> ipc;
    uint32_t* tls = nullptr;
    uint32_t sm_h = 0u;

    explicit SynthIpcHarness(uint64_t pid = 0x0400000000001000ull)
        : fastmem(kScratchArenaLimit, 0u), ipc(std::make_unique<IpcHle>()) {
        ipc->Init(fastmem.data(), nullptr, nullptr, nullptr, nullptr);
        ipc->SetProgramId(pid);
        ipc->StartMbootRecording(100u, "unit-test");
        tls = reinterpret_cast<uint32_t*>(fastmem.data() + kTlsVa);
        std::strcpy(reinterpret_cast<char*>(fastmem.data() + kPortNameVa), "sm:");
        ipc->ConnectToNamedPort(&sm_h, kPortNameVa);
        // sm::Initialize (cmd=0)
        BuildCmif(0u, nullptr, 0u);
        ipc->SendSyncRequest(sm_h, kTlsVa);
    }

    ~SynthIpcHarness() { ipc->Shutdown(); }

    void BuildCmif(uint32_t cmd, const uint32_t* args, uint32_t nargs, bool pid = false) {
        std::memset(tls, 0, 256u);
        tls[0] = 4u;
        uint32_t w = 2u;
        if (pid) { tls[1] |= (1u << 31); tls[w++] = 1u; w += 2u; }
        const uint32_t raw_start = w;
        while ((w & 3u) != 0u) ++w;
        tls[w++] = kSfciMagic;
        tls[w++] = 0u;
        tls[w++] = cmd;
        tls[w++] = 0u;
        for (uint32_t i = 0u; i < nargs; ++i) tls[w++] = args[i];
        tls[1] |= ((w - raw_start) + 4u) & 0x3FFu;
    }

    void BuildDomain(uint32_t obj_id, uint32_t cmd, const uint32_t* args, uint32_t nargs) {
        std::memset(tls, 0, 256u);
        tls[0] = 4u;
        uint32_t w = 4u;
        tls[w++] = 1u | (((4u + nargs) * 4u) << 16);
        tls[w++] = obj_id;
        tls[w++] = 0u;
        tls[w++] = 0u;
        tls[w++] = kSfciMagic;
        tls[w++] = 0u;
        tls[w++] = cmd;
        tls[w++] = 0u;
        for (uint32_t i = 0u; i < nargs; ++i) tls[w++] = args[i];
        tls[1] = (w - 2u) & 0x3FFu;
    }

    uint32_t OpenService(const char* name) {
        uint32_t args[2]{};
        std::memcpy(args, name, std::min<size_t>(std::strlen(name), 8u));
        BuildCmif(1u, args, 2u);
        ipc->SendSyncRequest(sm_h, kTlsVa);
        uint32_t w = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[w++];
            if (sh & 1u) w += 2u;
            if (((sh >> 1) & 0xFu) > 0u || ((sh >> 5) & 0xFu) > 0u) return tls[w];
        }
        return 0u;
    }

    uint32_t ConvertToDomain(uint32_t h) {
        std::memset(tls, 0, 256u);
        tls[0] = 5u;
        tls[1] = 8u;
        tls[4] = kSfciMagic;
        tls[6] = 0u;
        ipc->SendSyncRequest(h, kTlsVa);
        for (uint32_t k = 2u; k + 4u < 64u; ++k) {
            if (tls[k] == kSfcoMagic) return tls[k + 4u];
        }
        return 0u;
    }

    uint32_t DomainOutObj(uint32_t h, uint32_t obj_id, uint32_t cmd, const uint32_t* args = nullptr, uint32_t nargs = 0u) {
        BuildDomain(obj_id, cmd, args, nargs);
        ipc->SendSyncRequest(h, kTlsVa);
        uint32_t rw = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[rw++];
            if (sh & 1u) rw += 2u;
            rw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        for (uint32_t k = 4u; k + 3u < 64u; ++k) {
            if (tls[k] == kSfcoMagic) {
                const uint32_t out_n = tls[k - 4u] & 0xFFu;
                const uint32_t rw_len = tls[1] & 0x3FFu;
                const uint32_t pend = (rw_len >= 4u) ? (rw + rw_len - 4u) : 0u;
                if (out_n > 0u && pend <= 64u && pend >= k + 4u + out_n) return tls[pend - out_n];
                break;
            }
        }
        return 0u;
    }

    uint32_t DomainCopyHandle(uint32_t h, uint32_t obj_id, uint32_t cmd) {
        BuildDomain(obj_id, cmd, nullptr, 0u);
        ipc->SendSyncRequest(h, kTlsVa);
        uint32_t w = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[w++];
            if (sh & 1u) w += 2u;
            if (((sh >> 1) & 0xFu) > 0u) return tls[w];
        }
        return 0u;
    }

    uint32_t TipcCall(uint32_t h, uint32_t cmd, const uint32_t* args, uint32_t nargs,
                      uint32_t* out0 = nullptr, uint32_t* out_move = nullptr) {
        std::memset(tls, 0, 256u);
        tls[0] = 16u + cmd;
        tls[1] = nargs;
        for (uint32_t i = 0u; i < nargs; ++i) tls[2u + i] = args[i];
        ipc->SendSyncRequest(h, kTlsVa);
        uint32_t w = 2u;
        uint32_t mh = 0u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[w++];
            if (sh & 1u) w += 2u;
            const uint32_t nc = (sh >> 1) & 0xFu;
            const uint32_t nm = (sh >> 5) & 0xFu;
            if (nc > 0u) mh = tls[w];
            w += nc;
            if (nm > 0u) mh = tls[w];
            w += nm;
        }
        if (out0 && w + 1u < 64u) *out0 = tls[w + 1u];
        if (out_move) *out_move = mh;
        return tls[w];
    }

    uint32_t NvOpen(uint32_t nv_h, const char* path) {
        const uint64_t pva = 0x200000ull;
        const size_t plen = std::strlen(path) + 1u;
        std::memcpy(fastmem.data() + pva, path, plen);
        std::memset(tls, 0, 256u);
        tls[0] = 4u | (1u << 20);
        tls[2] = static_cast<uint32_t>(plen);
        tls[3] = static_cast<uint32_t>(pva);
        tls[4] = 0u;
        tls[8] = kSfciMagic;
        tls[10] = 0u; // Open
        tls[1] = 12u;
        ipc->SendSyncRequest(nv_h, kTlsVa);
        for (uint32_t k = 2u; k + 5u < 64u; ++k) {
            if (tls[k] == kSfcoMagic) return tls[k + 4u];
        }
        return 0u;
    }

    uint32_t NvIoctl(uint32_t nv_h, uint32_t cmd, uint32_t fd, uint32_t ioctl_id,
                     uint64_t in_va, uint64_t in_sz, uint64_t out_va, uint64_t out_sz,
                     uint64_t inl_va = 0ull, uint64_t inl_sz = 0ull) {
        std::memset(tls, 0, 256u);
        const uint32_t na = (in_va && in_sz) ? 1u : 0u;
        const uint32_t nb = ((out_va && out_sz) ? 1u : 0u) + ((inl_va && inl_sz) ? 1u : 0u);
        tls[0] = 4u | (na << 20) | (nb << 24);
        uint32_t w = 2u;
        if (na) { tls[w++] = static_cast<uint32_t>(in_sz); tls[w++] = static_cast<uint32_t>(in_va); tls[w++] = 0u; }
        if (out_va && out_sz) { tls[w++] = static_cast<uint32_t>(out_sz); tls[w++] = static_cast<uint32_t>(out_va); tls[w++] = 0u; }
        if (inl_va && inl_sz) { tls[w++] = static_cast<uint32_t>(inl_sz); tls[w++] = static_cast<uint32_t>(inl_va); tls[w++] = 0u; }
        const uint32_t raw_start = w;
        while ((w & 3u) != 0u) ++w;
        tls[w++] = kSfciMagic;
        tls[w++] = 0u;
        tls[w++] = cmd;
        tls[w++] = 0u;
        tls[w++] = fd;
        tls[w++] = ioctl_id;
        tls[1] = ((w - raw_start) + 4u) & 0x3FFu;
        ipc->SendSyncRequest(nv_h, kTlsVa);
        for (uint32_t k = 2u; k + 4u < 64u; ++k) {
            if (tls[k] == kSfcoMagic) return tls[k + 4u];
        }
        return 1u;
    }
};

int RunSelfTests() {
    std::printf("mariachii-boot-trace: running synthetic Layer 6A unit tests...\n");

    // Test 1: OunceVK 0xD8 + NVN2 0xD0 + OnCpuMemoryUnmap + nx2:gpu + AppletId 0x32 + audout 6ch.
    MbootTrace trace{};
    {
        SynthIpcHarness h(0x0400000000001000ull);
        const uint32_t nv_h = h.OpenService("nvdrv");
        MB_CHECK(nv_h != 0u);
        uint32_t denied_service[2]{};
        std::memcpy(denied_service, "bsd:s", 5);
        MB_CHECK(h.TipcCall(h.sm_h, 1u, denied_service, 2u) == 0x1015u);
        h.BuildCmif(3, nullptr, 0);
        h.tls[0] = 5u; // QueryPointerBufferSize returns a u16 plus padding.
        MB_CHECK(!h.ipc->SendSyncRequest(h.sm_h, kTlsVa));
        const uint32_t ctrl_gpu = h.NvOpen(nv_h, "/dev/nvhost-ctrl-gpu");
        const uint32_t nvmap_fd = h.NvOpen(nv_h, "/dev/nvmap");
        const uint32_t as_fd = h.NvOpen(nv_h, "/dev/nvhost-as-gpu");
        MB_CHECK(ctrl_gpu != 0u && nvmap_fd != 0u && as_fd != 0u);

        const uint64_t in_va = 0x220000ull, out_va = 0x221000ull, inl_va = 0x222000ull;

        // 1a. OunceVK 0xD8 GET_CHARACTERISTICS + 1-region unified AS + 0x410B shim check
        std::memset(h.fastmem.data() + in_va, 0, 64u);
        WriteU64(h.fastmem.data() + in_va, 0xD8ull);
        MB_CHECK(h.NvIoctl(nv_h, 12u, ctrl_gpu, 0xC0104705u, in_va, 16u, out_va, 0x100u, inl_va, 0x100u) == 0u);

        std::memset(h.fastmem.data() + in_va, 0, 48u);
        WriteU64(h.fastmem.data() + in_va + 16u, 0x8000000ull);
        WriteU64(h.fastmem.data() + in_va + 24u, 0xC000000000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, as_fd, 0x40284109u, in_va, 40u, out_va, 40u) == 0u);
        MB_CHECK(h.NvIoctl(nv_h, 12u, as_fd, 0xC0104108u, in_va, 16u, out_va, 80u, inl_va, 80u) == 0u);
        MB_CHECK(ReadU32(h.fastmem.data() + out_va + 8u) == 24u);
        MB_CHECK(h.NvIoctl(nv_h, 1u, as_fd, 0x8010410Bu, 0ull, 0ull, out_va, 16u) == 0u);
        MB_CHECK(ReadU64(h.fastmem.data() + out_va) <= 0xC000000000ull);

        // 1b. NVN2 0xD0 GET_CHARACTERISTICS + 2-region big-page AS
        std::memset(h.fastmem.data() + in_va, 0, 64u);
        WriteU64(h.fastmem.data() + in_va, 0xD0ull);
        // Ioctl3 initializes a larger inline output. Ioctl and Ioctl2 ignore
        // the spare second receive descriptor, regardless of its contents.
        std::memset(h.fastmem.data() + inl_va, 0x7f, 0x100);
        MB_CHECK(h.NvIoctl(nv_h, 12u, ctrl_gpu, 0xC0104705u, in_va, 16u, out_va, 0x100u, inl_va, 0x100u) == 0u);
        for (uint32_t cmd : {1u, 11u}) {
            std::memset(h.fastmem.data() + inl_va, 0xa5, 0x100);
            MB_CHECK(h.NvIoctl(nv_h, cmd, ctrl_gpu, 0xC0104705u, in_va, 16u, out_va, 0x100u, inl_va, 0x100u) == 0u);
        }

        std::memset(h.fastmem.data() + in_va, 0, 48u);
        WriteU32(h.fastmem.data() + in_va + 8u, 0x20000u);
        WriteU64(h.fastmem.data() + in_va + 16u, 0x1000000ull);
        WriteU64(h.fastmem.data() + in_va + 24u, 0x100000000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, as_fd, 0x40284109u, in_va, 40u, out_va, 40u) == 0u);
        MB_CHECK(h.NvIoctl(nv_h, 12u, as_fd, 0xC0104108u, in_va, 16u, out_va, 80u, inl_va, 80u) == 0u);
        MB_CHECK(ReadU32(h.fastmem.data() + out_va + 8u) == 48u);

        // 1c. NVMAP create/alloc/map + OnCpuMemoryUnmap choreography
        std::memset(h.fastmem.data() + in_va, 0, 32u);
        WriteU32(h.fastmem.data() + in_va, 0x20000u);
        MB_CHECK(h.NvIoctl(nv_h, 1u, nvmap_fd, 0xC0080101u, in_va, 8u, out_va, 8u) == 0u);
        const uint32_t nvm1 = ReadU32(h.fastmem.data() + out_va + 4u);
        MB_CHECK(nvm1 != 0u);

        std::memset(h.fastmem.data() + in_va, 0, 32u);
        WriteU32(h.fastmem.data() + in_va, nvm1);
        WriteU64(h.fastmem.data() + in_va + 24u, 0x5000000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, nvmap_fd, 0xC0200104u, in_va, 32u, out_va, 32u) == 0u);

        std::memset(h.fastmem.data() + in_va, 0, 40u);
        WriteU32(h.fastmem.data() + in_va + 0u, 1u); // FIXED
        WriteU32(h.fastmem.data() + in_va + 8u, nvm1);
        WriteU64(h.fastmem.data() + in_va + 24u, 0x20000ull);
        WriteU64(h.fastmem.data() + in_va + 32u, 0x60000000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, as_fd, 0xC0284106u, in_va, 40u, out_va, 40u) == 0u);
        MB_CHECK(h.ipc->TestTranslateGpuVa(0x60000000ull) == 0x5000000ull);

        // Map a second buffer at a separate GPU VA, then unmap first CPU VA.
        std::memset(h.fastmem.data() + in_va, 0, 32u);
        WriteU32(h.fastmem.data() + in_va, 0x20000u);
        MB_CHECK(h.NvIoctl(nv_h, 1u, nvmap_fd, 0xC0080101u, in_va, 8u, out_va, 8u) == 0u);
        const uint32_t nvm2 = ReadU32(h.fastmem.data() + out_va + 4u);
        std::memset(h.fastmem.data() + in_va, 0, 32u);
        WriteU32(h.fastmem.data() + in_va, nvm2);
        WriteU64(h.fastmem.data() + in_va + 24u, 0x5100000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, nvmap_fd, 0xC0200104u, in_va, 32u, out_va, 32u) == 0u);
        std::memset(h.fastmem.data() + in_va, 0, 40u);
        WriteU32(h.fastmem.data() + in_va + 0u, 1u);
        WriteU32(h.fastmem.data() + in_va + 8u, nvm2);
        WriteU64(h.fastmem.data() + in_va + 24u, 0x20000ull);
        WriteU64(h.fastmem.data() + in_va + 32u, 0x60100000ull);
        MB_CHECK(h.NvIoctl(nv_h, 1u, as_fd, 0xC0284106u, in_va, 40u, out_va, 40u) == 0u);
        h.ipc->OnCpuMemoryUnmap(0x5000000ull, 0x20000ull);
        MB_CHECK(h.ipc->TestTranslateGpuVa(0x60000000ull) == 0ull);
        MB_CHECK(h.ipc->TestTranslateGpuVa(0x60100000ull) == 0x5100000ull);

        // 1d. appletOE -> AmLibraryAppletCreator -> CreateLibraryApplet(0x32 Nx2Web) + nx2:gpu explicit/implicit priority.
        const uint32_t am_h = h.OpenService("appletOE");
        MB_CHECK(am_h != 0u);
        const uint32_t am_root = h.ConvertToDomain(am_h);
        const uint32_t am_proxy = h.DomainOutObj(am_h, am_root, 0u);
        const uint32_t self_ctrl = h.DomainOutObj(am_h, am_proxy, 1u);
        const uint32_t creator = h.DomainOutObj(am_h, am_proxy, 11u);
        MB_CHECK(am_proxy != 0u && self_ctrl != 0u && creator != 0u);
        const uint32_t web_args[2] = {0x32u, 0u};
        const uint32_t accessor = h.DomainOutObj(am_h, creator, 0u, web_args, 2u);
        MB_CHECK(accessor != 0u);

        const uint32_t gsv_h = h.DomainCopyHandle(am_h, self_ctrl, 2000u);
        MB_CHECK(gsv_h != 0u);
        uint32_t gpu_h = 0u;
        MB_CHECK(h.TipcCall(gsv_h, 497u, nullptr, 0u, nullptr, &gpu_h) == 0u && gpu_h != 0u);
        MB_CHECK(!h.TipcCall(gpu_h, 203u, nullptr, 0u));

        // Register explicit cmdbuf + overlapping implicit BSS, destroy BSS, verify explicit survives.
        uint32_t h_cmd = 0u, h_bss = 0u;
        const uint32_t reg_cmd[4] = {0x09907000u, 0u, 0x09986FFFu, 0u};
        MB_CHECK(h.TipcCall(gpu_h, 101u, reg_cmd, 4u, &h_cmd) == 0u && h_cmd != 0u);
        uint32_t map_args[16]{};
        map_args[0] = 1u;
        map_args[1] = 0x576A0000u;
        map_args[3] = 0x5771FFFFu;
        map_args[5] = h_cmd;
        map_args[10] = 6u;
        MB_CHECK(h.TipcCall(gpu_h, 211u, map_args, 16u) == 0u);
        const uint32_t reg_bss[4] = {0x570B1000u, 0u, 0x590B0FFFu, 0u};
        MB_CHECK(h.TipcCall(gpu_h, 101u, reg_bss, 4u, &h_bss) == 0u && h_bss != 0u);
        const uint32_t dst_bss[2] = {h_bss, 0u};
        MB_CHECK(h.TipcCall(gpu_h, 102u, dst_bss, 2u) == 0u);
        MB_CHECK(h.ipc->TestTranslateGpuVa(0x576F6A00ull) == 0x0995DA00ull);

        // 1e. audout:u 6-channel open choreography
        const uint32_t aud_h = h.OpenService("audout:u");
        MB_CHECK(aud_h != 0u);
        std::memset(h.tls, 0, 256u);
        h.tls[0] = 4u | (1u << 24);
        h.tls[2] = 256u;
        h.tls[3] = 0x240000u;
        h.tls[4] = 0u;
        h.tls[8] = kSfciMagic;
        h.tls[10] = 1u; // OpenAudioOut
        h.tls[12] = 48000u;
        h.tls[13] = 0xCAFE0006u; // 6-channel with upper padding bits
        h.tls[1] = 16u;
        h.ipc->SendSyncRequest(aud_h, kTlsVa);
        MB_CHECK(h.ipc->TestAudOutChannels() == 6u);

        // Export zstd-compressed blob and deserialize back.
        std::vector<uint8_t> zst_blob;
        std::string err;
        MB_CHECK(h.ipc->ExportMbootCompressed(zst_blob, &err));
        MB_CHECK(!zst_blob.empty());
        MB_CHECK(DeserializeMboot(zst_blob.data(), zst_blob.size(), trace, &err));
        MB_CHECK(trace.header.program_id_class == 0x04u);
        MB_CHECK(trace.header.anon_title_hash != 0x0400000000001000ull);
        MB_CHECK(trace.events.size() >= 18u);
    }

    // Append synthetic VaProbe + GpfifoValidate events to exercise full validation paths.
    {
        MbootEvent vp1{};
        vp1.kind = MbootEventKind::VaProbe;
        vp1.addr0 = 0x60000000ull;
        vp1.addr1 = 0ull; // tombstoned by OnCpuMemoryUnmap
        trace.events.push_back(vp1);

        MbootEvent vp2{};
        vp2.kind = MbootEventKind::VaProbe;
        vp2.addr0 = 0x60100000ull;
        vp2.addr1 = 0x5100000ull;
        vp2.addr2 = 0x20000ull;
        trace.events.push_back(vp2);

        MbootEvent gp{};
        gp.kind = MbootEventKind::GpfifoValidate;
        gp.gpfifo_entries.push_back({0x576F6A00ull, 0x1000ull, 0x0995DA00ull});
        gp.gpfifo_entries.push_back({0x60100000ull, 0x4000ull, 0x5100000ull});
        trace.events.push_back(gp);

        MbootEvent pm{};
        pm.kind = MbootEventKind::PresentMilestone;
        pm.addr0 = 1ull;
        pm.addr1 = 0x60100000ull;
        pm.addr2 = 0x5100000ull;
        pm.meta0 = 1u;
        pm.meta1 = 60u;
        trace.events.push_back(pm);
    }

    // Test 2: Raw + Zstd round-trip and clean offline replay PASS.
    {
        std::vector<uint8_t> raw, zst;
        std::string err;
        MB_CHECK(SerializeMboot(trace, raw, false, &err));
        MB_CHECK(SerializeMboot(trace, zst, true, &err));
        MB_CHECK(zst.size() < raw.size());
        MbootTrace rt_raw{}, rt_zst{};
        MB_CHECK(DeserializeMboot(raw.data(), raw.size(), rt_raw, &err));
        MB_CHECK(DeserializeMboot(zst.data(), zst.size(), rt_zst, &err));
        MB_CHECK(rt_raw.events.size() == trace.events.size());
        MB_CHECK(rt_zst.events.size() == trace.events.size());
        MB_CHECK(rt_raw.header.version == 2u && rt_zst.header.version == 2u);
        const auto changed_kind = ReplayMbootTrace("wrong_kind", "<mem>", rt_zst, {2u, 2u, 0x22u});
        MB_CHECK(!changed_kind.ok && changed_kind.fail_event_index == 2);
        auto legacy = trace;
        legacy.header.version = 1;
        std::vector<uint8_t> v1;
        MbootTrace rt_v1{};
        MB_CHECK(SerializeMboot(legacy, v1, false, &err));
        MB_CHECK(DeserializeMboot(v1.data(), v1.size(), rt_v1, &err));
        MB_CHECK(rt_v1.header.version == 1 && ReplayMbootTrace("legacy", "<mem>", rt_v1).ok);
        // A spurious B descriptor shifts the start of the CMIF reply even
        // when the old aligned SFCO and handle counts are still intact.
        for (const auto* sample : {&rt_v1, &rt_zst}) {
            const auto bad = ReplayMbootTrace("extra_descriptor", "<mem>", *sample, {1u, 0u, 1u << 24});
            MB_CHECK(!bad.ok && bad.fail_event_index == 1);

            auto partial = *sample;
            partial.header.flags |= kMbootFlagTruncated;
            const auto incomplete = ReplayMbootTrace("recorder_limit", "<mem>", partial);
            MB_CHECK(!incomplete.ok && incomplete.fail_event_index == -1 &&
                     incomplete.events_replayed == partial.events.size() && !incomplete.error.empty());
            const auto divergent = ReplayMbootTrace("partial_reply", "<mem>", partial, {1u, 0u, 1u << 24});
            MB_CHECK(!divergent.ok && divergent.fail_event_index == 1);
        }
        v1[offsetof(MbootHeader, version)] = 2;
        MB_CHECK(!DeserializeMboot(v1.data(), v1.size(), rt_v1, &err));

        // Corrupt magic / truncated buffer must fail cleanly.
        MbootTrace bad{};
        std::vector<uint8_t> corrupt = raw;
        corrupt[0] = 'X';
        MB_CHECK(!DeserializeMboot(corrupt.data(), corrupt.size(), bad, &err));
        MB_CHECK(!DeserializeMboot(raw.data(), 16u, bad, &err));

        const ReplayResult res = ReplayMbootTrace("synthetic_full", "<mem>", rt_zst);
        if (!res.ok) {
            std::fprintf(stderr, "FAIL synthetic replay at event %d: %s\n", res.fail_event_index, res.error.c_str());
            return 1;
        }
        MB_CHECK(res.gpfifo_entries_checked == 2ull);
        MB_CHECK(res.present_milestones == 1ull);
        bool checked_mask = false, checked_array = false, checked_buffer = false;
        for (uint32_t i = 0; i < rt_zst.events.size(); ++i) {
            const auto& ev = rt_zst.events[i];
            if (ev.kind != MbootEventKind::SendSyncRequest) continue;
            if (ev.tls_in[0] == 5u && ev.aux1 == 3u) {
                const auto low = ReplayMbootTrace("pointer_size", "<mem>", rt_zst, {i, 8, 1});
                MB_CHECK(!low.ok && low.fail_event_index == static_cast<int32_t>(i));
                MB_CHECK(ReplayMbootTrace("padding", "<mem>", rt_raw, {i, 8, 1u << 16}).ok);
                checked_mask = true;
            }
            if (ev.tls_in[0] == 16u + 203u) {
                const auto range = ReplayMbootTrace("vm_range", "<mem>", rt_zst, {i, 7, 1});
                MB_CHECK(!range.ok && range.fail_event_index == static_cast<int32_t>(i));
                checked_array = true;
            }
            if (ev.post.kind == MbootPostKind::NvIoctl && ev.post.aux1 == 0x4705u) {
                MB_CHECK(ev.reply.digest && ev.post.out_prefix.empty() && ev.post.inl_prefix.empty());
                uint8_t bytes[24]{};
                auto digest = [&] { return CheckMbootReply(ev, ServiceKind::NvDrv, {}, bytes, {}).digest; };
                const auto original = digest();
                bytes[8] ^= 1;
                MB_CHECK(digest() == original);
                bytes[16] ^= 1;
                MB_CHECK(digest() != original);
                auto changed = rt_raw;
                changed.events[i].reply.digest ^= 1;
                const auto result = ReplayMbootTrace("gpu_characteristics", "<mem>", changed);
                MB_CHECK(!result.ok && result.fail_event_index == static_cast<int32_t>(i));
                checked_buffer = true;
            }
        }
        MB_CHECK(checked_mask && checked_array && checked_buffer);
        std::printf("  [PASS] synthetic_full (%u events, %llu gpfifo checks, %.2f ms)\n",
                    res.events_replayed, static_cast<unsigned long long>(res.gpfifo_entries_checked),
                    res.elapsed_ms);
    }

    // Test 3: Deliberate regression detection (unmapped GPFIFO span MUST fail with exact event index).
    {
        MbootTrace reg = trace;
        MbootEvent bad_gp{};
        bad_gp.kind = MbootEventKind::GpfifoValidate;
        bad_gp.gpfifo_entries.push_back({0x60000000ull, 0x1000ull, 0x5000000ull}); // unmapped by OnCpuMemoryUnmap!
        reg.events.push_back(bad_gp);
        const ReplayResult res = ReplayMbootTrace("regression_gpfifo", "<mem>", reg);
        MB_CHECK(!res.ok);
        MB_CHECK(res.fail_event_index == static_cast<int32_t>(reg.events.size() - 1u));
        std::printf("  [PASS] regression_gpfifo caught at event %d: %s\n",
                    res.fail_event_index, res.error.c_str());
    }

    // Only a prefix is sampled. The capture counters include later entries.
    {
        auto sampled = trace;
        const auto idx = sampled.events.size() - 2u;
        auto& gp = sampled.events[idx];
        MB_CHECK(gp.kind == MbootEventKind::GpfifoValidate);
        gp.gpfifo_entries.resize(kMbootMaxGpfifoSampleEntries, {0x60100000ull, 0x4000ull, 0x5100000ull});
        sampled.header.flags |= kMbootFlagHasGpfifo;
        sampled.header.total_gpfifo_checks = kMbootMaxGpfifoSampleEntries + 1u;
        const auto valid = ReplayMbootTrace("full_sample", "<mem>", sampled);
        MB_CHECK(valid.ok && valid.gpfifo_entries_checked == kMbootMaxGpfifoSampleEntries);

        sampled.header.total_unmapped_gpfifo = 1u;
        gp.aux1 = 1u;
        const auto hidden = ReplayMbootTrace("unsampled_gap", "<mem>", sampled);
        MB_CHECK(!hidden.ok && hidden.fail_event_index == static_cast<int32_t>(idx));
        gp.aux1 = 0u;
        const auto summary = ReplayMbootTrace("unmapped_summary", "<mem>", sampled);
        MB_CHECK(!summary.ok && summary.fail_event_index == -1);
    }

    // Test 4: Deliberate 0x4108 VA-region count regression detection.
    {
        MbootTrace reg = trace;
        bool mutated = false;
        int32_t mutated_idx = -1;
        for (size_t idx = 0u; idx < reg.events.size(); ++idx) {
            auto& ev = reg.events[idx];
            if (ev.post.kind == MbootPostKind::NvIoctl && ev.post.aux1 == 0x4108u && ev.post.out_prefix.size() >= 12u) {
                ev.post.out_prefix[8] ^= 0xFFu;
                mutated = true;
                mutated_idx = static_cast<int32_t>(idx);
                break;
            }
        }
        MB_CHECK(mutated);
        const ReplayResult res = ReplayMbootTrace("regression_4108", "<mem>", reg);
        MB_CHECK(!res.ok);
        MB_CHECK(res.fail_event_index == mutated_idx);
        std::printf("  [PASS] regression_4108 caught at event %d: %s\n",
                    res.fail_event_index, res.error.c_str());
    }

    // Test 5: CMIF requires a complete, aligned response header and exactly the recorded outputs.
    {
        MB_CHECK(trace.events[1].kind == MbootEventKind::SendSyncRequest);
        for (const ReplyFault fault : {ReplyFault{1u, 4u, 1u}, ReplyFault{1u, 1u, 8u}}) {
            const auto result = ReplayMbootTrace("malformed_reply", "<mem>", trace, fault);
            MB_CHECK(!result.ok && result.fail_event_index == 1);
        }
        for (const bool domain : {false, true}) {
            const auto it = std::find_if(trace.events.begin(), trace.events.end(), [&](const auto& e) {
                return domain ? (e.flags & kMbootEvDomain) && !e.rec_out_domain_objs.empty()
                              : !e.rec_out_handles.empty();
            });
            MB_CHECK(it != trace.events.end());
            const size_t index = it - trace.events.begin();
            for (const bool add : {false, true}) {
                auto reg = trace;
                auto& e = reg.events[index];
                auto& outputs = domain ? e.rec_out_domain_objs : e.rec_out_handles;
                if (add) outputs.push_back(42u);
                else outputs.pop_back();
                const auto result = ReplayMbootTrace("wrong_output_count", "<mem>", reg);
                MB_CHECK(!result.ok && result.fail_event_index == static_cast<int32_t>(index));
            }
        }
        MB_CHECK(ReplayMbootTrace("unchanged", "<mem>", trace).ok);
        auto unresolved = trace;
        unresolved.events[1].session_handle = 42;
        MB_CHECK(!ReplayMbootTrace("unknown_session", "<mem>", unresolved).ok);
        unresolved.header.version = 1;
        auto& audio = unresolved.events[1];
        audio.aux0 = static_cast<uint32_t>(ServiceKind::AudRen);
        audio.aux1 = 12u;
        audio.tls_in = {6u, 10u, 0u, 0u, kSfciMagic, 0u, 12u};
        audio.rec_out_handles = {42u};
        MB_CHECK(IsLegacyAudioGap(audio));
        audio.rec_out_handles.clear();
        MB_CHECK(!IsLegacyAudioGap(audio));
        audio.aux1 = audio.tls_in[6] = 5u;
        MB_CHECK(IsLegacyAudioGap(audio));
        audio.expected_ipc_res = 1;
        MB_CHECK(!IsLegacyAudioGap(audio));
        MbootTrace legacy = trace;
        legacy.header.version = 1;
        auto it = std::find_if(legacy.events.begin(), legacy.events.end(), [](const auto& e) {
            return e.aux0 == static_cast<uint32_t>(ServiceKind::Am) && !e.rec_out_domain_objs.empty();
        });
        MB_CHECK(it != legacy.events.end());
        MbootEvent read{};
        read.kind = MbootEventKind::SendSyncRequest;
        read.flags = kMbootEvDomain;
        read.session_handle = it->session_handle;
        read.aux0 = 99u;
        read.aux1 = 11u;
        read.tls_in = {6u | (1u << 24), 16u | (3u << 10), 16u, 0x200000u, 0u, 0u, 0u, 0u,
                       1u | (24u << 16), 99u, 0u, 0u, kSfciMagic, 0u, 11u};
        legacy.events.push_back(read);
        auto gap = ReplayMbootTrace("legacy_storage", "<mem>", legacy);
        MB_CHECK(gap.ok && gap.unresolved_storage == 1);
        legacy.events.back().rec_out_handles.push_back(42u);
        MB_CHECK(!ReplayMbootTrace("unexpected_handle", "<mem>", legacy).ok);
        std::printf("  [PASS] malformed headers and missing or additional handles and domain objects rejected\n");
    }
    // Session close returns a status and no handles, objects or data.
    {
        SynthIpcHarness h;
        std::fill_n(h.tls, 64, 0u);
        h.tls[0] = 2;
        MB_CHECK(h.ipc->SendSyncRequest(h.sm_h, kTlsVa) == 0xF601u);
        std::vector<uint8_t> blob;
        MbootTrace closed;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), closed));
        MB_CHECK(!closed.events.empty() && closed.events.back().tls_in == std::vector<uint32_t>{2u});
        const auto index = static_cast<uint32_t>(closed.events.size() - 1);
        for (uint32_t version : {1u, 2u}) {
            closed.header.version = version;
            for (uint32_t type : {2u, 15u}) {
                // TIPC close is supported by replay but filtered by the recorder.
                closed.events.back().tls_in[0] = type;
                MB_CHECK(ReplayMbootTrace("close", "<mem>", closed).ok);
                const auto rejected = [&](auto mutate) {
                    auto bad = closed;
                    mutate(bad.events.back());
                    const auto result = ReplayMbootTrace("bad_close", "<mem>", bad);
                    return !result.ok && result.fail_event_index == static_cast<int32_t>(index);
                };
                MB_CHECK(rejected([](auto& e) { e.rec_out_handles.push_back(42); }));
                MB_CHECK(rejected([](auto& e) { e.rec_out_domain_objs.push_back(1); }));
                MB_CHECK(rejected([](auto& e) { e.expected_rc = 0; }));
                MB_CHECK(rejected([](auto& e) { e.expected_ipc_res = 1; }));
                if (version == 2) MB_CHECK(rejected([](auto& e) { e.reply.words = 1; }));
                const auto result = ReplayMbootTrace("close_result", "<mem>", closed, {index, type == 2 ? 6u : 2u, 1});
                MB_CHECK(!result.ok && result.fail_event_index == static_cast<int32_t>(index));
            }
        }
        std::printf("  [PASS] CMIF and TIPC close status and empty reply checks\n");
    }
    // Poll and audio update filters must not remove the calls that create later objects.
    {
        SynthIpcHarness h;
        const uint32_t am = h.OpenService("appletOE");
        const uint32_t root = h.ConvertToDomain(am);
        const uint32_t proxy = h.DomainOutObj(am, root, 0);
        const uint32_t getter = h.DomainOutObj(am, proxy, 0);
        MB_CHECK(am && root && proxy && getter);
        for (unsigned n = 0; n < 10; ++n) {
            h.BuildDomain(getter, 9, nullptr, 0);
            MB_CHECK(!h.ipc->SendSyncRequest(am, kTlsVa));
        }
        const uint32_t creator = h.DomainOutObj(am, proxy, 11);
        const uint32_t size[] = {64, 0};
        const uint32_t storage = h.DomainOutObj(am, creator, 10, size, 2);
        const uint32_t accessor = h.DomainOutObj(am, storage, 0);
        MB_CHECK(creator && storage && accessor);
        h.BuildDomain(accessor, 11, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(am, kTlsVa));
        const uint32_t manager = h.OpenService("audren:u");
        h.BuildCmif(4, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(manager, kTlsVa));
        const uint32_t device = h.tls[3];
        MB_CHECK(device);
        h.BuildCmif(5, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(device, kTlsVa));
        std::vector<uint8_t> blob;
        MbootTrace setup;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), setup));
        unsigned polls = 0;
        bool opened_storage = false, opened_device = false;
        for (const auto& e : setup.events) {
            if (e.session_handle == am && e.aux0 == getter && e.aux1 == 9) ++polls;
            if (e.session_handle == am && e.aux0 == storage && e.aux1 == 0 &&
                e.rec_out_domain_objs == std::vector<uint32_t>{accessor}) opened_storage = true;
            if (e.session_handle == manager && e.aux1 == 4 &&
                e.rec_out_handles == std::vector<uint32_t>{device}) opened_device = true;
        }
        MB_CHECK(opened_storage && opened_device && polls == 8);
        const auto result = ReplayMbootTrace("filtered_setup", "<mem>", setup);
        MB_CHECK(result.ok && !result.Waived());
        std::printf("  [PASS] retained storage and audio creation after poll limit\n");
    }
    // Readback must reflect the most recent successful HID setter, including
    // across a domain conversion. v1 has no recorded response words.
    {
        SynthIpcHarness h;
        const auto hid = h.OpenService("hid");
        const uint32_t mask = 0x407;
        h.BuildCmif(100, &mask, 1, true);
        h.tls[0] = 6;
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        h.BuildCmif(101, nullptr, 0, true);
        h.tls[0] = 6;
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        const auto root = h.ConvertToDomain(hid);
        MB_CHECK(root);
        h.BuildDomain(root, 101, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        const uint32_t zero = 0;
        h.BuildDomain(root, 100, &zero, 1);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        h.BuildDomain(root, 101, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        std::vector<uint8_t> blob;
        MbootTrace styles;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), styles));
        for (const auto version : {1u, 2u}) {
            styles.header.version = version;
            const auto valid = ReplayMbootTrace("styles", "<mem>", styles);
            MB_CHECK(valid.ok && valid.hid_style_checks == 3);
            // The recorder trims a trailing zero mask. Both enclosing
            // lengths must still cover the argument at word 12.
            for (bool short_domain : {false, true}) {
                auto malformed = styles;
                const auto index = malformed.events.size() - 2;
                auto& setter = malformed.events[index];
                MB_CHECK(setter.aux1 == 100 && (setter.flags & kMbootEvDomain));
                if (short_domain) setter.tls_in[4] = 1u | (16u << 16);
                else setter.tls_in[1] = 10;
                const auto bad = ReplayMbootTrace("missing_style_mask", "<mem>", malformed);
                MB_CHECK(!bad.ok && bad.fail_event_index == static_cast<int32_t>(index));
            }
            unsigned reads = 0;
            for (uint32_t i = 0; i < styles.events.size(); ++i) {
                const auto& ev = styles.events[i];
                if (ev.session_handle != hid || ev.aux1 != 101u) continue;
                ++reads;
                const uint32_t sf = (ev.flags & kMbootEvDomain) ? 8 : 4;
                for (uint32_t word : {sf + 4, sf, sf + 2}) {
                    const auto bad = ReplayMbootTrace("bad_styles", "<mem>", styles, {i, word, 1});
                    MB_CHECK(!bad.ok && bad.fail_event_index == static_cast<int32_t>(i));
                }
            }
            MB_CHECK(reads == 3);
        }
        std::printf("  [PASS] HID style updates, domain conversion, bad masks, missing SFCO and error results\n");
    }
    // A cloned domain shares object creation and virtual closes. Closing the
    // original session must leave the clone usable even after handle reuse.
    for (uint32_t cmd : {2u, 4u}) {
        SynthIpcHarness h;
        const auto hid = h.OpenService("hid");
        const auto root = h.ConvertToDomain(hid);
        MB_CHECK(hid && root);
        const uint32_t mask = 0x407;
        h.BuildDomain(root, 100, &mask, 1);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        const uint32_t tag = 0;
        h.BuildCmif(cmd, &tag, cmd == 4 ? 1 : 0);
        h.tls[0] = 5;
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        const auto clone = h.tls[3];
        MB_CHECK(clone && clone != hid);
        const auto child = h.DomainOutObj(hid, root, 0);
        MB_CHECK(child && h.DomainCopyHandle(clone, child, 0));
        std::fill_n(h.tls, 64, 0u);
        h.tls[0] = 4;
        h.tls[1] = 6;
        h.tls[4] = 2; // CloseVirtualHandle
        h.tls[5] = child;
        MB_CHECK(!h.ipc->SendSyncRequest(clone, kTlsVa));
        h.BuildDomain(root, 101, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        MB_CHECK(!h.ipc->CloseHandle(hid));
        MB_CHECK(h.OpenService("hid") == hid && h.ConvertToDomain(hid));
        h.BuildDomain(root, 101, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(clone, kTlsVa));

        std::vector<uint8_t> blob;
        MbootTrace shared;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), shared));
        for (uint32_t version : {1u, 2u}) {
            shared.header.version = version;
            const auto valid = ReplayMbootTrace("domain_clone", "<mem>", shared);
            MB_CHECK(valid.ok && !valid.Waived() && valid.hid_style_checks == 2);
            auto stale = shared;
            auto read = std::find_if(stale.events.begin(), stale.events.end(), [&](const auto& e) {
                return e.session_handle == hid && e.aux1 == 101u;
            });
            MB_CHECK(read != stale.events.end());
            read->aux0 = read->tls_in[5] = child;
            const auto bad = ReplayMbootTrace("closed_child", "<mem>", stale);
            MB_CHECK(!bad.ok && bad.fail_event_index == read - stale.events.begin() &&
                     bad.error == "unresolved domain object");
        }
    }
    std::printf("  [PASS] cloned domains share child lifetimes across session close and reuse\n");
    // The host fixture has no guest kernel. A missing handle or a malformed
    // pair of vibration buffers must not be mistaken for this limitation.
    {
        SynthIpcHarness h;
        const auto hid = h.OpenService("hid");
        for (uint32_t cmd : {3110u, 3139u, 206u}) {
            std::fill_n(h.tls, 64, 0u);
            h.tls[0] = 6;
            if (cmd == 206) {
                h.tls[0] |= 2u << 16;
                h.tls[1] = 10;
                EncodeXDesc(h.tls + 2, 0x210000, 4, 0);
                EncodeXDesc(h.tls + 4, 0x211000, 16, 1);
            } else {
                h.tls[1] = 0x80000000u | (cmd == 3110 ? 12 : 16);
                h.tls[2] = 3; // PID and one copy handle
                h.tls[5] = 0x30001;
                if (cmd == 3110) h.tls[14] = 0x4000;
                else h.tls[18] = pad::Pointer::kTransferSize;
            }
            h.tls[8] = kSfciMagic;
            h.tls[10] = cmd;
            MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa) && h.tls[6] == 0xE401u);
        }
        MbootTrace fixture;
        std::vector<uint8_t> blob;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), fixture));
        const auto expected = ReplayMbootTrace("expected_failure", "<mem>", fixture);
        MB_CHECK(expected.ok && !expected.Waived());
        const uint32_t first = fixture.events.size() - 3u;
        MB_CHECK(!ReplayMbootTrace("unexpected_success", "<mem>", fixture, {first, 6, 0xE401u}).ok);
        for (uint32_t i = first; i < fixture.events.size(); ++i) fixture.events[i].expected_ipc_res = 0;
        for (uint32_t i = first; i < fixture.events.size(); ++i) {
            auto changed = fixture;
            auto& event = changed.events[i];
            if (event.aux1 == 206) event.in_bufs.back().data.pop_back();
            else event.tls_in[5] = 0;
            const auto bad = ReplayMbootTrace("missing_input", "<mem>", changed);
            MB_CHECK(!bad.ok && bad.fail_event_index == static_cast<int32_t>(i));
            const auto wrong = ReplayMbootTrace("different_error", "<mem>", fixture, {i, 6, 1});
            MB_CHECK(!wrong.ok && wrong.fail_event_index == static_cast<int32_t>(i));
        }
        const auto result = ReplayMbootTrace("kernel_fixture", "<mem>", fixture);
        MB_CHECK(result.ok && result.hid_buffer_waived == 1 && result.hid_transfer_waived == 2);
        std::printf("  [PASS] bounded and counted HID memory fixture exceptions\n");
    }
    // Keep the compatibility reply unchanged. A full table must still count
    // known keys and identify every call omitted from the per-command totals.
    {
        SynthIpcHarness h;
        const auto hid = h.OpenService("hid");
        h.BuildCmif(101, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        MB_CHECK(h.ipc->SnapshotHidDefaults().calls == 0);
        constexpr uint32_t command = 0x7000;
        h.BuildCmif(command, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        MB_CHECK(h.tls[1] == 14 && h.tls[4] == kSfcoMagic && h.tls[6] == 0);
        MB_CHECK(std::all_of(h.tls + 8, h.tls + 12, [](uint32_t v) { return v == 0; }));
        const auto root = h.ConvertToDomain(hid);
        constexpr auto cap = IpcHle::HidDefaultStats::kCapacity;
        for (uint32_t i = 0; i < cap + 2; ++i) {
            h.BuildDomain(root, command + i, nullptr, 0);
            MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
            MB_CHECK(h.tls[1] == 18 && h.tls[8] == kSfcoMagic && h.tls[10] == 0);
            MB_CHECK(std::all_of(h.tls + 12, h.tls + 16, [](uint32_t v) { return v == 0; }));
        }
        h.BuildDomain(root, command, nullptr, 0);
        MB_CHECK(!h.ipc->SendSyncRequest(hid, kTlsVa));
        std::vector<uint8_t> blob;
        MbootTrace defaults;
        MB_CHECK(h.ipc->ExportMbootCompressed(blob));
        MB_CHECK(DeserializeMboot(blob.data(), blob.size(), defaults));
        const auto result = ReplayMbootTrace("hid_defaults", "<mem>", defaults);
        MB_CHECK(result.ok && !result.Waived());
        const auto& stats = result.hid_defaults;
        MB_CHECK(stats.calls == cap + 4 && stats.used == cap && stats.overflow_calls == 3);
        MB_CHECK(!stats.entries[0].domain && stats.entries[0].calls == 1 && stats.entries[0].first_call == 4);
        MB_CHECK(stats.entries[1].domain && stats.entries[1].calls == 2 && stats.entries[1].command == command);
        std::printf("  [PASS] HID defaults counted separately by interface with bounded overflow\n");
    }
    std::printf("mariachii-boot-trace: all Layer 6A self-tests PASS\n");
    return 0;
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

void PrintHidDefaults(const IpcHle::HidDefaultStats& stats) {
    std::printf("{\"calls\":%llu,\"overflow_calls\":%llu,\"protocol\":\"CMIF\","
                "\"result\":0,\"zero_words\":4,\"side_effects\":\"none\",\"entries\":[",
                static_cast<unsigned long long>(stats.calls),
                static_cast<unsigned long long>(stats.overflow_calls));
    for (uint32_t i = 0; i < stats.used; ++i) {
        const auto& e = stats.entries[i];
        std::printf("%s{\"command\":%u,\"domain\":%s,\"object_kind\":%u,\"calls\":%llu,"
                    "\"first_call\":%llu,\"message_type\":%u,\"input_buffers\":%u,\"output_buffers\":%u}",
                    i ? "," : "", e.command, e.domain ? "true" : "false", e.object_kind,
                    static_cast<unsigned long long>(e.calls), static_cast<unsigned long long>(e.first_call),
                    e.message_type, e.inputs, e.outputs);
    }
    std::printf("]}");
}

void PrintJsonReport(const std::vector<ReplayResult>& results, double total_ms) {
    uint32_t passed = 0u;
    for (const auto& r : results) if (r.ok) ++passed;
    std::printf("{\n  \"total\": %zu,\n  \"passed\": %u,\n  \"failed\": %zu,\n  \"elapsed_ms\": %.3f,\n  \"results\": [\n",
                results.size(), passed, results.size() - passed, total_ms);
    for (size_t i = 0u; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf("    {\"id\": \"%s\", \"status\": \"%s\", \"events\": %u, \"checked\": %u, \"waived\": %u, "
                    "\"unresolved_audio\": %u, \"unresolved_storage\": %u, \"untracked_closes\": %u, "
                    "\"hid_transfer_waived\": %u, \"hid_buffer_waived\": %u, "
                    "\"hid_style_checks\": %u, \"gpfifo_checks\": %llu, "
                    "\"presents\": %llu, \"elapsed_ms\": %.3f, \"fail_event\": %d, \"error\": \"%s\", \"hid_defaults\": ",
                    EscapeJson(r.id).c_str(), r.ok ? "PASS" : "FAIL",
                    r.events_replayed, r.events_replayed - r.Waived() - (r.fail_event_index >= 0), r.Waived(),
                    r.unresolved_audio, r.unresolved_storage, r.untracked_closes,
                    r.hid_transfer_waived, r.hid_buffer_waived, r.hid_style_checks,
                    static_cast<unsigned long long>(r.gpfifo_entries_checked),
                    static_cast<unsigned long long>(r.present_milestones),
                    r.elapsed_ms, r.fail_event_index, EscapeJson(r.error).c_str());
        PrintHidDefaults(r.hid_defaults);
        std::printf("}%s\n", (i + 1u < results.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    bool json_out = false;
    std::string trace_path;
    std::string bank_dir;
    std::string filter_glob;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        } else if (std::strcmp(argv[i], "--json") == 0) {
            json_out = true;
        } else if (std::strcmp(argv[i], "--trace") == 0 && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bank") == 0 && i + 1 < argc) {
            bank_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter_glob = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: mariachii-boot-trace (--self-test | --trace <file.mboot[.zst]> | --bank <dir>) [--filter <glob>] [--json]\n");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (self_test) return RunSelfTests();

    std::vector<std::pair<std::string, std::string>> jobs; // (id, path)
    if (!trace_path.empty()) {
        fs::path p(trace_path);
        std::string id = p.filename().string();
        if (id.size() > 10u && id.substr(id.size() - 10u) == ".mboot.zst") id.resize(id.size() - 10u);
        else if (id.size() > 6u && id.substr(id.size() - 6u) == ".mboot") id.resize(id.size() - 6u);
        jobs.emplace_back(id, trace_path);
    } else if (!bank_dir.empty()) {
        fs::path traces_dir = fs::path(bank_dir) / "traces";
        if (!fs::is_directory(traces_dir)) traces_dir = fs::path(bank_dir);
        if (fs::is_directory(traces_dir)) {
            for (const auto& de : fs::directory_iterator(traces_dir)) {
                if (!de.is_regular_file()) continue;
                const std::string fn = de.path().filename().string();
                std::string id;
                if (fn.size() > 10u && fn.substr(fn.size() - 10u) == ".mboot.zst") id = fn.substr(0u, fn.size() - 10u);
                else if (fn.size() > 6u && fn.substr(fn.size() - 6u) == ".mboot") id = fn.substr(0u, fn.size() - 6u);
                else continue;
                if (!filter_glob.empty() && fnmatch(filter_glob.c_str(), id.c_str(), 0) != 0) continue;
                jobs.emplace_back(id, de.path().string());
            }
        }
        std::sort(jobs.begin(), jobs.end());
    } else {
        std::fprintf(stderr, "Specify --self-test, --trace <file>, or --bank <dir>\n");
        return 2;
    }

    const auto all_t0 = std::chrono::steady_clock::now();
    std::vector<ReplayResult> results;
    results.reserve(jobs.size());
    uint32_t failures = 0u;

    for (const auto& [id, fpath] : jobs) {
        MbootTrace trace{};
        std::string err;
        if (!LoadMbootFile(fpath, trace, &err)) {
            ReplayResult r{};
            r.id = id;
            r.path = fpath;
            r.ok = false;
            r.error = "load failed: " + err;
            results.push_back(std::move(r));
            ++failures;
            continue;
        }
        ReplayResult r = ReplayMbootTrace(id, fpath, trace);
        if (!r.ok) ++failures;
        results.push_back(std::move(r));
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - all_t0).count();

    if (json_out) {
        PrintJsonReport(results, total_ms);
    } else {
        for (const auto& r : results) {
            if (r.ok) {
                std::printf("  PASS  %-40s events=%5u waived=%u gpfifo=%6llu presents=%4llu (%.2f ms)\n",
                            r.id.c_str(), r.events_replayed, r.Waived(),
                            static_cast<unsigned long long>(r.gpfifo_entries_checked),
                            static_cast<unsigned long long>(r.present_milestones),
                            r.elapsed_ms);
            } else {
                std::printf("  FAIL  %-40s event=%d | %s\n",
                            r.id.c_str(), r.fail_event_index, r.error.c_str());
            }
        }
        std::printf("Layer 6A (.mboot): %zu/%zu PASS, %u FAIL in %.2f ms\n",
                    results.size() - failures, results.size(), failures, total_ms);
    }
    return failures == 0u ? 0 : 1;
}
