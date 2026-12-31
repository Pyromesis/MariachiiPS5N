// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_nvdrv.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/parallel_recorder.h"
#include "kernel/ipc_hle.h"
#include "kernel/ipc_video.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/ipc_gpu_va.h"
#include "kernel/deadline_sched.h"
#include "kernel/sync_trace.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace mariachii::kernel {
using namespace ipc_internal;


uint64_t IpcHle::ResolveNvMapGpuVa(uint32_t nvmap_handle, uint32_t offset) const {
    if (nvmap_handle == 0u) return 0ull;
    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
    for (size_t i = mc; i > 0; --i) {
        const auto& m = gpu_maps_[i - 1u];
        if (m.handle == nvmap_handle && m.cpu_va != 0 && m.size > 0) {
            if (offset >= m.mem_offset && (offset - m.mem_offset) < m.size) {
                return m.gpu_va + (offset - m.mem_offset);
            }
        }
    }
    return 0ull;
}


uint64_t IpcHle::HandleNx2GsvRequest(uint32_t session_handle, ServiceKind svc,
                                     uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                     const uint32_t* args, uint32_t num_copy_handles,
                                     const uint32_t* copy_handles) {
            auto open_sub = [&](ServiceKind sub_kind, const char* name) {
                const uint32_t h = AllocHandle(sub_kind);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::strncpy(handle_name_[h - 0x10000u], name, 15);
                    handle_name_[h - 0x10000u][15] = '\0';
                }
                platform::Log("ipc: [TIPC] nx2:gsv cmd=%u -> session %s (0x%x)", tipc_cmd, name, h);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
            };
            if (tipc_cmd == 0 || tipc_cmd == 115) { // Handshake / QueryGrantedFeatures -> echo u64
                WriteTipcResponse(tls, msg_type, 0, 0, args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { open_sub(ServiceKind::Nx2Syncpt, "nx2:syncpt"); return kResultSuccess; }
            if (tipc_cmd == 204) { // AttachSyncptMemory(version, max_syncpoints, copy_h[0]=rw, copy_h[1]=ro) -> (req_ev, notify_ev)
                constexpr uint32_t kSyncptValuesOff = 0x40u;
                constexpr uint32_t kSyncptRwSummaryOff = 0x0u;
                constexpr uint32_t kSyncptRoSummaryOff = 0x1040u;
                constexpr uint32_t kSyncptRwBitsOff = 0x100u;
                constexpr uint32_t kSyncptRoBitsOff = 0x1100u;
                const uint32_t ver_req = args[0];
                uint32_t max_sp = args[1];
                const uint32_t cap_sp = (0x1000u - kSyncptValuesOff) / 8u;
                if (max_sp == 0u || max_sp > cap_sp) max_sp = cap_sp;
                uint32_t req_ev = syncpt_req_ev_.load(std::memory_order_relaxed);
                uint32_t notify_ev = syncpt_notify_ev_.load(std::memory_order_relaxed);
                if (req_ev == 0u) req_ev = next_event_handle_++;
                if (notify_ev == 0u) notify_ev = next_event_handle_++;
                uint64_t rw_va = 0, rw_sz = 0, ro_va = 0, ro_sz = 0;
                const bool have_rw = (num_copy_handles >= 1u && tmem_lookup_fn_ &&
                                      tmem_lookup_fn_(tmem_lookup_ctx_, copy_handles[0], &rw_va, &rw_sz));
                const bool have_ro = (num_copy_handles >= 2u && tmem_lookup_fn_ &&
                                      tmem_lookup_fn_(tmem_lookup_ctx_, copy_handles[1], &ro_va, &ro_sz));
                if (have_rw && have_ro && ro_sz >= 0x2000u && fastmem_base_ != nullptr) {
                    uint8_t* ro = fastmem_base_ + ro_va;
                    std::memset(ro, 0, 0x2000u);
                    const uint32_t hdr[8] = {
                        1u,                  // version
                        0u,                  // base id
                        max_sp,              // count
                        kSyncptValuesOff,    // u64 values offset in RO
                        kSyncptRwSummaryOff, // RW summary offset
                        kSyncptRoSummaryOff, // RO summary offset
                        kSyncptRwBitsOff,    // RW armed bits offset
                        kSyncptRoBitsOff,    // RO ack bits offset
                    };
                    std::memcpy(ro, hdr, sizeof(hdr));
                    pthread_mutex_lock(&syncpt_mirror_mtx_);
                    const uint32_t mirror_n = max_sp < kMaxSyncpoints ? max_sp : kMaxSyncpoints;
                    for (uint32_t id = 0; id < mirror_n; ++id) {
                        const uint32_t v = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                        const uint64_t v64 = static_cast<uint64_t>(v);
                        std::memcpy(ro + kSyncptValuesOff + static_cast<size_t>(id) * 8u, &v64, 8);
                        syncpt_mirrored_vals_[id] = v;
                    }
                    syncpt_rw_va_.store(rw_va, std::memory_order_relaxed);
                    syncpt_count_.store(max_sp, std::memory_order_relaxed);
                    syncpt_req_ev_.store(req_ev, std::memory_order_relaxed);
                    syncpt_notify_ev_.store(notify_ev, std::memory_order_relaxed);
                    syncpt_ro_va_.store(ro_va, std::memory_order_release);
                    pthread_mutex_unlock(&syncpt_mirror_mtx_);
                    platform::Log("ipc: [TIPC] nx2:gsv 204 AttachSyncptMemory ver=%u count=%u rw=0x%llx(0x%llx) ro=0x%llx(0x%llx) evs=[0x%x 0x%x]",
                                  ver_req, max_sp,
                                  static_cast<unsigned long long>(rw_va), static_cast<unsigned long long>(rw_sz),
                                  static_cast<unsigned long long>(ro_va), static_cast<unsigned long long>(ro_sz),
                                  req_ev, notify_ev);
                } else {
                    platform::Log("ipc: [TIPC] nx2:gsv 204 AttachSyncptMemory MISSING tmem (ncopy=%u h=[0x%x 0x%x])",
                                  num_copy_handles, copy_handles[0], copy_handles[1]);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, req_ev, notify_ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 305) { open_sub(ServiceKind::Nx2Vi2, "nx2:vi2"); return kResultSuccess; }
            if (tipc_cmd == 497) { open_sub(ServiceKind::Nx2Gpu, "nx2:gpu"); return kResultSuccess; }
            if (tipc_cmd == 602) { open_sub(ServiceKind::GenericStub, "nx2:camera"); return kResultSuccess; }
            if (tipc_cmd == 902 || tipc_cmd == 905 || tipc_cmd == 906 || tipc_cmd == 1002) {
                open_sub(ServiceKind::Nx2Video, tipc_cmd == 1002 ? "nx2:vdec2" : "nx2:vdec");
                return kResultSuccess;
            }
            if (tipc_cmd == 1121) { open_sub(ServiceKind::GenericStub, "nx2:gpu_time"); return kResultSuccess; }
            if (tipc_cmd == 1202) { open_sub(ServiceKind::GenericStub, "nx2:chat"); return kResultSuccess; }
            if (tipc_cmd == 1402) { open_sub(ServiceKind::NvDrv, "nx2:nvsrv"); return kResultSuccess; }
            if (tipc_cmd == 991) { // CalculateDecoderImagePoolBuffer(pref[16], count) -> u64 size, u64 align
                const auto l = CalcDecoderImageLayout(args);
                const uint32_t count = args[16] ? args[16] : 1u;
                constexpr uint32_t kMaxDecoderPoolImgs = 128u;
                constexpr uint64_t kMaxDecoderPoolBytes = 512ull * 1024ull * 1024ull;
                if (count > kMaxDecoderPoolImgs || l.size == 0ull ||
                    static_cast<uint64_t>(count) > kMaxDecoderPoolBytes / l.size) {
                    WriteTipcResponse(tls, msg_type, 0x1c226fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                const uint64_t sz = (l.size * static_cast<uint64_t>(count) + 4095ull) & ~4095ull;
                const uint64_t align = 4096ull;
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32),
                                         static_cast<uint32_t>(align), static_cast<uint32_t>(align >> 32)};
                platform::Log("ipc: [TIPC] nx2:gsv 991 code=%u %ux%u count=%u -> size=0x%llx",
                              l.code, l.width, l.height, count, static_cast<unsigned long long>(sz));
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            struct NativeImgLayout {
                uint32_t width = 0;
                uint32_t height = 0;
                uint64_t pitch = 0;
                uint32_t bh_log2 = 7u;
                uint64_t size = 0;
                uint64_t align = 0x1000ull;
            };
            auto calc_native_img_layout = [](const uint32_t* pref, uint32_t count) -> NativeImgLayout {
                NativeImgLayout l{};
                l.width = (pref[2] & 0xFFFFu) + 1u;
                l.height = (pref[2] >> 16) + 1u;
                const uint64_t pitch_gobs = pref[5];
                const uint32_t bh_log2 = pref[4];
                const uint32_t bpp = (pref[6] == 5u) ? 8u : 4u;
                if (bh_log2 <= 8u && pitch_gobs >= (static_cast<uint64_t>(l.width) * bpp + 63ull) / 64ull &&
                    pitch_gobs <= 4096ull) {
                    l.pitch = pitch_gobs * 64ull;
                    l.bh_log2 = bh_log2;
                } else {
                    l.pitch = ((static_cast<uint64_t>(l.width) * bpp) + 63ull) & ~63ull;
                    l.bh_log2 = 7u;
                }
                const uint64_t block_rows = 1ull << l.bh_log2;
                const uint64_t aligned_h = (static_cast<uint64_t>(l.height) + block_rows - 1ull) & ~(block_rows - 1ull);
                l.size = l.pitch * aligned_h;
                l.align = (64ull * block_rows > 0x1000ull) ? (64ull * block_rows) : 0x1000ull;
                bool tail_zero = true;
                for (uint32_t k = 8u; k < 16u; ++k) {
                    if (pref[k] != 0u) { tail_zero = false; break; }
                }
                if (count == 1u && pref[0] == 0u && pref[1] == 2u && pref[3] == 0u &&
                    pref[4] >= 3u && pref[4] <= 8u && pref[6] == 1u &&
                    (pref[7] == 1u || pref[7] == 2u) &&
                    l.pitch == static_cast<uint64_t>(pref[5]) * 64ull && tail_zero) {
                    l.align = 0x1000ull;
                }
                return l;
            };
            auto calc_native_img_size = [&](const uint32_t* pref) -> uint64_t {
                const uint64_t sz = calc_native_img_layout(pref, 1u).size;
                return sz > 0ull ? sz : 0x1000000ull;
            };
            if (tipc_cmd == 435) { // CalculateNativeImageSize(pref[16], count) -> u64 size
                const uint32_t count = args[16] ? args[16] : 1u;
                const uint64_t sz = calc_native_img_size(args) * static_cast<uint64_t>(count);
                const uint32_t out[2] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 1510 || tipc_cmd == 1291 ||
                tipc_cmd == 391 || tipc_cmd == 691 || tipc_cmd == 891 || tipc_cmd == 1691) {
                const uint32_t count = args[16] ? args[16] : 1u;
                const auto l = calc_native_img_layout(args, count);
                const uint64_t sz = (l.size > 0ull ? l.size : 0x400000ull) * static_cast<uint64_t>(count);
                const uint64_t align = l.align;
                static uint32_t s_gsv_calc_logs = 0u;
                if (++s_gsv_calc_logs <= 16u) {
                    platform::Log("ipc: nx2:gsv %u calc_pool count=%u dims=0x%x fmt=0x%x -> sz=0x%llx align=0x%llx",
                                  tipc_cmd, count, args[2], args[1],
                                  static_cast<unsigned long long>(sz), static_cast<unsigned long long>(align));
                }
                const uint32_t out[4] = {static_cast<uint32_t>(sz), static_cast<uint32_t>(sz >> 32),
                                         static_cast<uint32_t>(align), static_cast<uint32_t>(align >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 111) { // CreateNativeMemory(u8 mode, u64 size) -> u32 id
                const uint32_t id = next_nvmap_handle_++;
                const uint64_t sz = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                pthread_mutex_lock(&vdec_img_mtx_);
                native_mems_.push_back({id, 0ull, sz, 0u, 0ull, false});
                pthread_mutex_unlock(&vdec_img_mtx_);
                static uint32_t s_gsv_cmem_logs = 0u;
                if (++s_gsv_cmem_logs <= 16u) {
                    platform::Log("ipc: nx2:gsv 111 CreateNativeMemory mode=%u sz=0x%llx -> id=%u",
                                  args[0], static_cast<unsigned long long>(sz), id);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, &id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 114 || tipc_cmd == 423) { // BindNativeMemory / BindNativeGpuMemory
                const uint32_t id = args[0];
                const uint64_t addr = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                const uint64_t sz = static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                const bool is_gpu_va = (tipc_cmd == 423);
                const uint32_t parent = is_gpu_va ? args[5] : 0u;
                const uint64_t parent_off = is_gpu_va
                    ? (static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32))
                    : 0ull;
                bool found = false;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (auto& m : native_mems_) {
                    if (m.id == id) {
                        m.addr = addr;
                        if (m.size == 0) m.size = sz;
                        m.parent = parent;
                        m.parent_offset = parent_off;
                        m.is_gpu_va = is_gpu_va;
                        found = true;
                        break;
                    }
                }
                if (!found) native_mems_.push_back({id, addr, sz, parent, parent_off, is_gpu_va});
                pthread_mutex_unlock(&vdec_img_mtx_);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 911) { // CreateDecoderImage(pref[16], count, mem_id) -> u32 first id
                const uint32_t count = args[16] ? args[16] : 1u;
                const uint32_t mem_id = args[17];
                const auto l = CalcDecoderImageLayout(args);
                constexpr uint32_t kMaxDecoderPoolImgs = 128u;
                constexpr uint64_t kMaxDecoderPoolBytes = 512ull * 1024ull * 1024ull;
                if (count > kMaxDecoderPoolImgs || l.size == 0ull ||
                    static_cast<uint64_t>(count) > kMaxDecoderPoolBytes / l.size ||
                    count > (UINT32_MAX - next_nvmap_handle_)) {
                    WriteTipcResponse(tls, msg_type, 0x1c226fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                const uint32_t first = next_nvmap_handle_;
                next_nvmap_handle_ += count;
                uint64_t mem_addr = 0;
                bool mem_is_gpu = false;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (const auto& m : native_mems_) {
                    if (m.id == mem_id) { mem_addr = m.addr; mem_is_gpu = m.is_gpu_va; break; }
                }
                for (uint32_t i = 0; i < count; ++i) {
                    DecoderImgEntry e{};
                    e.id = first + i;
                    e.mem_id = mem_id;
                    e.offset = l.size * static_cast<uint64_t>(i);
                    e.size = l.size;
                    std::memcpy(e.pref, args, sizeof(e.pref));
                    e.gpu_read = false;
                    decoder_imgs_.push_back(e);
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                platform::Log("ipc: [TIPC] nx2:gsv 911 decoder images %u..%u %ux%u code=%u mem=%u addr=0x%llx gpuva=%u",
                              first, first + count - 1u, l.width, l.height, l.code, mem_id,
                              static_cast<unsigned long long>(mem_addr), mem_is_gpu ? 1u : 0u);
                WriteTipcResponse(tls, msg_type, 0, 0, &first, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 961 || tipc_cmd == 361 || tipc_cmd == 861) { // GetCpuUserImageDescriptor / FeatureCpuImageDescriptor -> 32 words
                const uint32_t id = args[0];
                uint32_t words[32]{};
                bool found_cpu_img = false;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (const auto& img : decoder_imgs_) {
                    if (img.id == id) {
                        if (img.is_chat_camera) {
                            const auto l = calc_native_img_layout(img.pref, 1u);
                            words[0] = 0x8u;
                            words[2] = static_cast<uint32_t>(img.offset);
                            words[4] = static_cast<uint32_t>(l.pitch);
                        } else {
                            const auto l = CalcDecoderImageLayout(img.pref);
                            words[0] = l.is_nv12 ? 0xAu : (l.is_bgra ? 0x9u : 0x8u);
                            words[2] = static_cast<uint32_t>(img.offset);
                            words[4] = static_cast<uint32_t>(l.pitch);
                            if (l.is_nv12) {
                                words[6] = static_cast<uint32_t>(img.offset + l.chroma_offset);
                                words[8] = static_cast<uint32_t>(l.pitch);
                            }
                        }
                        found_cpu_img = true;
                        break;
                    }
                }
                if (!found_cpu_img) {
                    for (const auto& img : native_imgs_) {
                        if (img.id == id) {
                            const auto l = calc_native_img_layout(img.pref, 1u);
                            words[0] = 0x8u;
                            words[2] = static_cast<uint32_t>(img.offset);
                            words[4] = static_cast<uint32_t>(l.pitch);
                            found_cpu_img = true;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                static uint32_t s_961_logs = 0;
                if (s_961_logs < 8u) {
                    ++s_961_logs;
                    platform::Log("ipc: [TIPC] nx2:gsv %u img=%u found=%d -> kind=0x%x off=0x%x pitch=0x%x coff=0x%x",
                                  tipc_cmd, id, found_cpu_img ? 1 : 0, words[0], words[2], words[4], words[6]);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, words, 32);
                return kResultSuccess;
            }
            if (tipc_cmd == 426 || tipc_cmd == 428) { // MapNativeImage / QueryNativeImage(id) -> 37 words
                const uint32_t id = args[0];
                const bool is_map = (tipc_cmd == 426);
                uint32_t words[37]{};
                auto fill_desc = [&](uint64_t gpu_addr, uint64_t offset, uint64_t size, uint32_t dims) {
                    if (gpu_addr != 0 && size != 0) {
                        const uint64_t last = gpu_addr + size - 1ull;
                        words[0] = static_cast<uint32_t>(gpu_addr);
                        words[1] = static_cast<uint32_t>(gpu_addr >> 32);
                        words[2] = static_cast<uint32_t>(last);
                        words[3] = static_cast<uint32_t>(last >> 32);
                    }
                    uint32_t* desc = words + 4;
                    desc[0] = 1u;
                    desc[2] = dims;
                    desc[8] = 0x01000001u;
                    desc[9] = 1u;
                    desc[10] = is_map ? 0u : static_cast<uint32_t>(offset);
                    desc[11] = static_cast<uint32_t>(size);
                };
                bool found = false;
                uint64_t map_gpu_va = 0;
                uint64_t map_cpu_va = 0;
                uint64_t map_size = 0;
                bool map_is_alias = false;
                bool need_gmmu_map = false;
                bool decoder_oob = false;
                bool need_relayout = false;
                uint64_t relayout_cpu_va = 0;
                uint32_t relayout_pref[16]{};
                pthread_mutex_lock(&vdec_img_mtx_);
                for (auto& img : decoder_imgs_) {
                    if (img.id == id) {
                        found = true;
                        uint64_t cpu_addr = 0;
                        uint64_t mem_base_addr = 0;
                        bool mem_is_gpu = false;
                        bool mem_found = false;
                        for (const auto& m : native_mems_) {
                            if (m.id == img.mem_id) {
                                mem_found = true;
                                if (m.size != 0ull && (img.offset > m.size || img.size > m.size - img.offset)) {
                                    decoder_oob = true;
                                } else {
                                    mem_base_addr = m.addr;
                                    cpu_addr = m.addr != 0 ? (m.addr + img.offset) : 0ull;
                                    mem_is_gpu = m.is_gpu_va;
                                }
                                break;
                            }
                        }
                        if (!mem_found || decoder_oob) {
                            decoder_oob = true;
                            break;
                        }
                        if (!img.is_chat_camera) img.gpu_read = true;
                        uint64_t gpu_addr = 0;
                        if (is_map && cpu_addr != 0 && img.size != 0) {
                            const uint64_t backing_cpu = mem_is_gpu ? TranslateGpuVaLockFree(cpu_addr) : cpu_addr;
                            if (!img.primary_mapped) {
                                gpu_addr = cpu_addr;
                                img.primary_mapped = true;
                                need_gmmu_map = !mem_is_gpu && (TranslateGpuVaLockFree(cpu_addr) == 0);
                                img.mapped_here |= need_gmmu_map;
                            } else {
                                // Distinct alias GPU VA for simultaneous 426 maps (e.g. different permissions)
                                // so guest address-space mapping trees never collide on duplicate GPU VAs.
                                const uint64_t aligned_sz = (img.size + 0xFFFFull) & ~0xFFFFull;
                                gpu_addr = next_decoder_alias_va_;
                                next_decoder_alias_va_ += aligned_sz;
                                img.alias_gpu_vas.push_back(gpu_addr);
                                ++active_decoder_aliases_;
                                map_is_alias = true;
                                need_gmmu_map = (backing_cpu != 0 && backing_cpu < memory::kFastmemSize);
                            }
                            ++img.gpu_maps;
                            map_gpu_va = gpu_addr;
                            map_cpu_va = backing_cpu;
                            map_size = img.size;
                        }
                        if (!img.is_chat_camera && img.pitch_frame && cpu_addr != 0) {
                            const uint64_t backing = mem_is_gpu ? TranslateGpuVaLockFree(cpu_addr) : cpu_addr;
                            if (backing >= 0x100000ull && backing < memory::kFastmemSize) {
                                need_relayout = true;
                                relayout_cpu_va = backing;
                                std::memcpy(relayout_pref, img.pref, sizeof(relayout_pref));
                                img.pitch_frame = false;
                            }
                        }
                        fill_desc(gpu_addr, img.offset, img.size, img.pref[2]);
                        if (!is_map && img.is_chat_camera && mem_base_addr != 0ull) {
                            words[2] = static_cast<uint32_t>(mem_base_addr);
                            words[3] = static_cast<uint32_t>(mem_base_addr >> 32);
                        }
                        break;
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                if (decoder_oob) {
                    WriteTipcResponse(tls, msg_type, 0x1c226fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                if (need_relayout && fastmem_base_ != nullptr) {
                    const auto rl = CalcDecoderImageLayout(relayout_pref);
                    if (!rl.is_nv12 && rl.size > 0 && rl.size <= 32ull * 1024 * 1024 && rl.pitch >= 4 &&
                        relayout_cpu_va + rl.size < memory::kFastmemSize) {
                        std::vector<uint8_t> lin(static_cast<size_t>(rl.size));
                        std::memcpy(lin.data(), fastmem_base_ + relayout_cpu_va, lin.size());
                        if (rl.is_bgra) {
                            for (size_t k = 0; k + 3 < lin.size(); k += 4) std::swap(lin[k], lin[k + 2]);
                        }
                        const uint64_t tiled_sz = rl.pitch * ((static_cast<uint64_t>(rl.height) + 127ull) & ~127ull);
                        std::vector<uint8_t> tiled(static_cast<size_t>(std::max<uint64_t>(lin.size(), tiled_sz)), 0);
                        gpu::SwizzleBlockLinear(tiled.data(), lin.data(),
                                                static_cast<uint32_t>(rl.pitch / 4u), rl.height, 4u, 16u);
                        const size_t copy_sz = std::min<size_t>(tiled.size(), static_cast<size_t>(rl.size));
                        std::memcpy(fastmem_base_ + relayout_cpu_va, tiled.data(), copy_sz);
                        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), relayout_cpu_va, copy_sz);
                    }
                }
                if (is_map && need_gmmu_map && map_gpu_va != 0 && map_cpu_va != 0 &&
                    map_cpu_va < memory::kFastmemSize && map_size != 0) {
                    AddGpuMap({map_gpu_va, map_cpu_va, map_size}, true);
                    static uint32_t s_426_logs = 0;
                    if (s_426_logs < 6u) {
                        ++s_426_logs;
                        platform::Log("ipc: [TIPC] nx2:gsv 426 decoder img=%u mapped %s at 0x%llx -> cpu=0x%llx (+0x%llx)",
                                      id, map_is_alias ? "alias" : "primary",
                                      static_cast<unsigned long long>(map_gpu_va),
                                      static_cast<unsigned long long>(map_cpu_va),
                                      static_cast<unsigned long long>(map_size));
                    }
                }
                if (!found) { // 429 / 1211 images (native image pools, e.g. GameChat camera pools)
                    uint64_t n_map_gpu_va = 0;
                    uint64_t n_map_cpu_va = 0;
                    uint64_t n_map_size = 0;
                    bool n_need_gmmu_map = false;
                    pthread_mutex_lock(&vdec_img_mtx_);
                    for (auto& img : native_imgs_) {
                        if (img.id == id) {
                            const auto nl = calc_native_img_layout(img.pref, 1u);
                            const uint64_t eff_sz = nl.size > 0 ? nl.size : img.size;
                            uint64_t cpu_addr = 0;
                            bool mem_is_gpu = false;
                            for (const auto& m : native_mems_) {
                                if (m.id == img.mem_id) {
                                    cpu_addr = m.addr != 0 ? (m.addr + img.offset) : 0ull;
                                    mem_is_gpu = m.is_gpu_va;
                                    break;
                                }
                            }
                            uint64_t gpu_addr = 0;
                            if (is_map && cpu_addr != 0 && eff_sz != 0) {
                                const uint64_t backing_cpu = mem_is_gpu ? TranslateGpuVaLockFree(cpu_addr) : cpu_addr;
                                if (!img.primary_mapped) {
                                    gpu_addr = cpu_addr;
                                    img.primary_mapped = true;
                                    n_need_gmmu_map = !mem_is_gpu && (TranslateGpuVaLockFree(cpu_addr) == 0);
                                    img.mapped_here |= n_need_gmmu_map;
                                } else {
                                    const uint64_t aligned_sz = (eff_sz + 0xFFFFull) & ~0xFFFFull;
                                    gpu_addr = next_decoder_alias_va_;
                                    next_decoder_alias_va_ += aligned_sz;
                                    img.alias_gpu_vas.push_back(gpu_addr);
                                    ++active_decoder_aliases_;
                                    n_need_gmmu_map = (backing_cpu != 0 && backing_cpu < memory::kFastmemSize);
                                }
                                ++img.gpu_maps;
                                n_map_gpu_va = gpu_addr;
                                n_map_cpu_va = backing_cpu;
                                n_map_size = eff_sz;
                            }
                            fill_desc(gpu_addr, img.offset, eff_sz, img.pref[2]);
                            // Non-decoder native images return image_offset in words[2..3], desc[8]=1, desc[10]=0.
                            words[2] = static_cast<uint32_t>(img.offset);
                            words[3] = static_cast<uint32_t>(img.offset >> 32);
                            words[4 + 1] = img.pref[1];
                            words[4 + 4] = nl.bh_log2;
                            words[4 + 5] = static_cast<uint32_t>(nl.pitch / 64ull);
                            words[4 + 8] = 1u;
                            words[4 + 10] = 0u;
                            static uint32_t s_gsv_nimg_logs = 0u;
                            if (++s_gsv_nimg_logs <= 16u) {
                                platform::Log("ipc: nx2:gsv %u native_img id=%u mem=%u addr=0x%llx off=0x%llx sz=0x%llx dims=0x%x bh=%u pitch64=%u",
                                              tipc_cmd, id, img.mem_id,
                                              static_cast<unsigned long long>(gpu_addr),
                                              static_cast<unsigned long long>(img.offset),
                                              static_cast<unsigned long long>(eff_sz),
                                              img.pref[2], nl.bh_log2, static_cast<uint32_t>(nl.pitch / 64ull));
                            }
                            break;
                        }
                    }
                    pthread_mutex_unlock(&vdec_img_mtx_);
                    if (is_map && n_need_gmmu_map && n_map_gpu_va != 0 && n_map_cpu_va != 0 &&
                        n_map_cpu_va < memory::kFastmemSize && n_map_size != 0) {
                        AddGpuMap({n_map_gpu_va, n_map_cpu_va, n_map_size}, true);
                    }
                }
                WriteTipcResponse(tls, msg_type, 0, 0, words, 37);
                return kResultSuccess;
            }
            if (tipc_cmd == 427 || tipc_cmd == 912 || tipc_cmd == 112) {
                // 427 UnmapNativeImage(handle, as, addr, last), 912 DestroyDecoderImage(id), 112 DestroyNativeMemory(id)
                const uint32_t id = args[0];
                const uint64_t unmap_va =
                    (tipc_cmd == 427) ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32)) : 0ull;
                std::vector<std::pair<uint64_t, uint64_t>> unmaps;
                auto drop_all = [&](auto& img) {
                    img.gpu_maps = 0;
                    img.primary_mapped = false;
                    const uint32_t acnt = static_cast<uint32_t>(img.alias_gpu_vas.size());
                    for (uint64_t ava : img.alias_gpu_vas) {
                        unmaps.emplace_back(ava, img.size);
                    }
                    img.alias_gpu_vas.clear();
                    if (acnt > 0u) {
                        active_decoder_aliases_ = (acnt >= active_decoder_aliases_) ? 0u : (active_decoder_aliases_ - acnt);
                        if (active_decoder_aliases_ == 0u) next_decoder_alias_va_ = 0xB000000000ull;
                    }
                    if (img.mapped_here) {
                        img.mapped_here = false;
                        for (const auto& m : native_mems_) {
                            if (m.id == img.mem_id && m.addr != 0) {
                                unmaps.emplace_back(m.addr + img.offset, img.size);
                                break;
                            }
                        }
                    }
                };
                auto unmap_one = [&](auto& img) {
                    --img.gpu_maps;
                    auto ait = std::find(img.alias_gpu_vas.begin(), img.alias_gpu_vas.end(), unmap_va);
                    if (ait != img.alias_gpu_vas.end()) {
                        img.alias_gpu_vas.erase(ait);
                        if (active_decoder_aliases_ > 0u && --active_decoder_aliases_ == 0u) {
                            next_decoder_alias_va_ = 0xB000000000ull;
                        }
                        unmaps.emplace_back(unmap_va, img.size);
                    } else if (img.primary_mapped) {
                        uint64_t cpu_addr = 0;
                        for (const auto& m : native_mems_) {
                            if (m.id == img.mem_id && m.addr != 0) { cpu_addr = m.addr + img.offset; break; }
                        }
                        if (unmap_va == 0 || unmap_va == cpu_addr) {
                            img.primary_mapped = false;
                            if (img.gpu_maps > 0u && img.mapped_here && cpu_addr != 0) {
                                img.mapped_here = false;
                                unmaps.emplace_back(cpu_addr, img.size);
                            }
                        }
                    }
                    if (img.gpu_maps == 0u) {
                        drop_all(img);
                    }
                };
                if (tipc_cmd == 112) pthread_mutex_lock(&vdec_write_mtx_);
                pthread_mutex_lock(&vdec_img_mtx_);
                if (tipc_cmd == 427) {
                    bool unmapped_dec = false;
                    for (auto& img : decoder_imgs_) {
                        if (img.id == id && img.gpu_maps > 0u) {
                            unmap_one(img);
                            unmapped_dec = true;
                            break;
                        }
                    }
                    if (!unmapped_dec) {
                        for (auto& img : native_imgs_) {
                            if (img.id == id && img.gpu_maps > 0u) {
                                unmap_one(img);
                                break;
                            }
                        }
                    }
                } else if (tipc_cmd == 912) {
                    for (auto it = decoder_imgs_.begin(); it != decoder_imgs_.end(); ++it) {
                        if (it->id == id) {
                            drop_all(*it);
                            decoder_imgs_.erase(it);
                            break;
                        }
                    }
                } else { // 112 DestroyNativeMemory (waits for in-flight vdec writes under vdec_write_mtx_)
                    for (auto& img : decoder_imgs_) {
                        if (img.mem_id == id && (img.mapped_here || !img.alias_gpu_vas.empty())) {
                            drop_all(img);
                        }
                    }
                    for (auto& img : native_imgs_) {
                        if (img.mem_id == id && (img.mapped_here || !img.alias_gpu_vas.empty())) {
                            drop_all(img);
                        }
                    }
                    for (auto it = native_mems_.begin(); it != native_mems_.end(); ++it) {
                        if (it->id == id) { native_mems_.erase(it); break; }
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                if (tipc_cmd == 112) pthread_mutex_unlock(&vdec_write_mtx_);
                for (const auto& u : unmaps) {
                    if (u.first != 0 && u.second != 0) {
                        AddGpuMap({u.first, 0ull, u.second, 0u, 0ull}, true);
                    }
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 1211) {
                const uint32_t count = args[16] ? args[16] : 1u;
                const uint32_t mem_id = args[17];
                const uint64_t img_sz = calc_native_img_size(args);
                const uint32_t id = next_nvmap_handle_;
                next_nvmap_handle_ += count;
                uint64_t zero_cpu_va = 0ull;
                uint64_t zero_bytes = 0ull;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (uint32_t i = 0; i < count; ++i) {
                    DecoderImgEntry e{};
                    e.id = id + i;
                    e.mem_id = mem_id;
                    e.offset = img_sz * static_cast<uint64_t>(i);
                    e.size = img_sz;
                    e.is_chat_camera = true;
                    std::memcpy(e.pref, args, sizeof(e.pref));
                    decoder_imgs_.push_back(e);
                }
                for (const auto& m : native_mems_) {
                    if (m.id == mem_id && m.addr != 0ull) {
                        const uint64_t backing = m.is_gpu_va ? TranslateGpuVaLockFree(m.addr) : m.addr;
                        const uint64_t total_sz = img_sz * static_cast<uint64_t>(count);
                        const uint64_t cap_sz = (m.size != 0ull && m.size < total_sz) ? m.size : total_sz;
                        if (backing >= 0x100000ull && backing < memory::kFastmemSize &&
                            cap_sz > 0ull && cap_sz <= 64ull * 1024ull * 1024ull &&
                            backing + cap_sz < memory::kFastmemSize) {
                            zero_cpu_va = backing;
                            zero_bytes = cap_sz;
                        }
                        break;
                    }
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                if (fastmem_base_ != nullptr && zero_cpu_va != 0ull && zero_bytes != 0ull) {
                    std::memset(fastmem_base_ + zero_cpu_va, 0, static_cast<size_t>(zero_bytes));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), zero_cpu_va, static_cast<size_t>(zero_bytes));
                }
                platform::Log("ipc: [TIPC] nx2:gsv 1211 chat camera pool %u..%u dims=0x%x size=0x%llx mem=%u zeroed=0x%llx",
                              id, id + count - 1u, args[2], static_cast<unsigned long long>(img_sz),
                              mem_id, static_cast<unsigned long long>(zero_bytes));
                WriteTipcResponse(tls, msg_type, 0, 0, &id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 429 ||
                tipc_cmd == 311 || tipc_cmd == 321 || tipc_cmd == 615 || tipc_cmd == 811 || tipc_cmd == 1611) {
                const uint32_t count = args[16] ? args[16] : 1u;
                const uint32_t mem_id = args[17];
                const uint64_t img_sz = calc_native_img_size(args);
                const uint32_t id = next_nvmap_handle_;
                next_nvmap_handle_ += count;
                pthread_mutex_lock(&vdec_img_mtx_);
                for (uint32_t i = 0; i < count; ++i) {
                    NativeImgEntry e{};
                    e.id = id + i;
                    e.mem_id = mem_id;
                    e.offset = img_sz * static_cast<uint64_t>(i);
                    e.size = img_sz;
                    std::memcpy(e.pref, args, sizeof(e.pref));
                    native_imgs_.push_back(e);
                }
                pthread_mutex_unlock(&vdec_img_mtx_);
                platform::Log("ipc: [TIPC] nx2:gsv %u native images %u..%u dims=0x%x size=0x%llx mem=%u",
                              tipc_cmd, id, id + count - 1u, args[2], static_cast<unsigned long long>(img_sz), mem_id);
                WriteTipcResponse(tls, msg_type, 0, 0, &id, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 901 || tipc_cmd == 903 || tipc_cmd == 1001 || tipc_cmd == 1003 ||
                tipc_cmd == 1111 || tipc_cmd == 430 || tipc_cmd == 434 || tipc_cmd == 314 || tipc_cmd == 315) {
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            platform::Log("ipc: [TIPC] svc=nx2:gsv(0x%x) cmd=%u args=[0x%x 0x%x] -> OK",
                          session_handle, tipc_cmd, args[0], args[1]);
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
}

uint64_t IpcHle::HandleNx2SyncptRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                        uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                        const uint32_t* args) {
            if (tipc_cmd != 103 && tipc_cmd != 201 && tipc_cmd != 202) {
                platform::Log("ipc: [TIPC] svc=nx2:syncpt(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, args[0], args[1]);
            }
            auto syncpt_event_for = [&](uint32_t slot_id) -> uint32_t {
                const uint32_t idx = slot_id & 31u;
                if (nx2_syncpt_events_[idx] == 0) {
                    const uint32_t h = next_event_handle_++;
                    TagEventName(h, "nx2:syncpt");
                    __atomic_store_n(&nx2_syncpt_events_[idx], h, __ATOMIC_RELEASE);
                    RegisterGpuSyncptEvent(h);
                }
                return nx2_syncpt_events_[idx];
            };
            if (tipc_cmd == 0) {
                WriteTipcResponse(tls, msg_type, 0, 0, args, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 1) { // GetCount -> 32
                const uint32_t out[1] = {32u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 22) { // GetSlotEvent -> copy handle event
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, syncpt_event_for(args[0]));
                return kResultSuccess;
            }
            if (tipc_cmd == 103) { // QueryCounter(~syncpt) -> (u64 value, u8 valid)
                const uint32_t sp = (~args[0]) % kMaxSyncpoints;
                const uint32_t val = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                if (IsGpuSyncpt(sp) && val < __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE)) {
                    syncpt1_poll_req_.store(true, std::memory_order_release);
                    pthread_mutex_lock(&gpu_mtx_);
                    pthread_cond_signal(&gpu_cv_);
                    pthread_mutex_unlock(&gpu_mtx_);
                }
                const uint32_t out[3] = {val, 0u, 1u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 3);
                return kResultSuccess;
            }
            if (tipc_cmd == 201) { // RequestSlotEvent(slot, ~syncpt, u64 value, mode)
                const uint32_t slot_id = args[0];
                const uint32_t widx_clr = slot_id & 31u;
                const uint32_t ev = syncpt_event_for(slot_id);
                const uint32_t sp = (~args[1]) % kMaxSyncpoints;
                const uint32_t target = args[2];
                // Disarm any stale waiter previously attached to this slot across all syncpoint
                // backends before clearing and re-arming ev, preventing cross-syncpt spurious wakes.
                pthread_mutex_lock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&vdec_wait_mtx_);
                for (const auto& kv : vdec_sessions_) {
                    if (kv.second) {
                        kv.second->waiters[widx_clr].active = false;
                        kv.second->waiters[widx_clr].val = 0u;
                        kv.second->waiters[widx_clr].ev = 0u;
                    }
                }
                pthread_mutex_unlock(&vdec_wait_mtx_);
                pthread_mutex_unlock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&gpu_mtx_);
                if (syncpt1_waiters_[widx_clr].active) {
                    syncpt1_waiters_[widx_clr].active = false;
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                }
                pthread_mutex_unlock(&gpu_mtx_);
                pthread_mutex_lock(&vi2_pace_mtx_);
                if (vi2_rel_waiters_[widx_clr].active) {
                    vi2_rel_waiters_[widx_clr].active = false;
                    if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, ev);
                if (sp >= kVdecSyncptBase && sp < kVdecSyncptBase + kVdecSyncptCount) {
                    std::shared_ptr<VdecSession> vsess;
                    pthread_mutex_lock(&vdec_sessions_mtx_);
                    for (const auto& kv : vdec_sessions_) {
                        if (kv.second && kv.second->syncpt == sp) { vsess = kv.second; break; }
                    }
                    pthread_mutex_unlock(&vdec_sessions_mtx_);
                    pthread_mutex_lock(&vdec_wait_mtx_);
                    const uint32_t cur_v = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    const bool reached = (cur_v >= target) || !vsess;
                    if (!reached) {
                        vsess->waiters[slot_id & 31u] = {true, target, ev};
                    }
                    pthread_mutex_unlock(&vdec_wait_mtx_);
                    if (!reached && vsess) {
                        vsess->engine.NotifySyncptWaiter();
                    }
                    if (reached && signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                } else if (IsGpuSyncpt(sp)) {
                    const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    const uint32_t sub_sp = __atomic_load_n(&submitted_gpu_syncpt_[sp], __ATOMIC_ACQUIRE);
                    if (cur_sp >= target || target > sub_sp) {
                        if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    } else {
                        const uint32_t widx = slot_id & 31u;
                        pthread_mutex_lock(&gpu_mtx_);
                        const uint32_t recheck = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                        if (recheck >= target) {
                            pthread_mutex_unlock(&gpu_mtx_);
                            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                        } else {
                            if (!syncpt1_waiters_[widx].active) ++active_syncpt1_waiters_;
                            syncpt1_waiters_[widx] = {true, sp, target, ev};
                            if (!gpu_wait_mask_.fetch_or(1u << sp, std::memory_order_relaxed))
                                gpu_wait_armed_ns_.store(platform::NowNs(), std::memory_order_relaxed);
                            sync_trace::Record(
                                sync_trace::Kind::WaitArmed, gpu_present_submitted_, 0ull,
                                submit_seq_counter_, 0u, widx,
                                sync_trace::PackSpScope(static_cast<uint8_t>(sp), 1u, 0u, 0u),
                                target, recheck, ev, 0u);
                            pthread_cond_signal(&gpu_cv_);
                            pthread_mutex_unlock(&gpu_mtx_);
                        }
                    }
                } else if (sp == kVi2ReleaseSyncpt) {
                    vi2_rel_wait_seen_.store(true, std::memory_order_release);
                    const uint32_t cur_rel = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE);
                    const uint32_t issued = vi2_rel_issued_.load(std::memory_order_acquire);
                    if (cur_rel >= target || target > issued || vsync_stop_.load(std::memory_order_acquire)) {
                        if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                    } else {
                        vi2_rel_wait_seen_.store(true, std::memory_order_release);
                        const uint32_t widx = slot_id & 31u;
                        pthread_mutex_lock(&vi2_pace_mtx_);
                        const uint32_t recheck = __atomic_load_n(&syncpoints_[kVi2ReleaseSyncpt], __ATOMIC_ACQUIRE);
                        if (recheck >= target || vsync_stop_.load(std::memory_order_acquire)) {
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                        } else {
                            if (!vi2_rel_waiters_[widx].active) ++active_vi2_rel_waiters_;
                            vi2_rel_waiters_[widx] = {true, target, ev};
                            pthread_mutex_unlock(&vi2_pace_mtx_);
                        }
                    }
                } else {
                    if (syncpoints_[sp] < target) {
                        syncpoints_[sp] = target;
                        MirrorSyncptValue(sp, target);
                    }
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // CancelSlotEvent: nn::syncpt ALWAYS waits on the slot event after cancel!
                const uint32_t slot_id = args[0];
                const uint32_t widx = slot_id & 31u;
                pthread_mutex_lock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&vdec_wait_mtx_);
                for (const auto& kv : vdec_sessions_) {
                    if (kv.second) {
                        kv.second->waiters[widx].active = false;
                        kv.second->waiters[widx].val = 0u;
                        kv.second->waiters[widx].ev = 0u;
                    }
                }
                pthread_mutex_unlock(&vdec_wait_mtx_);
                pthread_mutex_unlock(&vdec_sessions_mtx_);
                pthread_mutex_lock(&gpu_mtx_);
                if (syncpt1_waiters_[widx].active) {
                    syncpt1_waiters_[widx].active = false;
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                }
                pthread_mutex_unlock(&gpu_mtx_);
                pthread_mutex_lock(&vi2_pace_mtx_);
                if (vi2_rel_waiters_[widx].active) {
                    vi2_rel_waiters_[widx].active = false;
                    if (active_vi2_rel_waiters_ > 0u) --active_vi2_rel_waiters_;
                }
                pthread_mutex_unlock(&vi2_pace_mtx_);
                const uint32_t ev = syncpt_event_for(slot_id);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
}

uint64_t IpcHle::HandleNx2GpuRequest(uint32_t session_handle, uint32_t slot, ServiceKind svc,
                                     uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                     const uint32_t* args) {
#ifndef MARIACHII_PUBLIC_BUILD
            if (present_count_ == 0u) {
                static uint32_t s_nx2gpu_zero_pres_cnt = 0u;
                static uint32_t s_nx2gpu_hist_101 = 0u, s_nx2gpu_hist_102 = 0u;
                static uint32_t s_nx2gpu_hist_21x[6]{};
                if (tipc_cmd == 101u) ++s_nx2gpu_hist_101;
                else if (tipc_cmd == 102u) ++s_nx2gpu_hist_102;
                else if (tipc_cmd >= 211u && tipc_cmd <= 216u) ++s_nx2gpu_hist_21x[tipc_cmd - 211u];
                const uint32_t n = ++s_nx2gpu_zero_pres_cnt;
                if (n == 500u || n == 2000u || n == 8000u) {
                    platform::Log("ipc: [TIPC] nx2:gpu pre-present #%u hist 101=%u 102=%u 211..216=[%u,%u,%u,%u,%u,%u] last_cmd=%u args=[0x%x 0x%x]",
                                  n, s_nx2gpu_hist_101, s_nx2gpu_hist_102,
                                  s_nx2gpu_hist_21x[0], s_nx2gpu_hist_21x[1], s_nx2gpu_hist_21x[2],
                                  s_nx2gpu_hist_21x[3], s_nx2gpu_hist_21x[4], s_nx2gpu_hist_21x[5],
                                  tipc_cmd, args[0], args[1]);
                }
            }
#endif
            if (ipc_calls_ > 150 && tipc_cmd != 101 && tipc_cmd != 102 &&
                !(tipc_cmd >= 211 && tipc_cmd <= 216)) {
                platform::Log("ipc: [TIPC] svc=nx2:gpu(0x%x) cmd=%u args=[0x%x 0x%x]",
                              session_handle, tipc_cmd, args[0], args[1]);
            }
            auto gpu_event_for = [&](uint32_t id) -> uint32_t {
                const uint32_t idx = id & 31u;
                if (nx2_gpu_events_[idx] == 0) {
                    const uint32_t h = next_event_handle_++;
                    TagEventName(h, "nx2:gpu");
                    __atomic_store_n(&nx2_gpu_events_[idx], h, __ATOMIC_RELEASE);
                    RegisterGpuSyncptEvent(h);
                }
                return nx2_gpu_events_[idx];
            };
            constexpr uint64_t kGpuVaStart = 0x8000000ull;
            constexpr uint64_t kGpuVaSize = 0xC000000000ull - kGpuVaStart;
            if (tipc_cmd == 0) { WriteTipcResponse(tls, msg_type, 0, 0, args, 2); return kResultSuccess; }
            if (tipc_cmd == 11) { const uint32_t out[2] = {0u, 31u}; WriteTipcResponse(tls, msg_type, 0, 0, out, 2); return kResultSuccess; }
            if (tipc_cmd == 12) {
                const uint32_t ev = gpu_event_for(args[0]);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 21) { // Start(id) -> signal completion event immediately!
                const uint32_t ev = gpu_event_for(args[0]);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 22) { // OpenSubSession -> copy handle to nx2:gpu
                const uint32_t h = AllocHandle(ServiceKind::Nx2Gpu);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:gpu:sub", 12);
                }
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
                return kResultSuccess;
            }
            if (tipc_cmd == 33 || tipc_cmd == 41) {
                const uint32_t out[1] = {1u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 201) { // GetUserPartition
                const uint32_t out[4] = {static_cast<uint32_t>(kGpuVaStart), static_cast<uint32_t>(kGpuVaStart >> 32),
                                         static_cast<uint32_t>(kGpuVaSize), static_cast<uint32_t>(kGpuVaSize >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 202) { // GetGsvPartition (empty: min=~0, max=0)
                const uint32_t out[4] = {~0u, ~0u, 0u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 203) { // GetVmUserRanges -> u32 count=1, pad=0, GsvGpuVaRange[4] {first, last}
                constexpr uint64_t kGpuVaLast = 0xC000000000ull - 1ull;
                const uint32_t out[18] = {
                    1u, 0u,
                    static_cast<uint32_t>(kGpuVaStart), static_cast<uint32_t>(kGpuVaStart >> 32),
                    static_cast<uint32_t>(kGpuVaLast), static_cast<uint32_t>(kGpuVaLast >> 32),
                    0u, 0u, 0u, 0u,
                    0u, 0u, 0u, 0u,
                    0u, 0u, 0u, 0u,
                };
                WriteTipcResponse(tls, msg_type, 0, 0, out, 18);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // SubRegisterMemory(start u64, last u64) -> returns u32 GpuMemoryHandle
                const uint64_t start = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint64_t last = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
                const uint64_t sz = (last > start) ? (last - start + 1ull) : 0ull;
                const uint32_t h = next_nvmap_handle_++;
                if (sz > 0) {
                    AddGpuReg(h, start, sz);
                    AddGpuMap({start, start, sz, h, 0ull, 0u, 0u, 0u, 0u, 1u}, true);
                    if (sz == 0x2000ull) {
                        AddSemRegion(start);
                        if (sem_region_count_ <= 16 || (sem_region_count_ % 256u) == 0u) {
                            platform::Log("nx2:gpu: registered 2-page semaphore region #%zu at 0x%llx (regs=%zu maps=%zu)",
                                          sem_region_count_, static_cast<unsigned long long>(start),
                                          gpu_reg_count_, gpu_map_count_.load(std::memory_order_relaxed));
                        }
                    }
                }
                const uint32_t out[1] = {h};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 102) { // SubDestroyMemory(handle, slot)
                const uint32_t h = args[0];
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                GpuMemReg removed{};
                if (RemoveGpuReg(h, &removed) && removed.size > 0ull) {
                    const uint64_t rem_clo = removed.cpu_va;
                    const uint64_t rem_chi = rem_clo + removed.size;
                    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
                    struct Tomb102 { uint64_t gva; uint64_t sz; uint8_t is_implicit; };
                    std::vector<Tomb102> tombs;
                    for (size_t i = 0; i < mc; ++i) {
                        const auto& om = gpu_maps_[i];
                        if (om.cpu_va == 0ull || om.size == 0ull) continue;
                        const bool by_handle = (om.handle == h);
                        const bool by_cpu = (rem_clo != 0ull && om.cpu_va < rem_chi && om.cpu_va + om.size > rem_clo);
                        if (!by_handle && !by_cpu) continue;
                        uint64_t cur = om.gpu_va;
                        const uint64_t end = om.gpu_va + om.size;
                        while (cur < end) {
                            const GpuVaMap* am = FindGpuMapLockFree(cur);
                            if (am == nullptr) {
                                uint64_t next_g = end;
                                for (size_t j = 0; j < mc; ++j) {
                                    const uint64_t gj = gpu_maps_[j].gpu_va;
                                    if (gj > cur && gj < next_g) next_g = gj;
                                }
                                cur = next_g;
                                continue;
                            }
                            const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                            const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                            const uint64_t seg_end = (span_end < end) ? span_end : end;
                            if (span.cpu_va != 0ull) {
                                const uint64_t ac_lo = span.cpu_va + (cur - span.gpu_va);
                                const uint64_t ac_hi = ac_lo + (seg_end - cur);
                                const bool active_owns = (span.handle == h) ||
                                    (rem_clo != 0ull && ac_lo < rem_chi && ac_hi > rem_clo);
                                if (active_owns) {
                                    uint64_t tg = cur;
                                    uint64_t te = seg_end;
                                    if (span.handle != h && rem_clo != 0ull) {
                                        if (ac_lo < rem_clo) tg += (rem_clo - ac_lo);
                                        if (ac_hi > rem_chi) te -= (ac_hi - rem_chi);
                                    }
                                    if (te > tg) tombs.push_back({tg, te - tg, span.is_implicit});
                                }
                            }
                            cur = seg_end;
                        }
                    }
                    if (!tombs.empty()) {
                        std::sort(tombs.begin(), tombs.end(), [](const Tomb102& a, const Tomb102& b) {
                            if (a.is_implicit != b.is_implicit) return a.is_implicit < b.is_implicit;
                            return a.gva < b.gva;
                        });
                        std::vector<Tomb102> merged;
                        merged.reserve(tombs.size());
                        for (const auto& t : tombs) {
                            if (!merged.empty() && merged.back().is_implicit == t.is_implicit &&
                                t.gva <= merged.back().gva + merged.back().sz) {
                                const uint64_t ne = std::max(merged.back().gva + merged.back().sz, t.gva + t.sz);
                                merged.back().sz = ne - merged.back().gva;
                            } else {
                                merged.push_back(t);
                            }
                        }
                        for (const auto& t : merged) {
                            AddGpuMap({t.gva, 0ull, t.sz, 0u, 0ull, 0u, 0u, 0u, 0u, t.is_implicit}, false);
                        }
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                    if (removed.size == 0x2000ull) {
                        RemoveSemRegion(removed.cpu_va);
                    }
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[1]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 211) { // SubSubmitJob(map): a=args[1..2], b=args[3..4], handle=args[5], ofs=args[6..7], slot=args[15]
                const uint64_t gpu_first = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                const uint32_t h = args[5];
                const uint64_t ofs = static_cast<uint64_t>(args[6]) | (static_cast<uint64_t>(args[7]) << 32);
                if (gpu_last > gpu_first) {
                    const uint64_t sz = gpu_last - gpu_first + 1ull;
                    if (const GpuMemReg* reg = FindGpuReg(h)) {
                        const uint8_t kind = static_cast<uint8_t>(args[10] & 0xFFu);
                        const uint32_t mflags = args[0];
                        static std::atomic<uint32_t> s_sub211_logs{0};
                        if (s_sub211_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                            platform::Log("nx2:gpu: SubMap211 gva=0x%llx sz=0x%llx a0=0x%x a8=0x%x a9=0x%x a10=0x%x a11=0x%x a12=0x%x a13=0x%x a14=0x%x",
                                          static_cast<unsigned long long>(gpu_first),
                                          static_cast<unsigned long long>(sz),
                                          args[0], args[8], args[9], args[10],
                                          args[11], args[12], args[13], args[14]);
                        }
                        AddGpuMap({gpu_first, reg->cpu_va + ofs, sz, h, ofs, 0u, mflags, 0u, kind}, true);
                    }
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[15]));
                const uint32_t out_kind = args[10] & 0xFFu;
                WriteTipcResponse(tls, msg_type, 0, 0, &out_kind, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 212) { // SubModifyKind: kind = args[5], slot = args[8]
                const uint32_t kind = args[5] & 0xFFu;
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[8]));
                WriteTipcResponse(tls, msg_type, 0, 0, &kind, 1);
                return kResultSuccess;
            }
            if (tipc_cmd == 213) { // SubUnmapJob (NormalUnmapGpuMemory4K): words 3-4 first GPU VA, 5-6 last GPU VA, slot = word 8 (args[6])
                const uint64_t gpu_first = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                uint64_t unmapped_bytes = 0ull;
                if (gpu_last > gpu_first) {
                    const uint64_t end = gpu_last + 1ull;
                    const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
                    uint64_t cur = gpu_first;
                    while (cur < end) {
                        const GpuVaMap* am = FindGpuMapLockFree(cur);
                        if (am == nullptr) {
                            uint64_t next_g = end;
                            for (size_t j = 0; j < mc; ++j) {
                                const uint64_t gj = gpu_maps_[j].gpu_va;
                                if (gj > cur && gj < next_g) next_g = gj;
                            }
                            cur = next_g;
                            continue;
                        }
                        const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                        const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                        const uint64_t seg_end = (span_end < end) ? span_end : end;
                        if (span.cpu_va != 0ull && span.is_implicit == 0u) {
                            unmapped_bytes += (seg_end - cur);
                        }
                        cur = seg_end;
                    }
                    AddGpuMap({gpu_first, 0ull, end - gpu_first, 0u, 0ull}, true);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[6]));
                const uint32_t out[2] = {
                    static_cast<uint32_t>(unmapped_bytes & 0xFFFFFFFFu),
                    static_cast<uint32_t>(unmapped_bytes >> 32),
                };
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 214) { // SubCreateGpuOnlyRegion: slot = cmd_buf[11] = args[9]
                const uint64_t r_first = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                const uint64_t r_last = static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                if (r_last > r_first && r_first >= 0x100000ull) {
                    const size_t cnt = gpu_only_region_count_.load(std::memory_order_relaxed);
                    if (cnt < kMaxGpuOnlyRegions) {
                        gpu_only_regions_[cnt] = {r_first, r_last + 1ull};
                        gpu_only_region_count_.store(cnt + 1u, std::memory_order_release);
                        gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);
                    }
                }
                static std::atomic<uint32_t> s_sub214_logs{0};
                if (s_sub214_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                    platform::Log("nx2:gpu: SubCreateGpuOnlyRegion a0=0x%x first=0x%llx last=0x%llx a5=0x%x a6=0x%x a7=0x%x a8=0x%x",
                                  args[0], static_cast<unsigned long long>(r_first),
                                  static_cast<unsigned long long>(r_last),
                                  args[5], args[6], args[7], args[8]);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[9]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 215) { // SubDestroySparseRegion: words 3-6 inclusive range, slot = word 8 (args[6])
                const uint64_t gpu_first = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
                const uint64_t gpu_last = static_cast<uint64_t>(args[3]) | (static_cast<uint64_t>(args[4]) << 32);
                pthread_mutex_unlock(&ipc_mtx_);
                DrainGpuThread();
                pthread_mutex_lock(&ipc_mtx_);
                if (gpu_last > gpu_first) {
                    AddGpuMap({gpu_first, 0ull, gpu_last - gpu_first + 1ull, 0u, 0ull}, true);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(args[6]));
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 216) { // SubSparseMap (ExecuteSparseMapRequests)
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                const uint32_t b_start = a_start + num_a * 3u;
                uint64_t a_addr = 0, a_sz = 0, b_addr = 0, b_sz = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    a_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    a_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    b_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    b_addr = static_cast<uint64_t>(w1) | (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                             (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                const uint64_t count = (a_addr != 0 && a_sz >= 40) ? (a_sz / 40ull) : 0ull;
                bool changed_any_map = false;
                uint64_t unmap_run_va = 0;
                uint64_t unmap_run_sz = 0;
                auto flush_unmap_run = [&]() {
                    if (unmap_run_sz > 0ull) {
                        AddGpuMap({unmap_run_va, 0ull, unmap_run_sz, 0u, 0ull}, false);
                        changed_any_map = true;
                        unmap_run_va = 0;
                        unmap_run_sz = 0;
                    }
                };
                for (uint64_t i = 0; i < count; ++i) {
                    const uint8_t* req = fastmem_base_ + a_addr + i * 40ull;
                    const uint8_t kind = req[0x13];
                    if (b_addr != 0 && i < b_sz) fastmem_base_[b_addr + i] = kind;
                    uint64_t gpu_va = 0, rsz = 0, ofs = 0;
                    uint32_t mh = 0;
                    std::memcpy(&gpu_va, req + 0x00, 8);
                    std::memcpy(&rsz, req + 0x08, 8);
                    std::memcpy(&mh, req + 0x18, 4);
                    std::memcpy(&ofs, req + 0x20, 8);
                    if (rsz == 0ull) continue;
                    if (mh != 0u) {
                        flush_unmap_run();
                        if (const GpuMemReg* reg = FindGpuReg(mh)) {
                            AddGpuMap({gpu_va, reg->cpu_va + ofs, rsz, mh, ofs, 0u, 0u, 0u, kind}, false);
                            changed_any_map = true;
                        }
                    } else {
                        if (unmap_run_sz > 0ull && gpu_va == unmap_run_va + unmap_run_sz) {
                            unmap_run_sz += rsz;
                        } else {
                            flush_unmap_run();
                            unmap_run_va = gpu_va;
                            unmap_run_sz = rsz;
                        }
                    }
                }
                flush_unmap_run();
                if (changed_any_map) {
                    gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, gpu_event_for(tls[14]));
                const uint32_t out[2] = {static_cast<uint32_t>(count & 0xFFFFFFFFu),
                                         static_cast<uint32_t>(count >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteTipcResponse(tls, msg_type, 0, 0, zero, 4);
            return kResultSuccess;
}


uint64_t IpcHle::HandleMmRequest(uint32_t* tls, uint32_t cmd_id, const uint32_t* args,
                                 bool is_domain) {
        // mm:u (Multimedia clock-rate manager, cmds 0..7)
        if (cmd_id == 0) { // InitializeOld(module, unk, event_clear_mode)
            MmSession s{};
            s.module = args[0];
            s.request_id = mm_next_request_id_++;
            s.auto_clear = (args[2] == 1u);
            mm_sessions_.push_back(s);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) { // FinalizeOld(module)
            for (auto it = mm_sessions_.begin(); it != mm_sessions_.end(); ++it) {
                if (it->module == args[0]) { mm_sessions_.erase(it); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // SetAndWaitOld(module, min, max)
            for (auto& s : mm_sessions_) {
                if (s.module == args[0]) { s.min = args[1]; s.max = static_cast<int32_t>(args[2]); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3) { // GetOld(module) -> min
            uint32_t out_min = 0u;
            for (const auto& s : mm_sessions_) {
                if (s.module == args[0]) { out_min = s.min; break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &out_min, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // Initialize(module, unk, event_clear_mode) -> request_id
            MmSession s{};
            s.module = args[0];
            s.request_id = mm_next_request_id_++;
            s.auto_clear = (args[2] == 1u);
            mm_sessions_.push_back(s);
            WriteCmifResponse(tls, kResultSuccess, 0, &s.request_id, 1, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 5) { // Finalize(request_id)
            for (auto it = mm_sessions_.begin(); it != mm_sessions_.end(); ++it) {
                if (it->request_id == args[0]) { mm_sessions_.erase(it); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 6) { // SetAndWait(request_id, min, max)
            for (auto& s : mm_sessions_) {
                if (s.request_id == args[0]) { s.min = args[1]; s.max = static_cast<int32_t>(args[2]); break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 7) { // Get(request_id) -> min
            uint32_t out_min = 0u;
            for (const auto& s : mm_sessions_) {
                if (s.request_id == args[0]) { out_min = s.min; break; }
            }
            WriteCmifResponse(tls, kResultSuccess, 0, &out_min, 1, is_domain);
            return kResultSuccess;
        }
        const uint32_t zero[2] = {0u, 0u};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, is_domain);
        return kResultSuccess;
}


} // namespace mariachii::kernel
