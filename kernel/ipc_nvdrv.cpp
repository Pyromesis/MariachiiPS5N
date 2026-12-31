// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_nvdrv.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/parallel_recorder.h"
#include "kernel/ipc_hle.h"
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
            if (tipc_cmd == 213) { // SubUnmapJob: words 3-4 first GPU VA, 5-6 last GPU VA, slot = word 8 (args[6])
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

uint64_t IpcHle::HandleNvDrvRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                    const uint32_t* args, bool is_domain) {
        // Check CMIF buffer descriptors (A = send/in, B = receive/out) for real Horizon INvDrvServices
        const uint32_t num_x = (tls[0] >> 16) & 0xFu;
        const uint32_t num_a = (tls[0] >> 20) & 0xFu;
        const uint32_t num_b = (tls[0] >> 24) & 0xFu;
        uint32_t desc_w = 2;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[desc_w++];
            if (sh & 1u) desc_w += 2;
            desc_w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        const uint32_t a_start = desc_w + num_x * 2u;
        const uint32_t b_start = a_start + num_a * 3u;
        auto decode_ab = [&](uint32_t w_idx, uint64_t* out_addr, uint64_t* out_sz) {
            const uint32_t w0 = tls[w_idx];
            const uint32_t w1 = tls[w_idx + 1];
            const uint32_t w2 = tls[w_idx + 2];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
        };

        if (cmd_id == 0) { // Open(InBuffer path) -> (fd, nv_err)
            uint64_t p_addr = 0, p_sz = 0;
            if (num_a > 0) {
                decode_ab(a_start, &p_addr, &p_sz);
            } else if (num_x > 0) {
                const uint32_t w0 = tls[desc_w];
                const uint32_t w1 = tls[desc_w + 1u];
                p_sz = (w0 >> 16) & 0xFFFFu;
                p_addr = static_cast<uint64_t>(w1) |
                         (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                         (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            }
            char dev[64]{};
            if (p_addr != 0 && p_sz > 0) {
                const size_t n = p_sz < 63 ? static_cast<size_t>(p_sz) : 63;
                std::memcpy(dev, fastmem_base_ + p_addr, n);
                dev[n] = '\0';
            }
            const uint32_t fd = next_nvmap_handle_++;
            NvDevKind dkind = NvDevKind::Unknown;
            if (std::strcmp(dev, "/dev/nvmap") == 0) dkind = NvDevKind::NvMap;
            else if (std::strcmp(dev, "/dev/nvhost-as-gpu") == 0) dkind = NvDevKind::AsGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl-gpu") == 0) dkind = NvDevKind::CtrlGpu;
            else if (std::strcmp(dev, "/dev/nvhost-ctrl") == 0) dkind = NvDevKind::Ctrl;
            else if (std::strcmp(dev, "/dev/nvhost-gpu") == 0) dkind = NvDevKind::HostGpu;
            else if (std::strcmp(dev, "/dev/nvhost-tsg-gpu") == 0) dkind = NvDevKind::Tsg;
            else if (std::strcmp(dev, "/dev/nvhost-nvdec") == 0) dkind = NvDevKind::NvDec;
            else if (std::strcmp(dev, "/dev/nvhost-vic") == 0) dkind = NvDevKind::Vic;
            nv_fd_kind_[fd] = dkind;
            if (dkind == NvDevKind::NvDec || dkind == NvDevKind::Vic) {
                uint32_t pref = (dkind == NvDevKind::NvDec) ? 30u : 31u;
                uint32_t used_mask = 0u;
                for (const auto& kv : nv_fd_host1x_sp_) {
                    if (kv.second >= 30u && kv.second < 46u) used_mask |= (1u << (kv.second - 30u));
                }
                uint32_t sp = pref;
                if ((used_mask & (1u << (pref - 30u))) != 0u) {
                    sp = 30u + ((host1x_next_sp_++ - 30u) % 16u);
                    for (uint32_t si = 0; si < 16u; ++si) {
                        if ((used_mask & (1u << si)) == 0u) { sp = 30u + si; break; }
                    }
                }
                nv_fd_host1x_sp_[fd] = sp;
                const auto kind = (dkind == NvDevKind::NvDec)
                    ? video::Host1xChannelKind::NvDec
                    : video::Host1xChannelKind::Vic;
                nv_fd_host1x_ch_[fd] = host1x_video_.OpenChannel(kind, sp);
            }
            platform::Log("nvdrv: Open(\"%s\") -> fd=%u (kind=%u)", dev, fd, static_cast<unsigned>(dkind));
            const uint32_t out[2] = {fd, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 3 || cmd_id == 8 || cmd_id == 9 || cmd_id == 13) {
            // Initialize(3), SetAruid(8), DumpGraphicsMemoryInfo(9), SetGraphicsFirmwareMemoryMarginEnabled(13)
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 4) { // QueryEvent(fd, event_id) -> (nv_err=0, copy_handle=event)
            const uint32_t qfd = args[0];
            const uint32_t qev_id = args[1];
            const uint64_t qkey = (static_cast<uint64_t>(qfd) << 32) | static_cast<uint64_t>(qev_id);
            uint32_t& qev = nv_query_events_[qkey];
            if (qev == 0u) {
                qev = next_event_handle_++; TagEventName(qev, "nvdrv:qev");
                RegisterGpuSyncptEvent(qev);
            }
            static uint32_t s_nv_qev_logs = 0u;
            if (++s_nv_qev_logs <= 32u) {
                platform::Log("nvdrv: QueryEvent(fd=%u event_id=0x%x) -> h=0x%x", qfd, qev_id, qev);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain, 0, qev);
            return kResultSuccess;
        }
        if ((cmd_id == 1 || cmd_id == 11 || cmd_id == 12) &&
            (num_a > 0 || num_b > 0 || num_x > 0 || ((tls[1] >> 10) & 0xFu) >= 2u)) {
            const uint32_t fd = args[0];
            const uint32_t ioctl_id = args[1];
            const uint32_t num_w = (tls[0] >> 28) & 0xFu;
            const uint32_t raw_words = tls[1] & 0x3FFu;
            const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
            const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
            const uint32_t x_start = desc_w;
            const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;

            auto decode_x = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[x_start + idx * 2u];
                const uint32_t w1 = tls[x_start + idx * 2u + 1u];
                *out_sz = (w0 >> 16) & 0xFFFFu;
                *out_addr = static_cast<uint64_t>(w1) |
                            (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                            (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            };
            auto decode_c = [&](uint32_t idx, uint64_t* out_addr, uint64_t* out_sz) {
                const uint32_t w0 = tls[c_start + idx * 2u];
                const uint32_t w1 = tls[c_start + idx * 2u + 1u];
                *out_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                *out_sz = (w1 >> 16) & 0xFFFFu;
            };

            // Pick first non-zero in buffer (A[0] or X[0]), inline in buffer (Ioctl2: A[1] or X[1]), and out buffers (B[0..1] or C[0..1])
            uint64_t in_addr = 0, in_sz = 0, inl_in_addr = 0, inl_in_sz = 0;
            uint64_t out_addr = 0, out_sz = 0, inl_out_addr = 0, inl_out_sz = 0;
            if (num_a > 0) decode_ab(a_start, &in_addr, &in_sz);
            if (in_sz == 0 && num_x > 0) decode_x(0, &in_addr, &in_sz);
            if (cmd_id == 11) {
                if (num_a > 1) decode_ab(a_start + 3, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x > 1) decode_x(1, &inl_in_addr, &inl_in_sz);
                if (inl_in_sz == 0 && num_x == 1 && num_a > 0 && in_sz != 0) decode_x(0, &inl_in_addr, &inl_in_sz);
            }
            if (num_b > 0) decode_ab(b_start, &out_addr, &out_sz);
            if (cmd_id == 12) {
                if (num_b > 1) decode_ab(b_start + 3, &inl_out_addr, &inl_out_sz);
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
                if (inl_out_sz == 0 && num_c > 1) decode_c(1, &inl_out_addr, &inl_out_sz);
                if (inl_out_sz == 0 && num_c == 1 && out_sz != 0 && num_b > 0) decode_c(0, &inl_out_addr, &inl_out_sz);
            } else {
                if (out_sz == 0 && num_c > 0) decode_c(0, &out_addr, &out_sz);
            }

            static uint32_t s_nvdrv_ioctl_logs = 0u;
            const bool suppress_noisy_io =
                (((ioctl_id & 0xFFFFu) == 0x481Bu || (ioctl_id & 0xFFFFu) == 0x4817u) && gpfifo_submits_ > 16u);
            if (ipc_calls_ > 150 && !suppress_noisy_io && s_nvdrv_ioctl_logs < 96u) {
                ++s_nvdrv_ioctl_logs;
                platform::Log("nvdrv: Ioctl%s(fd=%u ioctl=0x%08x in=0x%llx(%llu) out=0x%llx(%llu) inl_out=0x%llx(%llu))",
                              cmd_id == 1 ? "" : (cmd_id == 11 ? "2" : "3"), fd, ioctl_id,
                              static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                              static_cast<unsigned long long>(out_addr), static_cast<unsigned long long>(out_sz),
                              static_cast<unsigned long long>(inl_out_addr), static_cast<unsigned long long>(inl_out_sz));
            }

            if (out_addr != 0 && out_sz > 0 && out_addr <= memory::kFastmemSize &&
                out_sz <= memory::kFastmemSize - out_addr) {
                size_t copied = 0;
                if (in_addr != 0 && in_sz > 0 && in_addr <= memory::kFastmemSize &&
                    in_sz <= memory::kFastmemSize - in_addr) {
                    copied = static_cast<size_t>(in_sz < out_sz ? in_sz : out_sz);
                    if (out_addr != in_addr) {
                        std::memmove(fastmem_base_ + out_addr, fastmem_base_ + in_addr, copied);
                    }
                }
                if (static_cast<uint64_t>(copied) < out_sz) {
                    std::memset(fastmem_base_ + out_addr + copied, 0,
                                static_cast<size_t>(out_sz) - copied);
                }
            }
            if (inl_out_addr != 0 && inl_out_sz > 0 && inl_out_addr <= memory::kFastmemSize &&
                inl_out_sz <= memory::kFastmemSize - inl_out_addr) {
                std::memset(fastmem_base_ + inl_out_addr, 0, static_cast<size_t>(inl_out_sz));
            }

            const uint32_t io_code = ioctl_id & 0xFFFFu;
            const auto dkit = nv_fd_kind_.find(fd);
            const NvDevKind dev_kind = (dkit != nv_fd_kind_.end()) ? dkit->second : NvDevKind::Unknown;
            uint32_t nv_err = 0u;
            if (io_code == 0x4701u) { // NVGPU_GPU_IOCTL_ZCULL_GET_CTX_SIZE (Switch 2 T239)
                const uint32_t zcull_sz = 164352u;
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &zcull_sz, 4);
            } else if (io_code == 0x4702u) { // NVGPU_GPU_IOCTL_ZCULL_GET_INFO (Switch 2 T239)
                const uint32_t zinfo[10] = {0x60u, 0x20u, 0x400u, 0x1400u, 0x20u, 0x20u, 0xC0u, 0x60u, 0x40u, 0x10u};
                if (out_addr != 0 && out_sz >= sizeof(zinfo)) std::memcpy(fastmem_base_ + out_addr, zinfo, sizeof(zinfo));
            } else if (io_code == 0x4705u) { // NVGPU_GPU_IOCTL_GET_CHARACTERISTICS (Switch 1 GM20B vs Switch 2 GA10F)
                uint64_t req_bsz = 0;
                if (in_addr != 0 && in_sz >= 8) {
                    std::memcpy(&req_bsz, fastmem_base_ + in_addr, 8);
                }
                const bool is_nx2_gc = (req_bsz >= 0xD0ull) ||
                                       (req_bsz == 0 && ((program_id_ >> 56) & 0xFFu) == 0x04u);
                uint8_t gc[0xD8]{};
                auto w32 = [&](size_t off, uint32_t v) { std::memcpy(gc + off, &v, 4); };
                auto w64 = [&](size_t off, uint64_t v) { std::memcpy(gc + off, &v, 8); };
                if (is_nx2_gc) {
                    // OunceVK / open-source libounce requests the extended 0xD8 struct with unified-VMM
                    // and SM 8.6 overrides; Switch 2 NVN2 requests the 0xD0 struct where offset 0x98 is
                    // gr_compbit_store_base_hw (u64, must stay 0) and gpfifo_class is 0xC56F.
                    const bool is_ounce_d8 = (req_bsz >= 0xD8ull) || (req_bsz == 0 && inl_out_sz >= 0xD8ull);
                    nv_is_ounce_d8_ = is_ounce_d8;
                    w32(0x00, 0x170u);      // arch = Ampere
                    w32(0x04, 0xEu);        // impl = 0x17E
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 6u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, is_ounce_d8 ? 0u : 0x20000u);      // big_page_size
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, is_ounce_d8 ? 0u : 0x30000u);      // available_big_page_sizes
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x808u);      // sm_arch_sm_version (0x808)
                    w32(0x40, is_ounce_d8 ? 0x806u : 0x808u);    // sm_arch_spa_version
                    w32(0x44, is_ounce_d8 ? 0x60u : 0x80u);      // sm_arch_warp_count
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    const uint64_t flags = 0x55ull | 0x100ull | (1ull << 22) | (1ull << 26) |
                                           (1ull << 34) | (1ull << 35) | (0x1Full << 40);
                    w64(0x50, flags);
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xC797u);     // threed_class = AMPERE_B
                    w32(0x60, 0xC7C0u);     // compute_class = AMPERE_COMPUTE_B
                    w32(0x64, is_ounce_d8 ? 0xC76Fu : 0xC56Fu);  // gpfifo_class
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xC7B5u);     // dma_copy_class = AMPERE_DMA_COPY_B
                    for (size_t off = 0x70; off <= 0x80; off += 2) {
                        const int16_t ver = 0x40;
                        std::memcpy(gc + off, &ver, 2);
                    }
                    w32(0x84, 1u);          // max_gpc_count (legacy offset)
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6631306167ull); // chipname = "ga10f"
                    if (is_ounce_d8) {
                        w32(0x98, 1u);      // max_gpc_count (extended 0xD8 layout; required >=1 by OunceVK)
                    }
                    w32(0xB4, 64u);         // max_subcontexts (Ampere VEIDs)
                    w32(0xB8, 0x3u);        // graphics_preemption_modes (WFI | GFXP)
                    w32(0xBC, 0x7u);        // compute_preemption_modes (WFI | CTA | CILP)
                } else {
                    // Switch 1 Tegra X1 GM20B (Maxwell 2nd gen)
                    w32(0x00, 0x120u);      // arch = Maxwell
                    w32(0x04, 0xBu);        // impl = GM20B
                    w32(0x08, 0xA1u);       // rev
                    w32(0x0C, 1u);          // num_gpc
                    w64(0x10, 0x40000ull);  // l2_cache_size
                    w64(0x18, 0ull);        // on_board_video_memory_size
                    w32(0x20, 2u);          // num_tpc_per_gpc
                    w32(0x24, 0x20u);       // bus_type = AXI
                    w32(0x28, 0x20000u);    // big_page_size = 128 KiB
                    w32(0x2C, 0x20000u);    // compression_page_size
                    w32(0x30, 0x1Bu);       // pde_coverage_bit_count
                    w32(0x34, 0x30000u);    // available_big_page_sizes (64K | 128K)
                    w32(0x38, 1u);          // gpc_mask
                    w32(0x3C, 0x503u);      // sm_arch_sm_version = SM 5.3
                    w32(0x40, 0x503u);      // sm_arch_spa_version = SM 5.3
                    w32(0x44, 0x80u);       // sm_arch_warp_count
                    w32(0x48, 0x28u);       // gpu_va_bit_count
                    w32(0x4C, 0u);          // reserved
                    w64(0x50, 0x55ull);     // flags
                    w32(0x58, 0x902Du);     // twod_class
                    w32(0x5C, 0xB197u);     // threed_class = MAXWELL_B
                    w32(0x60, 0xB1C0u);     // compute_class = MAXWELL_COMPUTE_B
                    w32(0x64, 0xB06Fu);     // gpfifo_class = MAXWELL_CHANNEL_GPFIFO_A
                    w32(0x68, 0xA140u);     // inline_to_memory_class
                    w32(0x6C, 0xB0B5u);     // dma_copy_class = MAXWELL_DMA_COPY_A
                    w32(0x70, 1u);          // max_fbps_count
                    w32(0x74, 0u);          // fbp_en_mask
                    w32(0x78, 2u);          // max_ltc_per_fbp
                    w32(0x7C, 1u);          // max_lts_per_ltc
                    w32(0x80, 0u);          // max_tex_per_tpc
                    w32(0x84, 1u);          // max_gpc_count
                    w32(0x88, 0x21D70u);    // rop_l2_en_mask_0
                    w64(0x90, 0x6230326D67ull); // chipname = "gm20b"
                }
                const uint64_t gc_cap = is_nx2_gc ? (nv_is_ounce_d8_ ? sizeof(gc) : 0xD0ull) : 0xA0ull;
                if (out_addr != 0 && out_sz >= 16) {
                    const uint64_t bsz = (req_bsz > 0 && req_bsz < gc_cap) ? req_bsz : gc_cap;
                    uint64_t baddr = 0xdeadbeefull;
                    if (in_addr != 0 && in_sz >= 16) {
                        std::memcpy(&baddr, fastmem_base_ + in_addr + 8, 8);
                        if (baddr == 0) baddr = 0xdeadbeefull;
                    }
                    std::memcpy(fastmem_base_ + out_addr, &bsz, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &baddr, 8);
                    if (out_sz > 16) {
                        const size_t n = static_cast<size_t>((out_sz - 16) < gc_cap ? (out_sz - 16) : gc_cap);
                        std::memcpy(fastmem_base_ + out_addr + 16, gc, n);
                    }
                }
                if (inl_out_addr != 0 && inl_out_sz > 0) {
                    const size_t n = static_cast<size_t>(inl_out_sz < gc_cap ? inl_out_sz : gc_cap);
                    std::memcpy(fastmem_base_ + inl_out_addr, gc, n);
                }
            } else if (io_code == 0x4706u) { // NVGPU_GPU_IOCTL_GET_TPC_MASKS
                const uint32_t mask = (((program_id_ >> 56) & 0xFFu) == 0x04u) ? 0x3Fu : 3u;
                if (out_addr != 0 && out_sz >= 20) std::memcpy(fastmem_base_ + out_addr + 16, &mask, 4);
                if (inl_out_addr != 0 && inl_out_sz >= 4) std::memcpy(fastmem_base_ + inl_out_addr, &mask, 4);
            } else if (io_code == 0x4713u && inl_out_addr != 0 && inl_out_sz >= 2) { // VSMS_MAPPING
                for (size_t i = 0; i + 1 < static_cast<size_t>(inl_out_sz); i += 2) {
                    fastmem_base_[inl_out_addr + i] = 0;
                    fastmem_base_[inl_out_addr + i + 1] = static_cast<uint8_t>(i / 4);
                }
            } else if (ioctl_id == 0x40084714u) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + in_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4715u) { // NVGPU_IOCTL_CHANNEL_GET_USER_DATA
                const auto it = nv_ch_user_data_.find(fd);
                const uint64_t udata = (it != nv_ch_user_data_.end()) ? it->second : 0ull;
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &udata, 8);
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::HostGpu) { // NVGPU_IOCTL_CHANNEL_SET_USER_DATA
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 8) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 8) ? out_addr : 0ull);
                if (src_addr != 0) {
                    uint64_t udata = 0;
                    std::memcpy(&udata, fastmem_base_ + src_addr, 8);
                    nv_ch_user_data_[fd] = udata;
                }
            } else if (io_code == 0x4703u && dev_kind == NvDevKind::CtrlGpu) { // NVGPU_GPU_IOCTL_ZBC_SET_TABLE
                // Hardware ZBC slot 0 is reserved (NVGPU_GR_ZBC_STARTSLOT = 1); active entries occupy slots 1..15.
                constexpr size_t kMaxZbcEntries = 15u;
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 44) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 44) ? out_addr : 0ull);
                if (src_addr == 0ull) {
                    nv_err = 0x4u; // NvResult::BadParameter
                } else {
                    uint32_t color_ds[4]{}, color_l2[4]{};
                    uint32_t depth = 0u, fmt = 0u, type = 0u;
                    std::memcpy(color_ds, fastmem_base_ + src_addr + 0, 16);
                    std::memcpy(color_l2, fastmem_base_ + src_addr + 16, 16);
                    std::memcpy(&depth, fastmem_base_ + src_addr + 32, 4);
                    std::memcpy(&fmt, fastmem_base_ + src_addr + 36, 4);
                    std::memcpy(&type, fastmem_base_ + src_addr + 40, 4);
                    size_t cnt_after = 0u;
                    if (type > 3u) {
                        nv_err = 0x4u;
                    } else if (type == 1u) {
                        bool found = false;
                        for (auto& e : nv_zbc_colors_) {
                            if (e.format == fmt &&
                                std::memcmp(e.color_ds, color_ds, 16) == 0 &&
                                std::memcmp(e.color_l2, color_l2, 16) == 0) {
                                ++e.ref_cnt;
                                found = true;
                                break;
                            }
                        }
                        if (!found && nv_zbc_colors_.size() < kMaxZbcEntries) {
                            NvZbcColorEntry ne{};
                            std::memcpy(ne.color_ds, color_ds, 16);
                            std::memcpy(ne.color_l2, color_l2, 16);
                            ne.format = fmt;
                            ne.ref_cnt = 1u;
                            nv_zbc_colors_.push_back(ne);
                        }
                        cnt_after = nv_zbc_colors_.size();
                    } else if (type == 2u || type == 3u) {
                        auto& vec = (type == 2u) ? nv_zbc_depths_ : nv_zbc_stencils_;
                        bool found = false;
                        for (auto& e : vec) {
                            if (e.format == fmt && e.depth == depth) {
                                ++e.ref_cnt;
                                found = true;
                                break;
                            }
                        }
                        if (!found && vec.size() < kMaxZbcEntries) {
                            vec.push_back({depth, fmt, 1u});
                        }
                        cnt_after = vec.size();
                    }
#ifndef MARIACHII_PUBLIC_BUILD
                    static uint32_t s_zbc_set_logs = 0u;
                    if (s_zbc_set_logs < 32u) {
                        ++s_zbc_set_logs;
                        platform::Log("nvdrv: ZBC_SET_TABLE(type=%u fmt=0x%x depth=0x%x c0=0x%x -> err=%u cnt=%zu)",
                                      type, fmt, depth, color_ds[0], nv_err, cnt_after);
                    }
#else
                    (void)cnt_after;
#endif
                }
            } else if (io_code == 0x4704u && dev_kind == NvDevKind::CtrlGpu) { // NVGPU_GPU_IOCTL_ZBC_QUERY_TABLE
                constexpr uint32_t kMaxZbcSlots = 16u;
                const uint64_t src_addr = (in_addr != 0 && in_sz >= 52) ? in_addr
                                        : ((out_addr != 0 && out_sz >= 52) ? out_addr : 0ull);
                if (src_addr == 0ull || out_addr == 0ull || out_sz < 52) {
                    nv_err = 0x4u;
                } else {
                    uint32_t type = 0u, idx = 0u;
                    std::memcpy(&type, fastmem_base_ + src_addr + 44, 4);
                    std::memcpy(&idx, fastmem_base_ + src_addr + 48, 4);
                    uint8_t zero52[52]{};
                    std::memcpy(fastmem_base_ + out_addr, zero52, 52);
                    uint32_t out_depth = 0u, out_ref = 0u, out_fmt = 0u, out_idx_sz = 0u;
                    if (type == 0u) {
                        // NVGPU_GPU_ZBC_TYPE_INVALID queries hardware ZBC table capacity.
                        out_idx_sz = kMaxZbcSlots;
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &out_idx_sz, 4);
                    } else if (type > 3u || idx >= kMaxZbcSlots) {
                        nv_err = 0x4u;
                    } else if (type == 1u) {
                        const uint32_t max_used = nv_zbc_colors_.empty()
                                                      ? 0u
                                                      : static_cast<uint32_t>(nv_zbc_colors_.size() + 1u);
                        out_idx_sz = max_used;
                        if (idx >= 1u && idx < max_used) {
                            const auto& e = nv_zbc_colors_[idx - 1u];
                            out_ref = e.ref_cnt;
                            out_fmt = e.format;
                            std::memcpy(fastmem_base_ + out_addr + 0, e.color_ds, 16);
                            std::memcpy(fastmem_base_ + out_addr + 16, e.color_l2, 16);
                            std::memcpy(fastmem_base_ + out_addr + 36, &e.ref_cnt, 4);
                            std::memcpy(fastmem_base_ + out_addr + 40, &e.format, 4);
                        }
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &max_used, 4);
                    } else {
                        const auto& vec = (type == 2u) ? nv_zbc_depths_ : nv_zbc_stencils_;
                        const uint32_t max_used = vec.empty()
                                                      ? 0u
                                                      : static_cast<uint32_t>(vec.size() + 1u);
                        out_idx_sz = max_used;
                        if (idx >= 1u && idx < max_used) {
                            const auto& e = vec[idx - 1u];
                            out_depth = e.depth;
                            out_ref = e.ref_cnt;
                            out_fmt = e.format;
                            std::memcpy(fastmem_base_ + out_addr + 32, &e.depth, 4);
                            std::memcpy(fastmem_base_ + out_addr + 36, &e.ref_cnt, 4);
                            std::memcpy(fastmem_base_ + out_addr + 40, &e.format, 4);
                        }
                        std::memcpy(fastmem_base_ + out_addr + 44, &type, 4);
                        std::memcpy(fastmem_base_ + out_addr + 48, &max_used, 4);
                    }
#ifndef MARIACHII_PUBLIC_BUILD
                    static uint32_t s_zbc_qry_logs = 0u;
                    if (s_zbc_qry_logs < 32u) {
                        ++s_zbc_qry_logs;
                        platform::Log("nvdrv: ZBC_QUERY_TABLE(in: type=%u idx=%u -> err=%u out: depth=0x%x ref=%u fmt=0x%x idx_sz=%u)",
                                      type, idx, nv_err, out_depth, out_ref, out_fmt, out_idx_sz);
                    }
#else
                    (void)out_depth; (void)out_ref; (void)out_fmt; (void)out_idx_sz;
#endif
                }
            } else if (io_code == 0x4714u && dev_kind == NvDevKind::CtrlGpu) { // ZBC_GET_ACTIVE_SLOT_MASK (Switch 2 T239)
                const uint32_t sm[2] = {15u, 7u};
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, sm, 8);
            } else if (io_code == 0x4714u || io_code == 0x471Cu) { // NVGPU_GPU_IOCTL_GET_GPU_TIME
                const uint64_t ns = GuestNowNs();
                if (out_addr != 0 && out_sz >= 8) std::memcpy(fastmem_base_ + out_addr, &ns, 8);
            } else if (io_code == 0x471Fu) { // Nx2GetEngineInfo
                const uint32_t items[8] = {0, 0, 0, 0, 2, 0, 1, 0}; // GR + ASYNC_COPY
                const uint32_t needed = sizeof(items);
                if (out_addr != 0 && out_sz >= 4) std::memcpy(fastmem_base_ + out_addr, &needed, 4);
                if (inl_out_addr != 0 && inl_out_sz >= needed) std::memcpy(fastmem_base_ + inl_out_addr, items, needed);
            } else if (io_code == 0x4109u) { // NVGPU_AS_IOCTL_ALLOC_AS_EX
                if (in_addr != 0 && in_sz >= 40) {
                    uint32_t flags = 0, big_ps = 0;
                    uint64_t vs = 0, ve = 0, vsp = 0;
                    std::memcpy(&flags, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&big_ps, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&vs, fastmem_base_ + in_addr + 16, 8);
                    std::memcpy(&ve, fastmem_base_ + in_addr + 24, 8);
                    std::memcpy(&vsp, fastmem_base_ + in_addr + 32, 8);
                    auto& as = nv_as_state_[fd];
                    if (big_ps != 0u) {
                        as.big_page_size = big_ps;
                        as_big_page_size_ = big_ps;
                    }
                    if (vs != 0) {
                        as.va_start = vs;
                        as.va_split = vsp;
                        as.va_end = ve;
                        const bool explicit_big = (big_ps != 0u || vsp != 0ull);
                        as.has_big_pages = explicit_big || (!nv_is_ounce_d8_);
                        as.shim_reserved = (!explicit_big && as.has_big_pages);
                        if (as.va_split == 0 && as.has_big_pages) {
                            if (explicit_big) {
                                as.va_split = as.va_end;
                                as.va_end += 4ull << 30;
                            } else {
                                // Switch 2 NVN2 (flags=5, big_ps=0, vsp=0): keep as.va_end unchanged
                                // so 0x410B syncpoint shim stays at ve - 256 MiB (<= ve), and carve
                                // a 4 GiB big-page region immediately below the shim.
                                const uint64_t shim_top = (ve > 0x10000000ull) ? (ve - 0x10000000ull) : ve;
                                as.va_split = (shim_top > vs + (4ull << 30))
                                                  ? ((shim_top - (4ull << 30)) & ~0xFFFFFull)
                                                  : shim_top;
                            }
                        }
                        as_va_start_ = as.va_start;
                        as_va_split_ = as.va_split;
                        as_va_end_ = as.va_end;
                        as_has_big_pages_ = as.has_big_pages;
                    }
                    platform::Log("nvdrv: AllocAsEx(fd=%u flags=%u big_ps=0x%x va=[0x%llx, 0x%llx) split=0x%llx)",
                                  fd, flags, big_ps, static_cast<unsigned long long>(as.va_start),
                                  static_cast<unsigned long long>(as.va_end),
                                  static_cast<unsigned long long>(as.va_split));
                }
            } else if (io_code == 0x410Bu) { // NVGPU_AS_IOCTL_NX2_GET_SYNCPOINT_SHIM_INFO
                struct ShimInfo { uint64_t addr; uint32_t stride; uint32_t count; };
                const auto as_it = nv_as_state_.find(fd);
                const uint64_t va_end = (as_it != nv_as_state_.end()) ? as_it->second.va_end : as_va_end_;
                const uint64_t shim_reserve = 0x10000000ull; // 256 MiB syncpoint shim window at top of AS
                const uint64_t shim_addr = (va_end > shim_reserve) ? (va_end - shim_reserve) : 0xBFF0000000ull;
                const ShimInfo si{shim_addr, 0x1000u, kMaxSyncpoints};
                if (out_addr != 0 && out_sz >= sizeof(si)) std::memcpy(fastmem_base_ + out_addr, &si, sizeof(si));
            } else if (io_code == 0x4108u) { // NVGPU_AS_IOCTL_GET_VA_REGIONS
                struct VaRegion { uint64_t offset; uint32_t page_size; uint32_t pad; uint64_t pages; };
                const auto as_it = nv_as_state_.find(fd);
                const NvAsState as = (as_it != nv_as_state_.end())
                                         ? as_it->second
                                         : NvAsState{as_va_start_, as_va_split_, as_va_end_, as_big_page_size_, as_has_big_pages_, false};
                if (!as.has_big_pages) {
                    const uint64_t shim_reserve = 0x10000000ull;
                    const uint64_t va_top = (as.va_end > shim_reserve) ? (as.va_end - shim_reserve) : as.va_end;
                    const uint64_t small_pages = (va_top > as.va_start) ? ((va_top - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const VaRegion reg{as.va_start, 0x1000u, 0u, small_pages};
                    const uint32_t bsz = sizeof(reg);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz > 16) {
                            const size_t n = std::min<size_t>(static_cast<size_t>(out_sz - 16), sizeof(reg));
                            std::memcpy(fastmem_base_ + out_addr + 16, &reg, n);
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz > 0) {
                        const size_t n = std::min<size_t>(static_cast<size_t>(inl_out_sz), sizeof(reg));
                        std::memcpy(fastmem_base_ + inl_out_addr, &reg, n);
                    }
                } else {
                    const uint32_t bps = as.big_page_size ? as.big_page_size : 0x20000u;
                    const uint64_t small_pages = (as.va_split > as.va_start) ? ((as.va_split - as.va_start) / 0x1000ull) : 0x3FC000ull;
                    const uint64_t big_top = (as.shim_reserved && as.va_end > as.va_split + 0x10000000ull)
                                                 ? (as.va_end - 0x10000000ull)
                                                 : as.va_end;
                    const uint64_t big_pages = (big_top > as.va_split) ? ((big_top - as.va_split) / bps) : 0x80000ull;
                    const VaRegion regs[2] = {
                        {as.va_start, 0x1000u, 0u, small_pages},
                        {as.va_split, bps, 0u, big_pages},
                    };
                    const uint32_t bsz = sizeof(regs);
                    if (out_addr != 0 && out_sz >= 16) {
                        std::memcpy(fastmem_base_ + out_addr + 8, &bsz, 4);
                        if (out_sz > 16) {
                            const size_t n = std::min<size_t>(static_cast<size_t>(out_sz - 16), sizeof(regs));
                            std::memcpy(fastmem_base_ + out_addr + 16, regs, n);
                        }
                    }
                    if (inl_out_addr != 0 && inl_out_sz > 0) {
                        const size_t n = std::min<size_t>(static_cast<size_t>(inl_out_sz), sizeof(regs));
                        std::memcpy(fastmem_base_ + inl_out_addr, regs, n);
                    }
                }
            } else if (io_code == 0x4102u) { // NVGPU_AS_IOCTL_ALLOC_SPACE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t pages = 0, page_size = 0, flags = 0;
                    uint64_t align_or_ofs = 0;
                    std::memcpy(&pages, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&align_or_ofs, fastmem_base_ + out_addr + 16, 8);
                    if ((flags & 1u) == 0) { // not fixed -> allocate VA
                        const uint64_t align = align_or_ofs >= 0x10000 ? align_or_ofs : 0x10000ull;
                        const uint64_t va = (next_gpu_iova_ + align - 1) & ~(align - 1);
                        const uint64_t bytes = static_cast<uint64_t>(pages) * (page_size ? page_size : 0x1000u);
                        next_gpu_iova_ = va + (bytes ? bytes : 0x10000ull);
                        std::memcpy(fastmem_base_ + out_addr + 16, &va, 8);
                    }
                }
            } else if (io_code == 0x4103u) { // NVGPU_AS_IOCTL_FREE_SPACE
                if (in_addr != 0 && in_sz >= 16) {
                    uint64_t offset = 0;
                    uint32_t pages = 0, page_size = 0;
                    std::memcpy(&offset, fastmem_base_ + in_addr + 0, 8);
                    std::memcpy(&pages, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&page_size, fastmem_base_ + in_addr + 12, 4);
                    const uint64_t sz = static_cast<uint64_t>(pages) * (page_size ? page_size : 0x1000u);
                    if (offset != 0ull && sz > 0ull) {
                        const uint64_t fend = offset + sz;
                        bool has_live = (TranslateGpuVaLockFree(offset) != 0ull);
                        if (!has_live) {
                            for (const auto& kv : nv_as_mappings_) {
                                if (kv.second.gpu_va < fend && kv.second.gpu_va + kv.second.size > offset) {
                                    has_live = true;
                                    break;
                                }
                            }
                        }
                        if (has_live) {
                            pthread_mutex_lock(&gpu_mtx_);
                            while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                                pthread_mutex_unlock(&ipc_mtx_);
                                pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                pthread_mutex_unlock(&gpu_mtx_);
                                pthread_mutex_lock(&ipc_mtx_);
                                pthread_mutex_lock(&gpu_mtx_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                        }
                        std::vector<NvAsMapping> keep;
                        for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                            const uint64_t c0 = it->second.gpu_va;
                            const uint64_t c1 = c0 + it->second.size;
                            if (c0 < fend && c1 > offset) {
                                if (c0 < offset) keep.push_back({c0, offset - c0, it->second.handle});
                                if (c1 > fend) keep.push_back({fend, c1 - fend, it->second.handle});
                                it = nv_as_mappings_.erase(it);
                            } else {
                                ++it;
                            }
                        }
                        for (const auto& k : keep) nv_as_mappings_[k.gpu_va] = k;
                        AddGpuMap({offset, 0ull, sz, 0u, 0ull}, false);
                        gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                }
            } else if (io_code == 0x4105u) { // NVGPU_AS_IOCTL_UNMAP_BUFFER
                if (in_addr != 0 && in_sz >= 8) {
                    uint64_t gpu_va = 0;
                    std::memcpy(&gpu_va, fastmem_base_ + in_addr, 8);
                    if (nv_as_mappings_.find(gpu_va) != nv_as_mappings_.end()) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    auto mit = nv_as_mappings_.find(gpu_va);
                    if (mit != nv_as_mappings_.end()) {
                        const uint64_t mlo = mit->second.gpu_va;
                        const uint64_t mhi = mlo + mit->second.size;
                        const uint32_t mhandle = mit->second.handle;
                        nv_as_mappings_.erase(mit);
                        std::vector<std::pair<uint64_t, uint64_t>> unmap_spans;
                        uint64_t cur = mlo;
                        while (cur < mhi) {
                            const GpuVaMap* am = FindGpuMapLockFree(cur);
                            if (am == nullptr) {
                                uint64_t next_g = mhi;
                                const size_t mc_u = gpu_map_count_.load(std::memory_order_acquire);
                                for (size_t j = 0; j < mc_u; ++j) {
                                    const uint64_t gj = gpu_maps_[j].gpu_va;
                                    if (gj > cur && gj < next_g) next_g = gj;
                                }
                                cur = next_g;
                                continue;
                            }
                            const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                            const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                            const uint64_t seg_end = (span_end < mhi) ? span_end : mhi;
                            if (span.cpu_va != 0ull && span.is_implicit == 0u && span.handle == mhandle) {
                                if (!unmap_spans.empty() && unmap_spans.back().first + unmap_spans.back().second == cur) {
                                    unmap_spans.back().second += (seg_end - cur);
                                } else {
                                    unmap_spans.push_back({cur, seg_end - cur});
                                }
                            }
                            cur = seg_end;
                        }
                        for (const auto& sp : unmap_spans) {
                            AddGpuMap({sp.first, 0ull, sp.second, 0u, 0ull}, false);
                        }
                        if (!unmap_spans.empty()) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                    }
                }
            } else if (io_code == 0x4106u) { // NVGPU_AS_IOCTL_MAP_BUFFER_EX
                if (out_addr != 0 && out_sz >= 40) {
                    uint32_t flags = 0, kind_in = 0, handle = 0, page_size = 0;
                    uint64_t buf_ofs = 0, map_sz = 0, gpu_va = 0;
                    std::memcpy(&flags, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&kind_in, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&handle, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&page_size, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&buf_ofs, fastmem_base_ + out_addr + 16, 8);
                    std::memcpy(&map_sz, fastmem_base_ + out_addr + 24, 8);
                    std::memcpy(&gpu_va, fastmem_base_ + out_addr + 32, 8);
                    const bool is_modify = (flags & 0x100u) != 0u;
                    if (is_modify) {
                        auto mit = nv_as_mappings_.find(gpu_va);
                        const uint32_t eff_h = (handle != 0u) ? handle
                                             : ((mit != nv_as_mappings_.end()) ? mit->second.handle : 0u);
                        const uint64_t mod_gva = gpu_va + buf_ofs;
                        uint64_t mod_sz = map_sz;
                        if (mod_sz == 0ull && mit != nv_as_mappings_.end() && mit->second.size > buf_ofs) {
                            mod_sz = mit->second.size - buf_ofs;
                        }
                        auto hit = nv_nvmap_handles_.find(eff_h);
                        uint64_t mod_cva = 0ull;
                        if (hit != nv_nvmap_handles_.end() && hit->second.cpu_addr != 0ull) {
                            mod_cva = hit->second.cpu_addr + buf_ofs;
                            if (mod_sz == 0ull && hit->second.size > buf_ofs) mod_sz = hit->second.size - buf_ofs;
                        } else {
                            mod_cva = TranslateGpuVaLockFree(mod_gva);
                        }
                        if (mod_gva != 0ull && mod_cva != 0ull && mod_sz > 0ull) {
                            const uint32_t aflags = (hit != nv_nvmap_handles_.end()) ? hit->second.alloc_flags : 0u;
                            const uint32_t hmask = (hit != nv_nvmap_handles_.end()) ? hit->second.heap_mask : 0u;
                            const uint8_t nkind = (kind_in != 0xFFFFFFFFu && kind_in != 0u)
                                                      ? static_cast<uint8_t>(kind_in & 0xFFu)
                                                      : ((hit != nv_nvmap_handles_.end()) ? hit->second.kind : 0u);
                            AddGpuMap({mod_gva, mod_cva, mod_sz, eff_h, buf_ofs, aflags, flags, hmask, nkind}, false);
                            gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        }
                    } else {
                        auto hit = nv_nvmap_handles_.find(handle);
                        uint64_t cpu_va = 0;
                        uint64_t eff_sz = map_sz;
                        if (hit != nv_nvmap_handles_.end()) {
                            if (eff_sz == 0 && hit->second.size > buf_ofs) {
                                eff_sz = hit->second.size - buf_ofs;
                            }
                            if (hit->second.cpu_addr != 0) {
                                cpu_va = hit->second.cpu_addr + buf_ofs;
                            }
                        }
                        if (eff_sz == 0) eff_sz = 0x10000ull;
                        if ((flags & 1u) == 0u) {
                            const auto as_it = nv_as_state_.find(fd);
                            const uint32_t fd_bps = (as_it != nv_as_state_.end() && as_it->second.big_page_size != 0u)
                                                        ? as_it->second.big_page_size : as_big_page_size_;
                            const uint64_t align = (page_size >= 0x10000u) ? static_cast<uint64_t>(page_size)
                                                                           : static_cast<uint64_t>(fd_bps ? fd_bps : 0x20000u);
                            gpu_va = (next_gpu_iova_ + align - 1ull) & ~(align - 1ull);
                            next_gpu_iova_ = gpu_va + eff_sz;
                            std::memcpy(fastmem_base_ + out_addr + 32, &gpu_va, 8);
                        }
                        if (gpu_va != 0 && cpu_va != 0 && eff_sz > 0) {
                            if ((flags & 1u) != 0u) {
                                bool map_overwrites_live = (TranslateGpuVaLockFree(gpu_va) != 0ull);
                                if (!map_overwrites_live && !nv_as_mappings_.empty()) {
                                    const uint64_t gend = gpu_va + eff_sz;
                                    for (const auto& kv : nv_as_mappings_) {
                                        if (kv.second.gpu_va < gend && kv.second.gpu_va + kv.second.size > gpu_va) {
                                            map_overwrites_live = true;
                                            break;
                                        }
                                    }
                                }
                                if (map_overwrites_live) {
                                    pthread_mutex_lock(&gpu_mtx_);
                                    while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                                        pthread_mutex_unlock(&ipc_mtx_);
                                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                        pthread_mutex_unlock(&gpu_mtx_);
                                        pthread_mutex_lock(&ipc_mtx_);
                                        pthread_mutex_lock(&gpu_mtx_);
                                    }
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                            }
                            const uint32_t aflags = (hit != nv_nvmap_handles_.end()) ? hit->second.alloc_flags : 0u;
                            const uint32_t hmask = (hit != nv_nvmap_handles_.end()) ? hit->second.heap_mask : 0u;
                            const uint8_t nkind = (kind_in != 0xFFFFFFFFu && kind_in != 0u)
                                                      ? static_cast<uint8_t>(kind_in & 0xFFu)
                                                      : ((hit != nv_nvmap_handles_.end()) ? hit->second.kind : 0u);
                            AddGpuMap({gpu_va, cpu_va, eff_sz, handle, buf_ofs, aflags, flags, hmask, nkind}, false);
                            gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                            const uint64_t gend = gpu_va + eff_sz;
                            std::vector<NvAsMapping> split_keep;
                            for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                                const uint64_t c0 = it->second.gpu_va;
                                const uint64_t c1 = c0 + it->second.size;
                                if (c0 < gend && c1 > gpu_va) {
                                    if (c0 < gpu_va) split_keep.push_back({c0, gpu_va - c0, it->second.handle});
                                    if (c1 > gend) split_keep.push_back({gend, c1 - gend, it->second.handle});
                                    it = nv_as_mappings_.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                            for (const auto& sk : split_keep) nv_as_mappings_[sk.gpu_va] = sk;
                            nv_as_mappings_[gpu_va] = {gpu_va, eff_sz, handle};
                        }
                    }
                }
            } else if (io_code == 0x4114u) { // NVGPU_AS_IOCTL_REMAP
                if (in_addr != 0 && in_sz >= 20) {
                    const size_t n = static_cast<size_t>(in_sz / 20u);
                    const auto as_it = nv_as_state_.find(fd);
                    const uint32_t fd_bps = (as_it != nv_as_state_.end() && as_it->second.big_page_size != 0u)
                                                ? as_it->second.big_page_size : as_big_page_size_;
                    const uint64_t bp = fd_bps ? static_cast<uint64_t>(fd_bps) : 0x20000ull;
                    bool remap_needs_snap_wait = false;
                    for (size_t i = 0; i < n && !remap_needs_snap_wait; ++i) {
                        const uint8_t* ent = fastmem_base_ + in_addr + i * 20u;
                        uint32_t handle = 0, as_ofs = 0, pages = 0;
                        std::memcpy(&handle, ent + 4, 4);
                        std::memcpy(&as_ofs, ent + 12, 4);
                        std::memcpy(&pages, ent + 16, 4);
                        const uint64_t gva = static_cast<uint64_t>(as_ofs) * bp;
                        const uint64_t sz = static_cast<uint64_t>(pages) * bp;
                        if (sz == 0) continue;
                        if (handle == 0u || TranslateGpuVaLockFree(gva) != 0ull) {
                            remap_needs_snap_wait = true;
                        } else if (!nv_as_mappings_.empty()) {
                            const uint64_t gend = gva + sz;
                            for (const auto& kv : nv_as_mappings_) {
                                if (kv.second.gpu_va < gend && kv.second.gpu_va + kv.second.size > gva) {
                                    remap_needs_snap_wait = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (remap_needs_snap_wait) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_present_snapped_ < gpu_present_submitted_) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    bool any = false;
                    for (size_t i = 0; i < n; ++i) {
                        const uint8_t* ent = fastmem_base_ + in_addr + i * 20u;
                        uint16_t rflags = 0, rkind = 0;
                        uint32_t handle = 0, h_ofs = 0, as_ofs = 0, pages = 0;
                        std::memcpy(&rflags, ent + 0, 2);
                        std::memcpy(&rkind, ent + 2, 2);
                        std::memcpy(&handle, ent + 4, 4);
                        std::memcpy(&h_ofs, ent + 8, 4);
                        std::memcpy(&as_ofs, ent + 12, 4);
                        std::memcpy(&pages, ent + 16, 4);
                        const uint64_t gpu_va = static_cast<uint64_t>(as_ofs) * bp;
                        const uint64_t sz = static_cast<uint64_t>(pages) * bp;
                        if (sz == 0) continue;
                        const uint64_t gend = gpu_va + sz;
                        if (!nv_as_mappings_.empty()) {
                            std::vector<NvAsMapping> split_keep;
                            for (auto it = nv_as_mappings_.begin(); it != nv_as_mappings_.end(); ) {
                                const uint64_t c0 = it->second.gpu_va;
                                const uint64_t c1 = c0 + it->second.size;
                                if (c0 < gend && c1 > gpu_va) {
                                    if (c0 < gpu_va) split_keep.push_back({c0, gpu_va - c0, it->second.handle});
                                    if (c1 > gend) split_keep.push_back({gend, c1 - gend, it->second.handle});
                                    it = nv_as_mappings_.erase(it);
                                } else {
                                    ++it;
                                }
                            }
                            for (const auto& sk : split_keep) nv_as_mappings_[sk.gpu_va] = sk;
                        }
                        if (handle == 0u) {
                            AddGpuMap({gpu_va, 0ull, sz, 0u, 0ull}, false);
                            any = true;
                        } else if (auto hit = nv_nvmap_handles_.find(handle);
                                   hit != nv_nvmap_handles_.end() && hit->second.cpu_addr != 0) {
                            const uint64_t buf_ofs = static_cast<uint64_t>(h_ofs) * bp;
                            const uint8_t nkind = (rkind != 0u) ? static_cast<uint8_t>(rkind & 0xFFu) : hit->second.kind;
                            AddGpuMap({gpu_va, hit->second.cpu_addr + buf_ofs, sz, handle, buf_ofs,
                                       hit->second.alloc_flags, static_cast<uint32_t>(rflags), hit->second.heap_mask, nkind}, false);
                            any = true;
                        }
                    }
                    if (any) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                }
            } else if (io_code == 0x4803u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_TIMEOUT
                // Accepted.
            } else if (io_code == 0x4809u && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ALLOC_OBJ_CTX
                // Accepted (preserve guest class_num/flags; Switch 2 uses native Ampere classes).
            } else if (io_code == 0x480Bu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_ZCULL_BIND
                // Accepted.
            } else if (io_code == 0x480Cu && dev_kind == NvDevKind::HostGpu) { // NVGPU_CHANNEL_IOCTL_SET_ERROR_NOTIFIER
                // Accepted.
            } else if (io_code == 0x4817u) { // NVGPU_GPU_IOCTL_GET_ERROR_NOTIFICATION
                if (out_addr != 0 && out_sz >= 16) {
                    std::memset(fastmem_base_ + out_addr, 0, 16);
                }
            } else if (io_code == 0x4818u || io_code == 0x481Au) { // ALLOC_GPFIFO_EX / ALLOC_GPFIFO_EX2
                if (out_addr != 0 && out_sz >= 20) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint32_t cur_sub = __atomic_load_n(&submitted_gpu_syncpt_[ch_sp], __ATOMIC_ACQUIRE);
                    const uint32_t fence[2] = {ch_sp, cur_sub};
                    std::memcpy(fastmem_base_ + out_addr + 12, fence, 8);
                }
            } else if (io_code == 0x481Eu) { // NVGPU_CHANNEL_IOCTL_GET_USER_SYNCPOINT
                if (out_addr != 0 && out_sz >= 16) {
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
                    const uint64_t sp_va = shim_base + static_cast<uint64_t>(ch_sp) * 0x1000ull;
                    const uint32_t sp_max = 0x7FFFFFFFu;
                    std::memcpy(fastmem_base_ + out_addr + 0, &sp_va, 8);
                    std::memcpy(fastmem_base_ + out_addr + 8, &ch_sp, 4);
                    std::memcpy(fastmem_base_ + out_addr + 12, &sp_max, 4);
                }
            } else if (io_code == 0x481Bu || io_code == 0x4808u) { // NVGPU_CHANNEL_IOCTL_KICKOFF_PB / SUBMIT_GPFIFO
                if (out_addr != 0 && out_sz >= 24) {
                    if (gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                        pthread_mutex_lock(&gpu_mtx_);
                        while (!gpu_stop_ && gpu_drain_waiters_.load(std::memory_order_acquire) != 0u) {
                            pthread_mutex_unlock(&ipc_mtx_);
                            pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            pthread_mutex_unlock(&gpu_mtx_);
                            pthread_mutex_lock(&ipc_mtx_);
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        pthread_mutex_unlock(&gpu_mtx_);
                    }
                    const uint64_t submit_ns = platform::NowNs();
                    uint32_t num_entries = 0, flags = 0, fv_in = 0;
                    std::memcpy(&num_entries, fastmem_base_ + out_addr + 8, 4);
                    std::memcpy(&flags, fastmem_base_ + out_addr + 12, 4);
                    std::memcpy(&fv_in, fastmem_base_ + out_addr + 20, 4);
                    const uint32_t ch_sp = GetOrAllocGpuChannelSyncpt(fd);
                    // Exact Tegra NVDRV SubmitGpfifo syncpoint increment:
                    // bit 1 (fence_increment) appends +2; bit 8 (increment_value) adds fv_in (0 when fv_in==0).
                    const uint32_t sp_inc = (((flags & 2u) != 0u) ? 2u : 0u) +
                                            (((flags & 0x100u) != 0u) ? fv_in : 0u);
                    const bool bumped_sp1 = (sp_inc > 0u);
                    const uint32_t post_sp1 = __atomic_add_fetch(&submitted_gpu_syncpt_[ch_sp], sp_inc, __ATOMIC_ACQ_REL);
                    const uint32_t fence[2] = {ch_sp, post_sp1};
                    std::memcpy(fastmem_base_ + out_addr + 16, fence, 8);
                    // Switch 2 hardware preserves SubmitGpfifo args.flags (do NOT zero out_addr+12).
                    ++gpfifo_submits_;
                    uint64_t ent_addr = 0;
                    uint64_t ent_sz = 0;
                    uint64_t kickoff_va = 0;
                    if (inl_in_addr != 0 && inl_in_sz >= 8) {
                        ent_addr = inl_in_addr;
                        ent_sz = inl_in_sz;
                    } else if (io_code == 0x481Bu && num_entries > 0) {
                        std::memcpy(&kickoff_va, fastmem_base_ + out_addr + 0, 8);
                        const uint64_t need_sz = static_cast<uint64_t>(num_entries) * 8ull;
                        if (kickoff_va >= 0x100000ull && num_entries <= 65536u &&
                            kickoff_va <= memory::kFastmemSize && need_sz <= memory::kFastmemSize - kickoff_va) {
                            ent_addr = kickoff_va;
                            ent_sz = need_sz;
                        } else if (in_addr != 0 && in_sz > 24) {
                            ent_addr = in_addr + 24ull;
                            ent_sz = in_sz - 24ull;
                        }
                    } else if (in_addr != 0 && in_sz > 24) {
                        ent_addr = in_addr + 24ull;
                        ent_sz = in_sz - 24ull;
                    }
                    if (gpfifo_submits_ <= 15) {
                        platform::Log("nvdrv: SubmitGpfifo #%llu (fd=%u entries=%u flags=0x%x fv_in=%u inl_in=0x%llx(%llu) ent=0x%llx(%llu) -> syncpt[%u]=%u)",
                                      static_cast<unsigned long long>(gpfifo_submits_), fd, num_entries, flags, fv_in,
                                      static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                      static_cast<unsigned long long>(ent_addr), static_cast<unsigned long long>(ent_sz),
                                      ch_sp, post_sp1);
                    }
                    if (ent_addr == 0 && num_entries > 0) {
                        static uint32_t s_drop_no_ent_logs = 0u;
                        if (s_drop_no_ent_logs++ < 16u) {
                            platform::Log("nvdrv: WARNING SubmitGpfifo dropped %u entries (io=0x%x fd=%u in=0x%llx(%llu) inl=0x%llx(%llu) kickoff_va=0x%llx)",
                                          num_entries, io_code, fd,
                                          static_cast<unsigned long long>(in_addr), static_cast<unsigned long long>(in_sz),
                                          static_cast<unsigned long long>(inl_in_addr), static_cast<unsigned long long>(inl_in_sz),
                                          static_cast<unsigned long long>(kickoff_va));
                        }
                    }
                    if (ent_addr != 0 && ent_sz >= 8 && num_entries > 0) {
                        const uint32_t max_e = static_cast<uint32_t>(ent_sz / 8);
                        const uint32_t n = num_entries < max_e ? num_entries : max_e;
                        EnsureGpuThreadStarted();
                        // Release global ipc_mtx_ under dedicated gpfifo_submit_mtx_ so Cores 1-5 audio/HID/fs/vi2
                        // never stall during large pushbuffer copies while preserving strict submit/present order!
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_unlock(&ipc_mtx_);
                        constexpr size_t kMaxSubmitChunkWords = 2097152u;
                        constexpr size_t kChunkReserveCap = 2097152u;
                        const uint32_t pre_sp1 = post_sp1 - sp_inc;
                        const uint8_t* const ent_ptr = fastmem_base_ + ent_addr;
                        auto init_chunk = [&](GpuWorkItem& w, uint32_t rem_e) {
                            w.is_present = false;
                            w.is_offscreen_flush = false;
                            w.syncpt_id = ch_sp;
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = post_sp1;
                            w.channel = static_cast<int32_t>(fd);
                            const size_t er = rem_e < 65536u ? rem_e : 65536u;
                            w.entry_lengths.clear();
                            w.entry_gvas.clear();
                            if (w.entry_lengths.capacity() < er) w.entry_lengths.reserve(er);
                            if (w.entry_gvas.capacity() < er) w.entry_gvas.reserve(er);
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t want_w = est_w < kChunkReserveCap ? est_w : kChunkReserveCap;
                            if (w.words.capacity() < want_w) w.words.reserve(want_w);
                        };
                        auto pop_best_from = [&](std::vector<GpuWorkItem>& pool, uint32_t rem_e) -> GpuWorkItem {
                            GpuWorkItem out{};
                            if (pool.empty()) return out;
                            const size_t est_w = static_cast<size_t>(rem_e) * 48u;
                            const size_t target = (est_w < kChunkReserveCap) ? est_w : kChunkReserveCap;
                            size_t best_fit = SIZE_MAX;
                            size_t best_fit_cap = SIZE_MAX;
                            size_t largest_idx = 0u;
                            size_t largest_cap = 0u;
                            for (size_t pi = 0u; pi < pool.size(); ++pi) {
                                const size_t c = pool[pi].words.capacity();
                                if (c >= target && c < best_fit_cap) {
                                    best_fit = pi;
                                    best_fit_cap = c;
                                }
                                if (c >= largest_cap) {
                                    largest_cap = c;
                                    largest_idx = pi;
                                }
                            }
                            const size_t pick = (best_fit != SIZE_MAX) ? best_fit : largest_idx;
                            out = std::move(pool[pick]);
                            if (pick + 1u < pool.size()) {
                                pool[pick] = std::move(pool.back());
                            }
                            pool.pop_back();
                            out.words.clear();
                            out.entry_lengths.clear();
                            out.entry_gvas.clear();
                            return out;
                        };
                        auto pop_local_or_refill = [&](uint32_t rem_e) -> GpuWorkItem {
                            if (gpu_local_free_pool_.empty()) {
                                pthread_mutex_lock(&gpu_mtx_);
                                if (!gpu_free_pool_.empty()) {
                                    gpu_local_free_pool_.swap(gpu_free_pool_);
                                }
                                pthread_mutex_unlock(&gpu_mtx_);
                            }
                            return pop_best_from(gpu_local_free_pool_, rem_e);
                        };
                        uint64_t pend_cva = 0ull;
                        size_t pend_words = 0u;
                        auto flush_pend = [&](GpuWorkItem& w) {
                            if (pend_words != 0u) {
                                const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + pend_cva);
                                w.words.append_fast(src_w, pend_words);
                                pend_words = 0u;
                                pend_cva = 0ull;
                            }
                        };
                        auto append_ent = [&](GpuWorkItem& w, uint32_t wl, uint64_t eg) {
                            if (__builtin_expect(w.entry_lengths.size() < w.entry_lengths.capacity() &&
                                                 w.entry_gvas.size() < w.entry_gvas.capacity(), 1)) {
                                w.entry_lengths.push_back_unchecked(wl);
                                w.entry_gvas.push_back_unchecked(eg);
                            } else {
                                w.entry_lengths.push_back(wl);
                                w.entry_gvas.push_back(eg);
                            }
                        };
                        auto flush_mid_chunk = [&](GpuWorkItem& w, uint32_t rem_entries_after) {
                            flush_pend(w);
                            w.pre_syncpt1 = pre_sp1;
                            w.post_syncpt1 = pre_sp1;
                            w.submit_ns = submit_ns;
                            w.queued_ns = platform::NowNs();
                            pthread_mutex_lock(&gpu_mtx_);
                            gpu_queue_.push_back(std::move(w));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            w = pop_best_from(gpu_local_free_pool_, rem_entries_after);
                            init_chunk(w, rem_entries_after);
                        };
                        GpuWorkItem item = pop_local_or_refill(n);
                        init_chunk(item, n);
                        const uint64_t cur_span_ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
                        if (gpfifo_span_epoch_ != cur_span_ep) {
                            for (auto& gse : gpfifo_span_cache_) gse = {};
                            gpfifo_span_mru_ = {};
                            gpfifo_span_epoch_ = cur_span_ep;
                        }
                        auto& span_cache = gpfifo_span_cache_;
                        auto& span_mru = gpfifo_span_mru_;
#ifndef MARIACHII_PUBLIC_BUILD
                        const bool mboot_rec_gp = mboot_recorder_.IsRecording();
                        MbootGpfifoEntry mboot_gp_ents[kMbootMaxGpfifoSampleEntries]{};
                        size_t mboot_gp_cnt = 0u;
                        uint32_t mboot_gp_checked = 0u;
                        uint32_t mboot_gp_unmapped = 0u;
#endif
                        for (uint32_t ei = 0; ei < n; ++ei) {
                            const uint64_t live_ep = gpu_tlb_epoch_.load(std::memory_order_acquire);
                            if (__builtin_expect(gpfifo_span_epoch_ != live_ep, 0)) {
                                for (auto& gse : gpfifo_span_cache_) gse = {};
                                gpfifo_span_mru_ = {};
                                gpfifo_span_epoch_ = live_ep;
                            }
                            uint64_t raw = 0;
                            std::memcpy(&raw, ent_ptr + static_cast<size_t>(ei) * 8u, 8);
                            const uint64_t gva = raw & 0xFFFFFFFFFCull;
                            const uint32_t words = static_cast<uint32_t>((raw >> 42) & 0x1FFFFFull);
                            if (words == 0 || words > 0x1FFFFFu) {
                                static uint32_t s_skip_words_logs = 0u;
                                if (s_skip_words_logs++ < 16u) {
                                    platform::Log("nvdrv: WARNING SubmitGpfifo skipped entry %u/%u (fd=%u raw=0x%llx gva=0x%llx words=%u)",
                                                  ei, n, fd, static_cast<unsigned long long>(raw),
                                                  static_cast<unsigned long long>(gva), words);
                                }
                                continue;
                            }
                            if (!item.entry_lengths.empty() && item.words.size() + pend_words + words > kMaxSubmitChunkWords) {
                                flush_mid_chunk(item, n - ei);
                            }
                            const uint64_t total_bytes = static_cast<uint64_t>(words) * 4ull;
                            const uint64_t gva_end = gva + total_bytes;
                            uint64_t hit_cva = 0;
                            if (__builtin_expect(gva >= span_mru.gva && gva_end <= span_mru.end && span_mru.cva >= 0x100000ull, 1)) {
                                hit_cva = span_mru.cva + (gva - span_mru.gva);
                            } else {
                                const size_t sslot = static_cast<size_t>(((gva >> 16) ^ (gva >> 28)) & 511u);
                                const auto& se = span_cache[sslot];
                                if (gva >= se.gva && gva_end <= se.end && se.cva >= 0x100000ull) {
                                    hit_cva = se.cva + (gva - se.gva);
                                    span_mru = se;
                                } else {
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    if (TranslateGpuVaFullSpanIpc(gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[sslot] = ent;
                                        span_mru = ent;
                                        if (gva_end <= send) {
                                            hit_cva = scva + (gva - sb);
                                        }
                                    }
                                }
                            }
                            if (__builtin_expect(hit_cva != 0, 1)) {
                                if (pend_words != 0u && hit_cva == pend_cva + static_cast<uint64_t>(pend_words) * 4ull) {
                                    pend_words += words;
                                } else {
                                    flush_pend(item);
                                    pend_cva = hit_cva;
                                    pend_words = words;
                                }
#ifndef MARIACHII_PUBLIC_BUILD
                                if (mboot_rec_gp) {
                                    ++mboot_gp_checked;
                                    if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                        mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, hit_cva};
                                    }
                                }
#endif
                                append_ent(item, words, gva);
                            } else {
                                flush_pend(item);
                                const size_t base_w = item.words.size();
                                uint64_t copied = 0;
                                bool span_ok = true;
                                while (copied < total_bytes) {
                                    uint64_t contig = 0;
                                    const uint64_t cur_gva = gva + copied;
                                    uint64_t sb = 0, send = 0, scva = 0;
                                    uint64_t cva = 0;
                                    if (TranslateGpuVaFullSpanIpc(cur_gva, &sb, &send, &scva) && scva >= 0x100000ull) {
                                        cva = scva + (cur_gva - sb);
                                        contig = send - cur_gva;
                                        const GpfifoSpanEnt ent{sb, send, scva};
                                        span_cache[((cur_gva >> 16) ^ (cur_gva >> 28)) & 511u] = ent;
                                        span_mru = ent;
                                    }
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || contig == 0) {
                                        span_ok = false;
                                        break;
                                    }
                                    const uint64_t rem = total_bytes - copied;
                                    const uint64_t chunk = (rem < contig) ? rem : contig;
                                    const size_t cw = static_cast<size_t>(chunk >> 2);
                                    if (cw > 0u) {
                                        const auto* src_w = reinterpret_cast<const uint32_t*>(fastmem_base_ + cva);
                                        item.words.append_fast(src_w, cw);
                                        copied += static_cast<uint64_t>(cw) * 4ull;
                                    } else {
                                        uint8_t tail_b[4]{};
                                        uint64_t got = 0;
                                        while (got < 4ull && copied + got < total_bytes) {
                                            uint64_t tc = 0;
                                            const uint64_t tcva = TranslateGpuVaSpanIpc(gva + copied + got, &tc);
                                            if (tcva < 0x100000ull || tcva >= 0x4000000000ull || tc == 0) {
                                                span_ok = false;
                                                break;
                                            }
                                            const uint64_t take = (4ull - got < tc) ? (4ull - got) : tc;
                                            std::memcpy(tail_b + got, fastmem_base_ + tcva, static_cast<size_t>(take));
                                            got += take;
                                        }
                                        if (!span_ok) break;
                                        uint32_t tw = 0;
                                        std::memcpy(&tw, tail_b, 4);
                                        item.words.push_back(tw);
                                        copied += 4ull;
                                    }
                                }
                                if (!span_ok) {
                                    static uint32_t s_bad_span_logs = 0u;
                                    if (s_bad_span_logs++ < 16u) {
                                        platform::Log("nvdrv: WARNING SubmitGpfifo unmapped GPFIFO entry %u/%u (fd=%u gva=0x%llx words=%u copied=%llu/%llu)",
                                                      ei, n, fd, static_cast<unsigned long long>(gva), words,
                                                      static_cast<unsigned long long>(copied),
                                                      static_cast<unsigned long long>(total_bytes));
                                    }
#ifndef MARIACHII_PUBLIC_BUILD
                                    if (mboot_rec_gp) {
                                        ++mboot_gp_checked;
                                        ++mboot_gp_unmapped;
                                        if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                            mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, 0ull};
                                        }
                                    }
#endif
                                    item.words.resize_shrink(base_w);
                                    continue;
                                }
#ifndef MARIACHII_PUBLIC_BUILD
                                if (mboot_rec_gp) {
                                    ++mboot_gp_checked;
                                    if (mboot_gp_cnt < kMbootMaxGpfifoSampleEntries) {
                                        mboot_gp_ents[mboot_gp_cnt++] = {gva, total_bytes, TranslateGpuVaLockFree(gva)};
                                    }
                                }
#endif
                                append_ent(item, words, gva);
                            }
                            if (item.words.size() + pend_words >= kMaxSubmitChunkWords && ei + 1u < n) {
                                flush_mid_chunk(item, n - (ei + 1u));
                            }
                        }
                        flush_pend(item);
                        if (!item.entry_lengths.empty() || bumped_sp1) {
                            item.pre_syncpt1 = pre_sp1;
                            item.post_syncpt1 = post_sp1;
                            pthread_mutex_lock(&gpu_mtx_);
                            item.submit_ns = submit_ns;
                            item.queued_ns = platform::NowNs();
                            gpu_queue_.push_back(std::move(item));
                            pthread_cond_signal(&gpu_cv_);
                            if (gpu_local_free_pool_.empty() && !gpu_free_pool_.empty()) {
                                gpu_local_free_pool_.swap(gpu_free_pool_);
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                        } else if (item.words.capacity() > 0u) {
                            if (gpu_local_free_pool_.size() < 24u) {
                                gpu_local_free_pool_.push_back(std::move(item));
                            }
                        }
#ifndef MARIACHII_PUBLIC_BUILD
                        if (mboot_rec_gp && mboot_gp_checked > 0u) {
                            mboot_recorder_.RecordGpfifoValidate(fd, mboot_gp_ents, mboot_gp_cnt,
                                                                 mboot_gp_checked, mboot_gp_unmapped);
                        }
#endif
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&ipc_mtx_);
                    } else if (bumped_sp1) {
                        EnsureGpuThreadStarted();
                        GpuWorkItem item{};
                        item.is_present = false;
                        item.syncpt_id = ch_sp;
                        item.pre_syncpt1 = post_sp1 - sp_inc;
                        item.post_syncpt1 = post_sp1;
                        item.channel = static_cast<int32_t>(fd);
                        pthread_mutex_lock(&gpfifo_submit_mtx_);
                        pthread_mutex_lock(&gpu_mtx_);
                        item.submit_ns = submit_ns;
                        item.queued_ns = platform::NowNs();
                        gpu_queue_.push_back(std::move(item));
                        pthread_cond_signal(&gpu_cv_);
                        pthread_mutex_unlock(&gpu_mtx_);
                        pthread_mutex_unlock(&gpfifo_submit_mtx_);
                    }
                }
            } else if (io_code == 0x0101u) { // NVMAP_IOC_CREATE
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t req_sz = 0;
                    std::memcpy(&req_sz, fastmem_base_ + out_addr, 4);
                    const uint32_t h = next_nvmap_handle_++;
                    NvMapHandleObj ent{};
                    ent.orig_size = req_sz;
                    ent.size = (req_sz + 0xFFFu) & ~0xFFFu;
                    nv_nvmap_handles_[h] = ent;
                    std::memcpy(fastmem_base_ + out_addr + 4, &h, 4);
                }
            } else if (io_code == 0x0104u) { // NVMAP_IOC_ALLOC
                if (in_addr != 0 && in_sz >= 32) {
                    uint32_t h = 0, heap_mask = 0, alloc_flags = 0, align = 0x1000u;
                    uint8_t kind = 0;
                    uint64_t addr = 0;
                    std::memcpy(&h, fastmem_base_ + in_addr + 0, 4);
                    std::memcpy(&heap_mask, fastmem_base_ + in_addr + 4, 4);
                    std::memcpy(&alloc_flags, fastmem_base_ + in_addr + 8, 4);
                    std::memcpy(&align, fastmem_base_ + in_addr + 12, 4);
                    std::memcpy(&kind, fastmem_base_ + in_addr + 16, 1);
                    std::memcpy(&addr, fastmem_base_ + in_addr + 24, 8);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        hit->second.heap_mask = heap_mask;
                        hit->second.alloc_flags = alloc_flags;
                        hit->second.align = (align < 0x1000u) ? 0x1000u : align;
                        hit->second.kind = kind;
                        hit->second.cpu_addr = addr;
                        hit->second.allocated = true;
                    }
                }
            } else if (io_code == 0x0105u) { // NVMAP_IOC_FREE
                if (out_addr != 0 && out_sz >= 24) {
                    uint32_t h = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        std::vector<std::pair<uint64_t, uint64_t>> unmap_spans;
                        for (auto mit = nv_as_mappings_.begin(); mit != nv_as_mappings_.end(); ) {
                            if (mit->second.handle == h) {
                                const uint64_t mlo = mit->second.gpu_va;
                                const uint64_t mhi = mlo + mit->second.size;
                                uint64_t cur = mlo;
                                while (cur < mhi) {
                                    const GpuVaMap* am = FindGpuMapLockFree(cur);
                                    if (am == nullptr) {
                                        uint64_t next_g = mhi;
                                        const size_t mc_u = gpu_map_count_.load(std::memory_order_acquire);
                                        for (size_t j = 0; j < mc_u; ++j) {
                                            const uint64_t gj = gpu_maps_[j].gpu_va;
                                            if (gj > cur && gj < next_g) next_g = gj;
                                        }
                                        cur = next_g;
                                        continue;
                                    }
                                    const GpuVaMap span = MakeGpuTlbEntry(am, cur);
                                    const uint64_t span_end = (span.gpu_va + span.size > cur) ? (span.gpu_va + span.size) : (cur + 0x1000ull);
                                    const uint64_t seg_end = (span_end < mhi) ? span_end : mhi;
                                    if (span.cpu_va != 0ull && span.is_implicit == 0u && span.handle == h) {
                                        unmap_spans.push_back({cur, seg_end - cur});
                                    }
                                    cur = seg_end;
                                }
                                mit = nv_as_mappings_.erase(mit);
                            } else {
                                ++mit;
                            }
                        }
                        for (const auto& sp : unmap_spans) {
                            AddGpuMap({sp.first, 0ull, sp.second, 0u, 0ull}, false);
                        }
                        if (!unmap_spans.empty()) gpu_tlb_epoch_.fetch_add(1, std::memory_order_release);
                        host1x_video_.FreeNvMapHandle(h);
                        std::memcpy(fastmem_base_ + out_addr + 8, &hit->second.cpu_addr, 8);
                        std::memcpy(fastmem_base_ + out_addr + 16, &hit->second.size, 4);
                        nv_nvmap_handles_.erase(hit);
                    }
                }
            } else if (io_code == 0x0109u) { // NVMAP_IOC_PARAM
                if (out_addr != 0 && out_sz >= 12) {
                    uint32_t h = 0, ptype = 0, rval = 0;
                    std::memcpy(&h, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&ptype, fastmem_base_ + out_addr + 4, 4);
                    auto hit = nv_nvmap_handles_.find(h);
                    if (hit != nv_nvmap_handles_.end()) {
                        switch (ptype) {
                        case 1u: rval = hit->second.orig_size; break;
                        case 2u: rval = hit->second.align; break;
                        case 3u: rval = static_cast<uint32_t>(-22); break;
                        case 4u: rval = hit->second.allocated ? 0x40000000u : 0u; break;
                        case 5u: rval = hit->second.kind; break;
                        default: rval = 0u; break;
                        }
                    } else {
                        nv_err = 0xBu; // BadValue
                    }
                    std::memcpy(fastmem_base_ + out_addr + 8, &rval, 4);
                }
            } else if (io_code == 0x0103u || io_code == 0x010Eu) { // NVMAP_IOC_FROM_ID / GET_ID
                if (out_addr != 0 && out_sz >= 8) {
                    uint32_t id_or_h = 0;
                    std::memcpy(&id_or_h, fastmem_base_ + out_addr + (io_code == 0x0103u ? 0 : 4), 4);
                    std::memcpy(fastmem_base_ + out_addr + (io_code == 0x0103u ? 4 : 0), &id_or_h, 4);
                }
            } else if (io_code == 0x001Bu && dev_kind == NvDevKind::Ctrl) { // NvOsGetConfigU32
                nv_err = 0x30006u; // ConfigVarNotFound
            } else if ((io_code == 0x001Du || io_code == 0x001Eu) && dev_kind == NvDevKind::Ctrl) { // EventWait
                if (out_addr != 0 && out_sz >= 16) {
                    uint32_t sp_id = 0, thresh = 0, timeout_us = 0;
                    std::memcpy(&sp_id, fastmem_base_ + out_addr + 0, 4);
                    std::memcpy(&thresh, fastmem_base_ + out_addr + 4, 4);
                    std::memcpy(&timeout_us, fastmem_base_ + out_addr + 8, 4);
                    if (sp_id >= kMaxSyncpoints) {
                        nv_err = 0x4u; // NvResult::BadParameter
                    } else {
                        uint32_t cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                        if (thresh != 0u && static_cast<int32_t>(cur_v - thresh) < 0) {
                            if (timeout_us == 0u) {
                                // Non-blocking poll: trigger non-blocking slot fence poll (never stall on in-flight GPU work).
                                if (IsGpuSyncpt(sp_id) &&
                                    thresh <= __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE)) {
                                    syncpt1_poll_req_.store(true, std::memory_order_release);
                                    pthread_mutex_lock(&gpu_mtx_);
                                    pthread_cond_signal(&gpu_cv_);
                                    pthread_mutex_unlock(&gpu_mtx_);
                                }
                                nv_err = 0x5u; // NvResult::Timeout
                            } else if (sp_id == kVi2ReleaseSyncpt) {
                                vi2_rel_wait_seen_.store(true, std::memory_order_release);
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint32_t issued = vi2_rel_issued_.load(std::memory_order_acquire);
                                if (thresh <= issued) {
                                    pthread_mutex_lock(&vsync_mtx_);
                                    while (!gpu_stop_ && !vsync_stop_.load(std::memory_order_acquire)) {
                                        cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                        if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                        pthread_cond_wait(&vsync_cv_, &vsync_mtx_);
                                    }
                                    pthread_mutex_unlock(&vsync_mtx_);
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else if (IsGpuSyncpt(sp_id)) {
                                const bool submitted =
                                    thresh <= __atomic_load_n(&submitted_gpu_syncpt_[sp_id], __ATOMIC_ACQUIRE);
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint64_t t_spg0 = platform::NowNs();
                                const bool infinite = submitted && (timeout_us == 0xFFFFFFFFu);
                                const uint64_t wait_us = submitted ? static_cast<uint64_t>(timeout_us)
                                                                   : std::min<uint64_t>(timeout_us, 50000u);
                                uint64_t deadline_ns = infinite ? 0ull : (t_spg0 + wait_us * 1000ull);
                                const uint64_t compile_cap_ns = t_spg0 + 60'000'000'000ull;
                                uint64_t seen_compile_epoch =
                                    sched::g_deadline_budget.blocking_compile_epoch.load(std::memory_order_acquire);
                                pthread_mutex_lock(&gpu_mtx_);
                                ++active_syncpt1_waiters_;
                                pthread_cond_signal(&gpu_cv_);
                                while (!gpu_stop_ &&
                                       static_cast<int32_t>((cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE)) - thresh) < 0) {
                                    if (infinite) {
                                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                                    } else {
                                        const uint64_t now = platform::NowNs();
                                        if (now >= deadline_ns) {
                                            uint64_t ext_ns = 0ull;
                                            if (submitted && timeout_us > 0u && now < compile_cap_ns) {
                                                ext_ns = sched::g_deadline_budget.ComputeCompileWaitExtensionNs(
                                                    wait_us * 1000ull, now, seen_compile_epoch);
                                            }
                                            if (ext_ns > 0ull) {
                                                const uint64_t capped = std::min<uint64_t>(compile_cap_ns, now + ext_ns);
                                                if (capped > now) {
                                                    deadline_ns = capped;
                                                } else {
                                                    break;
                                                }
                                            } else {
                                                break;
                                            }
                                        }
                                        struct timespec ts {};
                                        clock_gettime(CLOCK_REALTIME, &ts);
                                        const uint64_t rem = std::min<uint64_t>(deadline_ns - now, 50'000'000ull);
                                        ts.tv_sec += static_cast<time_t>(rem / 1'000'000'000ull);
                                        ts.tv_nsec += static_cast<long>(rem % 1'000'000'000ull);
                                        if (ts.tv_nsec >= 1'000'000'000l) { ts.tv_sec += 1; ts.tv_nsec -= 1'000'000'000l; }
                                        pthread_cond_timedwait(&gpu_done_cv_, &gpu_mtx_, &ts);
                                    }
                                }
                                if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                                pthread_mutex_unlock(&gpu_mtx_);
                                acc_guest_sp_wait_ns_.fetch_add(platform::NowNs() - t_spg0, std::memory_order_relaxed);
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else if (sp_id >= 30u && sp_id < 46u) {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const bool infinite = (timeout_us == 0xFFFFFFFFu);
                                const uint64_t deadline_ns = infinite ? 0ull
                                    : (platform::NowNs() + static_cast<uint64_t>(timeout_us) * 1000ull);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                while (!gpu_stop_ &&
                                       static_cast<int32_t>((cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE)) - thresh) < 0) {
                                    if (infinite) {
                                        pthread_cond_wait(&host1x_sp_cv_, &host1x_sp_mtx_);
                                    } else {
                                        const uint64_t now = platform::NowNs();
                                        if (now >= deadline_ns) break;
                                        struct timespec ts {};
                                        clock_gettime(CLOCK_REALTIME, &ts);
                                        const uint64_t rem = std::min<uint64_t>(deadline_ns - now, 250'000'000ull);
                                        ts.tv_sec += static_cast<time_t>(rem / 1'000'000'000ull);
                                        ts.tv_nsec += static_cast<long>(rem % 1'000'000'000ull);
                                        if (ts.tv_nsec >= 1'000'000'000l) { ts.tv_sec += 1; ts.tv_nsec -= 1'000'000'000l; }
                                        pthread_cond_timedwait(&host1x_sp_cv_, &host1x_sp_mtx_, &ts);
                                    }
                                }
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            } else {
                                pthread_mutex_unlock(&ipc_mtx_);
                                const uint64_t deadline = platform::NowNs() +
                                                          std::min<uint64_t>(timeout_us, 50000u) * 1000ull;
                                while (!gpu_stop_) {
                                    cur_v = __atomic_load_n(&syncpoints_[sp_id], __ATOMIC_ACQUIRE);
                                    if (static_cast<int32_t>(cur_v - thresh) >= 0) break;
                                    if (platform::NowNs() >= deadline) break;
                                    sched_yield();
                                }
                                pthread_mutex_lock(&ipc_mtx_);
                                if (static_cast<int32_t>(cur_v - thresh) < 0) nv_err = 0x5u; // NvResult::Timeout
                            }
                        }
                        std::memcpy(fastmem_base_ + out_addr + 12, &cur_v, 4);
                    }
                }
            } else if (dev_kind == NvDevKind::NvDec || dev_kind == NvDevKind::Vic) {
                uint32_t ch_syncpt = (dev_kind == NvDevKind::NvDec) ? 30u : 31u;
                auto spit = nv_fd_host1x_sp_.find(fd);
                if (spit != nv_fd_host1x_sp_.end()) ch_syncpt = spit->second;
                if (io_code == 0x4801u) { // SetNVMAPfd
                    // Accepted.
                } else if (io_code == 0x0002u) { // GetSyncpoint
                    if (out_addr != 0 && out_sz >= 8) {
                        std::memcpy(fastmem_base_ + out_addr + 4, &ch_syncpt, 4);
                    }
                } else if (io_code == 0x0003u) { // GetWaitbase
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t wb = 0u;
                        std::memcpy(fastmem_base_ + out_addr + 4, &wb, 4);
                    }
                } else if (io_code == 0x0007u) { // SetSubmitTimeout
                    // Accepted.
                } else if (io_code == 0x0023u) { // GetClkRate
                    if (out_addr != 0 && out_sz >= 8) {
                        const uint32_t clk[2] = {614400000u, 0u};
                        std::memcpy(fastmem_base_ + out_addr, clk, 8);
                    }
                } else if (io_code == 0x0009u) { // MapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            uint64_t cpu_va = 0;
                            uint64_t sz = 0x1000u;
                            auto hit = nv_nvmap_handles_.find(mh);
                            if (hit != nv_nvmap_handles_.end()) {
                                cpu_va = hit->second.cpu_addr;
                                if (hit->second.size > sz) sz = hit->second.size;
                            }
                            const uint32_t pin_addr = host1x_video_.MapBuffer(mh, cpu_va, sz);
                            std::memcpy(fastmem_base_ + eoff + 4u, &pin_addr, 4);
                        }
                    }
                } else if (io_code == 0x000Au) { // UnmapBuffer
                    if (out_addr != 0 && out_sz >= 12) {
                        uint32_t num_entries = 0;
                        std::memcpy(&num_entries, fastmem_base_ + out_addr, 4);
                        const uint32_t max_entries = static_cast<uint32_t>((out_sz - 12u) / 8u);
                        if (num_entries > max_entries) num_entries = max_entries;
                        for (uint32_t ei = 0; ei < num_entries; ++ei) {
                            const uint64_t eoff = out_addr + 12u + static_cast<uint64_t>(ei) * 8u;
                            uint32_t mh = 0;
                            std::memcpy(&mh, fastmem_base_ + eoff, 4);
                            host1x_video_.UnmapBuffer(mh);
                        }
                        std::memset(fastmem_base_ + out_addr, 0, static_cast<size_t>(out_sz));
                    }
                } else if (io_code == 0x0001u) { // Submit
                    if (out_addr != 0 && out_sz >= 16) {
                        uint32_t hdr[4]{};
                        std::memcpy(hdr, fastmem_base_ + out_addr, 16);
                        const uint64_t cmd_n = hdr[0];
                        const uint64_t reloc_n = hdr[1];
                        const uint64_t syncpt_n = hdr[2];
                        const uint64_t fence_n = hdr[3];
                        const uint64_t syncpt_off = 16ull + cmd_n * 12ull + reloc_n * 16ull + reloc_n * 4ull;
                        const uint64_t fence_off = syncpt_off + syncpt_n * 20ull;
                        const auto chit = nv_fd_host1x_ch_.find(fd);
                        const bool have_ch = (chit != nv_fd_host1x_ch_.end() && chit->second != 0u);
                        bool pushed_any_cmd = false;
                        if (have_ch && cmd_n > 0ull) {
                            for (uint64_t ci = 0; ci < cmd_n; ++ci) {
                                const uint64_t coff = 16ull + ci * 12ull;
                                if (coff + 12ull > out_sz) break;
                                uint32_t cb_mem_id = 0, cb_off = 0, cb_words = 0;
                                std::memcpy(&cb_mem_id, fastmem_base_ + out_addr + coff + 0ull, 4);
                                std::memcpy(&cb_off,    fastmem_base_ + out_addr + coff + 4ull, 4);
                                std::memcpy(&cb_words,  fastmem_base_ + out_addr + coff + 8ull, 4);
                                if (cb_words == 0u || cb_words > 262144u) continue;
                                auto hit = nv_nvmap_handles_.find(cb_mem_id);
                                if (hit == nv_nvmap_handles_.end() || hit->second.cpu_addr == 0ull) continue;
                                const uint64_t need_bytes = static_cast<uint64_t>(cb_off) +
                                                            static_cast<uint64_t>(cb_words) * 4ull;
                                if (need_bytes > hit->second.size) continue;
                                host1x_video_.Submit(
                                    chit->second,
                                    reinterpret_cast<const uint32_t*>(fastmem_base_ + hit->second.cpu_addr + cb_off),
                                    static_cast<size_t>(cb_words));
                                pushed_any_cmd = true;
                            }
                        }
                        for (uint64_t si = 0; si < syncpt_n; ++si) {
                            const uint64_t soff = syncpt_off + si * 20ull;
                            if (soff + 8ull > out_sz) break;
                            uint32_t sp_id = 0, incrs = 0;
                            std::memcpy(&sp_id, fastmem_base_ + out_addr + soff, 4);
                            std::memcpy(&incrs, fastmem_base_ + out_addr + soff + 4ull, 4);
                            const uint32_t slot_sp = sp_id % kMaxSyncpoints;
                            const uint32_t thresh = __atomic_add_fetch(&host1x_submitted_syncpt_[slot_sp], incrs, __ATOMIC_RELEASE);
                            if (!pushed_any_cmd && incrs > 0u) {
                                const uint32_t new_val = __atomic_add_fetch(&syncpoints_[slot_sp], incrs, __ATOMIC_RELEASE);
                                MirrorSyncptValue(slot_sp, new_val);
                                pthread_mutex_lock(&host1x_sp_mtx_);
                                pthread_cond_broadcast(&host1x_sp_cv_);
                                pthread_mutex_unlock(&host1x_sp_mtx_);
                            }
                            if (si < fence_n && fence_off + (si + 1ull) * 4ull <= out_sz) {
                                std::memcpy(fastmem_base_ + out_addr + fence_off + si * 4ull, &thresh, 4);
                            }
                        }
                    }
                }
            }
            if (out_addr != 0 && out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_addr, static_cast<size_t>(out_sz));
            if (inl_out_addr != 0 && inl_out_sz > 0) cpu::MarkGuestDirtyPages(ActiveDirtyPages(), inl_out_addr, static_cast<size_t>(inl_out_sz));
            const uint32_t out[2] = {nv_err, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 2) { // Close(fd)
            auto h1x_it = nv_fd_host1x_ch_.find(args[0]);
            if (h1x_it != nv_fd_host1x_ch_.end()) {
                host1x_video_.CloseChannel(h1x_it->second);
                nv_fd_host1x_ch_.erase(h1x_it);
            }
            nv_fd_host1x_sp_.erase(args[0]);
            nv_fd_kind_.erase(args[0]);
            nv_as_state_.erase(args[0]);
            nv_ch_user_data_.erase(args[0]);
            nv_ch_syncpt_.erase(args[0]);
            for (auto qit = nv_query_events_.begin(); qit != nv_query_events_.end(); ) {
                if ((qit->first >> 32) == args[0]) qit = nv_query_events_.erase(qit);
                else ++qit;
            }
            static uint32_t s_nv_close_logs = 0u;
            if (++s_nv_close_logs <= 32u) {
                platform::Log("nvdrv: Close(fd=%u)", args[0]);
            }
            const uint32_t out[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1) {
            const uint64_t pb_va = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
            const uint32_t words = args[2];
            if (stage1_ && pb_va != 0 && words > 0 && words <= 1024 * 1024) {
                if (!frame_open_) {
                    stage1_->BeginFrame();
                    frame_open_ = true;
                }
                stage1_->ProcessPushbuffer(reinterpret_cast<const uint32_t*>(fastmem_base_ + pb_va), words);
                ++gpfifo_submits_;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 10) { // NvMapCreate(size: u32) -> handle
            const uint32_t sz = args[0];
            for (auto& m : nvmaps_) {
                if (m.handle == 0) {
                    m.handle = next_nvmap_handle_++;
                    m.size = sz;
                    m.guest_va = 0;
                    m.gpu_iova = 0;
                    const uint32_t out[2] = {m.handle, 0};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 11) { // NvMapAlloc(handle: u32, guest_va: u64) -> gpu_iova: u64
            const uint32_t h = args[0];
            const uint64_t gva = static_cast<uint64_t>(args[1]) | (static_cast<uint64_t>(args[2]) << 32);
            for (auto& m : nvmaps_) {
                if (m.handle == h) {
                    m.guest_va = gva;
                    m.gpu_iova = next_gpu_iova_;
                    next_gpu_iova_ += (static_cast<uint64_t>(m.size) + 0xFFFFull) & ~0xFFFFull;
                    const uint32_t out[2] = {static_cast<uint32_t>(m.gpu_iova & 0xFFFFFFFFu),
                                             static_cast<uint32_t>(m.gpu_iova >> 32)};
                    WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                    return kResultSuccess;
                }
            }
            WriteCmifResponse(tls, kResultInvalidHandle, 0, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 20) { // NvHostCtrl SyncptWait(id: u32, thresh: u32) -> val
            const uint32_t id = args[0] % kMaxSyncpoints;
            const uint32_t thresh = args[1];
            if (IsGpuSyncpt(id) && thresh <= __atomic_load_n(&submitted_gpu_syncpt_[id], __ATOMIC_ACQUIRE)) {
                uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                if (cur < thresh) {
                    pthread_mutex_unlock(&ipc_mtx_);
                    const uint64_t t_spg0 = platform::NowNs();
                    pthread_mutex_lock(&gpu_mtx_);
                    ++active_syncpt1_waiters_;
                    pthread_cond_signal(&gpu_cv_);
                    while (!gpu_stop_ && (cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE)) < thresh) {
                        pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                    }
                    if (active_syncpt1_waiters_ > 0u) --active_syncpt1_waiters_;
                    pthread_mutex_unlock(&gpu_mtx_);
                    acc_guest_sp_wait_ns_.fetch_add(platform::NowNs() - t_spg0, std::memory_order_relaxed);
                    pthread_mutex_lock(&ipc_mtx_);
                }
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            if (IsGpuSyncpt(id)) {
                // Never advance GPU syncpoints past submitted_gpu_syncpt_[id].
                const uint32_t cur = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
                const uint32_t out[2] = {cur, 0};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
                return kResultSuccess;
            }
            const uint32_t prev = __atomic_load_n(&syncpoints_[id], __ATOMIC_ACQUIRE);
            const uint32_t val = (prev < thresh) ? thresh : prev;
            if (prev < thresh) __atomic_store_n(&syncpoints_[id], thresh, __ATOMIC_RELEASE);
            const uint32_t out[2] = {val, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2);
            return kResultSuccess;
        }
        if (cmd_id == 2) {
            bool ok = false;
            if (stage1_ && recorder_ && frame_open_) {
                stage1_->EndFrame();
                frame_open_ = false;
                if (!stage1_->Passes().empty() && !stage1_->Draws().empty()) {
                    OnGuestPresent();
                    const auto t = recorder_->RenderFrameParallel(
                        stage1_->Passes(), stage1_->Draws(), 4, video_out_, /*present_wsi=*/true);
                    ok = t.ok;
                    last_gpu_rec_ms_ = t.cpu_record_ms;
                    last_gpu_busy_ms_ = t.gpu_busy_ms;
                }
            }
            WriteCmifResponse(tls, ok ? kResultSuccess : kResultNotFound, 0, nullptr, 0);
            return kResultSuccess;
        }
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
