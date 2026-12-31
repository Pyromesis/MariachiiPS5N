// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_video.h"
#include "gpu/tegra_swizzle.h"
#include "kernel/ipc_hle.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unistd.h>

namespace mariachii::kernel {
using namespace ipc_internal;

void IpcHle::InitVdecEngine(VdecSession* sess) {
    if (!sess) return;
    sess->engine.SetTimeline(video_time_.get());
    sess->engine.Init(
        [](uint32_t img_id, video::VdecImageTarget* out, void* u) -> bool {
            const auto* s = static_cast<const VdecSession*>(u);
            const auto* self = s->owner;
            if (!out) return false;
            pthread_mutex_lock(&self->vdec_img_mtx_);
            uint32_t mem_id = 0;
            uint64_t offset = 0;
            uint32_t pref[16]{};
            bool gpu_read = false;
            bool found = false;
            for (size_t i = self->decoder_imgs_.size(); i > 0; --i) {
                if (self->decoder_imgs_[i - 1u].id == img_id) {
                    const auto& img = self->decoder_imgs_[i - 1u];
                    mem_id = img.mem_id;
                    offset = img.offset;
                    std::memcpy(pref, img.pref, sizeof(pref));
                    gpu_read = img.gpu_read;
                    found = true;
                    break;
                }
            }
            uint64_t mem_addr = 0;
            bool is_gpu_va = false;
            if (found) {
                for (size_t i = self->native_mems_.size(); i > 0; --i) {
                    if (self->native_mems_[i - 1u].id == mem_id) {
                        mem_addr = self->native_mems_[i - 1u].addr;
                        is_gpu_va = self->native_mems_[i - 1u].is_gpu_va;
                        break;
                    }
                }
            }
            pthread_mutex_unlock(&self->vdec_img_mtx_);
            if (!found || mem_addr == 0) return false;
            const auto l = CalcDecoderImageLayout(pref);
            out->image_id = img_id;
            out->addr = mem_addr + offset;
            out->gpu_inval_va = out->addr;
            out->width = l.width;
            out->height = l.height;
            out->pitch = l.pitch;
            out->chroma_offset = l.chroma_offset;
            out->size = l.size;
            out->is_nv12 = l.is_nv12;
            out->is_bgra = l.is_bgra;
            out->gpu_read = gpu_read;
            out->is_gpu_va = is_gpu_va;
            return true;
        },
        [](uint64_t guest_addr, bool is_gpu_va, const uint8_t* src, size_t len, void* u) {
            const auto* s = static_cast<const VdecSession*>(u);
            const auto* self = s->owner;
            if (!self->fastmem_base_ || !src || len == 0 || guest_addr == 0) return;
            struct ScopedWriteMtx {
                pthread_mutex_t* m;
                explicit ScopedWriteMtx(pthread_mutex_t* mu) : m(mu) { pthread_mutex_lock(m); }
                ~ScopedWriteMtx() { pthread_mutex_unlock(m); }
            } write_lk(const_cast<pthread_mutex_t*>(&self->vdec_write_mtx_));
            // Both nx2:gsv 114 (BindNativeMemory) and 423 (BindNativeGpuMemory) pass a guest process
            // CPU address; write directly to fastmem unless the address lies above fastmem (GPU-only).
            if ((!is_gpu_va || guest_addr < memory::kFastmemSize) &&
                guest_addr >= 0x100000ull && guest_addr + len < memory::kFastmemSize) {
                std::memcpy(self->fastmem_base_ + guest_addr, src, len);
                cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), guest_addr, len);
                return;
            }
            const uint64_t mapped0 = self->TranslateGpuVaLockFree(guest_addr);
            if (mapped0 >= 0x100000ull && mapped0 < 0x3F80000000ull) {
                size_t done = 0;
                while (done < len) {
                    const uint64_t gva = guest_addr + done;
                    const uint64_t cva = self->TranslateGpuVaLockFree(gva);
                    if (cva < 0x100000ull || cva >= 0x3F80000000ull) break;
                    const size_t page_rem = 0x10000u - static_cast<size_t>(gva & 0xFFFFu);
                    const size_t chunk = (len - done < page_rem) ? (len - done) : page_rem;
                    std::memcpy(self->fastmem_base_ + cva, src + done, chunk);
                    cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), cva, chunk);
                    done += chunk;
                }
            }
        },
        [](uint32_t completed_sp, bool signal_input_ready, void* u) {
            auto* s = static_cast<VdecSession*>(u);
            auto* self = s->owner;
            const uint32_t sp = s->syncpt;
            __atomic_store_n(&self->syncpoints_[sp], completed_sp, __ATOMIC_RELEASE);
            self->MirrorSyncptValue(sp, completed_sp);
            self->vdec_total_completed_.fetch_add(1u, std::memory_order_relaxed);
            uint32_t wake_evs[32]{};
            uint32_t wake_cnt = 0u;
            pthread_mutex_lock(&self->vdec_wait_mtx_);
            for (uint32_t wi = 0u; wi < 32u; ++wi) {
                if (s->waiters[wi].active && completed_sp >= s->waiters[wi].val) {
                    const uint32_t wev = s->waiters[wi].ev
                                             ? s->waiters[wi].ev
                                             : self->nx2_syncpt_events_[wi];
                    s->waiters[wi].active = false;
                    s->waiters[wi].val = 0u;
                    s->waiters[wi].ev = 0u;
                    if (wev != 0u) wake_evs[wake_cnt++] = wev;
                }
            }
            pthread_mutex_unlock(&self->vdec_wait_mtx_);
            if (self->signal_event_fn_) {
                for (uint32_t wi = 0u; wi < wake_cnt; ++wi) {
                    self->signal_event_fn_(self->signal_event_ctx_, wake_evs[wi]);
                }
                if (signal_input_ready) {
                    pthread_mutex_lock(&s->ready_mtx);
                    const uint32_t vev = s->event_handle.load(std::memory_order_acquire);
                    if (s->ready_running && vev != 0u) {
                        self->signal_event_fn_(self->signal_event_ctx_, vev);
                    }
                    pthread_mutex_unlock(&s->ready_mtx);
                }
            }
        },
        sess);
    sess->engine.SetWaitFenceFn([](uint32_t sp, uint32_t val, void* u) {
        const auto* s = static_cast<const VdecSession*>(u);
        const auto* self = s->owner;
        if (!self || sp >= kMaxSyncpoints) return false;
        // This is just a wait slice. The decoder keeps the release pending
        // until its counter actually advances, including across a menu pause.
        const uint64_t deadline = platform::NowNs() + 10'000'000ull;
        while (!self->gpu_stop_.load(std::memory_order_acquire)) {
            const uint32_t cur = __atomic_load_n(&self->syncpoints_[sp], __ATOMIC_ACQUIRE);
            if (static_cast<int32_t>(cur - val) >= 0) return true;
            if (platform::NowNs() >= deadline) break;
            usleep(1000);
        }
        return false;
    });
    sess->engine.SetPitchFrameFn([](uint32_t img_id, bool wrote_pitch, void* u) {
        const auto* s = static_cast<const VdecSession*>(u);
        auto* self = s->owner;
        if (!self) return;
        bool need_relayout = false;
        uint64_t rel_addr = 0;
        bool rel_is_gpu = false;
        uint32_t pref[16]{};
        pthread_mutex_lock(&self->vdec_img_mtx_);
        for (size_t i = self->decoder_imgs_.size(); i > 0; --i) {
            auto& img = self->decoder_imgs_[i - 1u];
            if (img.id == img_id) {
                if (wrote_pitch && img.gpu_read) {
                    need_relayout = true;
                    img.pitch_frame = false;
                    std::memcpy(pref, img.pref, sizeof(pref));
                    for (size_t m = self->native_mems_.size(); m > 0; --m) {
                        if (self->native_mems_[m - 1u].id == img.mem_id) {
                            rel_addr = self->native_mems_[m - 1u].addr + img.offset;
                            rel_is_gpu = self->native_mems_[m - 1u].is_gpu_va;
                            break;
                        }
                    }
                } else {
                    img.pitch_frame = wrote_pitch;
                }
                break;
            }
        }
        pthread_mutex_unlock(&self->vdec_img_mtx_);
        if (need_relayout && rel_addr != 0 && self->fastmem_base_ != nullptr) {
            const auto l = CalcDecoderImageLayout(pref);
            const uint64_t cpu_va = (!rel_is_gpu || rel_addr < memory::kFastmemSize)
                                        ? rel_addr
                                        : self->TranslateGpuVaLockFree(rel_addr);
            if (!l.is_nv12 && l.size > 0 && l.size <= 32ull * 1024 * 1024 && l.pitch >= 4 &&
                cpu_va >= 0x100000ull && cpu_va + l.size < memory::kFastmemSize) {
                std::vector<uint8_t> lin(static_cast<size_t>(l.size));
                std::memcpy(lin.data(), self->fastmem_base_ + cpu_va, lin.size());
                if (l.is_bgra) {
                    for (size_t k = 0; k + 3 < lin.size(); k += 4) std::swap(lin[k], lin[k + 2]);
                }
                std::vector<uint8_t> tiled(lin.size(), 0);
                gpu::SwizzleBlockLinear(tiled.data(), lin.data(),
                                        static_cast<uint32_t>(l.pitch / 4u), l.height, 4u, 16u);
                std::memcpy(self->fastmem_base_ + cpu_va, tiled.data(), tiled.size());
                cpu::MarkGuestDirtyPages(self->ActiveDirtyPages(), cpu_va, tiled.size());
            }
        }
    });
}


std::shared_ptr<IpcHle::VdecSession> IpcHle::GetOrCreateVdecSession(uint32_t session_handle) {
    pthread_mutex_lock(&vdec_sessions_mtx_);
    auto it = vdec_sessions_.find(session_handle);
    if (it != vdec_sessions_.end()) {
        auto s = it->second;
        pthread_mutex_unlock(&vdec_sessions_mtx_);
        return s;
    }
    uint32_t used_mask = 0u;
    for (const auto& kv : vdec_sessions_) {
        if (kv.second && kv.second->syncpt >= kVdecSyncptBase &&
            kv.second->syncpt < kVdecSyncptBase + kVdecSyncptCount) {
            used_mask |= (1u << (kv.second->syncpt - kVdecSyncptBase));
        }
    }
    uint32_t chosen = kVdecSyncptBase + (vdec_next_syncpt_rr_++ % kVdecSyncptCount);
    for (uint32_t i = 0; i < kVdecSyncptCount; ++i) {
        if ((used_mask & (1u << i)) == 0u) {
            chosen = kVdecSyncptBase + i;
            break;
        }
    }
    auto s = std::make_shared<VdecSession>();
    s->owner = this;
    s->syncpt = chosen;
    InitVdecEngine(s.get());
    vdec_sessions_[session_handle] = s;
    pthread_mutex_unlock(&vdec_sessions_mtx_);
    return s;
}


uint64_t IpcHle::HandleNx2VideoRequest(uint32_t session_handle, uint32_t slot,
                                       uint32_t* tls, uint32_t msg_type, uint32_t tipc_cmd,
                                       const uint32_t* args) {
        const uint32_t num_ss = (tls[0] >> 16) & 0xFu;
        const uint32_t num_sb = (tls[0] >> 20) & 0xFu;
        uint32_t tipc_desc_w = 2u;
        if ((tls[1] >> 31) & 1u) {
            const uint32_t sh = tls[tipc_desc_w++];
            if (sh & 1u) tipc_desc_w += 2u;
            tipc_desc_w += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
        }
        auto tipc_buf_a0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_sb == 0u) return false;
            const uint32_t ai = tipc_desc_w + num_ss * 2u;
            const uint32_t w0 = tls[ai];
            const uint32_t w1 = tls[ai + 1u];
            const uint32_t w2 = tls[ai + 2u];
            *out_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };
        auto tipc_buf_x0 = [&](uint64_t* out_addr, uint64_t* out_sz) -> bool {
            if (num_ss == 0u) return false;
            const uint32_t w0 = tls[tipc_desc_w];
            const uint32_t w1 = tls[tipc_desc_w + 1u];
            *out_sz = (w0 >> 16) & 0xFFFFu;
            *out_addr = static_cast<uint64_t>(w1) |
                        (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                        (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
            return (*out_addr != 0 && *out_sz > 0);
        };
            if (tipc_cmd != 109 && tipc_cmd != 213 && tipc_cmd != 311 && tipc_cmd != 314 && tipc_cmd != 400) {
                platform::Log("ipc: [TIPC] svc=%s(0x%x) cmd=%u args=[0x%x 0x%x 0x%x 0x%x]",
                              handle_name_[slot], session_handle, tipc_cmd,
                              args[0], args[1], args[2], args[3]);
            }
            if (tipc_cmd == 1 && std::strcmp(handle_name_[slot], "nx2:vdecsvc") != 0) { // CreateVideoDecoderService -> copy handle to sub-session
                const uint32_t h = AllocHandle(ServiceKind::Nx2Video);
                uint32_t sp = kVdecSyncptBase;
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:vdecsvc", 12);
                    auto sess = GetOrCreateVdecSession(h);
                    sp = sess->syncpt;
                    pthread_mutex_lock(&sess->ready_mtx);
                    sess->ready_running = false;
                    const uint32_t old_ev = sess->event_handle.load(std::memory_order_acquire);
                    if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
                    pthread_mutex_unlock(&sess->ready_mtx);
                    pthread_mutex_lock(&vdec_wait_mtx_);
                    std::fill(std::begin(sess->waiters), std::end(sess->waiters), VdecSession::VdecWaiter{});
                    pthread_mutex_unlock(&vdec_wait_mtx_);
                    const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                    sess->engine.ResetSession(cur_sp);
                }
                platform::Log("ipc: [TIPC] %s cmd=1 CreateVideoDecoderService -> 0x%x (syncpt=%u)", handle_name_[slot], h, sp);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, h);
                return kResultSuccess;
            }
            auto sess = GetOrCreateVdecSession(session_handle);
            const uint32_t sp = sess->syncpt;
            if (tipc_cmd == 3) { // GetEvent -> submission-ready event copy handle
                pthread_mutex_lock(&sess->ready_mtx);
                uint32_t ev = sess->event_handle.load(std::memory_order_acquire);
                if (ev == 0u) {
                    ev = next_event_handle_++;
                    sess->event_handle.store(ev, std::memory_order_release);
                }
                if (sess->ready_running && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, ev);
                }
                pthread_mutex_unlock(&sess->ready_mtx);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0, ev);
                return kResultSuccess;
            }
            if (tipc_cmd == 6) { // Start
                pthread_mutex_lock(&sess->ready_mtx);
                sess->ready_running = true;
                pthread_mutex_unlock(&sess->ready_mtx);
                sess->engine.Start();
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 101) { // Configure(A/X: codec MIME, raw H.264 Annex-B SPS/PPS, or ISO-14496-15 avcC)
                char codec[64]{};
                std::vector<uint8_t> annexb_cfg;
                const uint8_t* cfg_ptr = nullptr;
                size_t cfg_sz = 0;
                uint64_t baddr = 0, bsz = 0;
                if ((tipc_buf_a0(&baddr, &bsz) || tipc_buf_x0(&baddr, &bsz)) &&
                    fastmem_base_ != nullptr && baddr >= 0x100000ull && baddr < 0x3F80000000ull && bsz <= 65536ull) {
                    const uint8_t* raw_b = fastmem_base_ + baddr;
                    const size_t raw_n = static_cast<size_t>(bsz);
                    // 1) Scan for known ASCII MIME strings anywhere in the buffer (never treat binary as MIME).
                    static const char* kMimes[] = {"video/av01", "video/av1", "video/vp9", "video/vp8", "video/avc", "video/hevc"};
                    const char* raw = reinterpret_cast<const char*>(raw_b);
                    for (const char* m : kMimes) {
                        const size_t ml = std::strlen(m);
                        for (size_t k = 0; k + ml <= raw_n; ++k) {
                            if (std::memcmp(raw + k, m, ml) == 0) {
                                std::memcpy(codec, m, ml + 1u);
                                break;
                            }
                        }
                        if (codec[0] != '\0') break;
                    }
                    // 2) Detect raw H.264 Annex-B SPS/PPS parameter sets
                    if (codec[0] == '\0') {
                        const bool sc3 = (raw_n >= 4u && raw_b[0] == 0 && raw_b[1] == 0 && raw_b[2] == 1 &&
                                          (raw_b[3] & 0x80u) == 0 && (raw_b[3] & 0x1Fu) >= 1u && (raw_b[3] & 0x1Fu) <= 23u);
                        const bool sc4 = (raw_n >= 5u && raw_b[0] == 0 && raw_b[1] == 0 && raw_b[2] == 0 && raw_b[3] == 1 &&
                                          (raw_b[4] & 0x80u) == 0 && (raw_b[4] & 0x1Fu) >= 1u && (raw_b[4] & 0x1Fu) <= 23u);
                        if (sc3 || sc4) {
                            std::strcpy(codec, "video/avc");
                            cfg_ptr = raw_b;
                            cfg_sz = raw_n;
                        }
                    }
                    // 3) Detect ISO-14496-15 binary H.264 avcC extradata (version=1, reserved bits 0xFC/0xE0)
                    if (codec[0] == '\0' && raw_n >= 7u && raw_b[0] == 0x01u && (raw_b[4] & 0xFCu) == 0xFCu) {
                        size_t off = 5u;
                        const uint32_t num_sps = raw_b[off++] & 0x1Fu;
                        bool avcc_ok = (num_sps > 0u);
                        for (uint32_t si = 0u; si < num_sps && avcc_ok; ++si) {
                            if (off + 2u > raw_n) { avcc_ok = false; break; }
                            const uint32_t nlen = (static_cast<uint32_t>(raw_b[off]) << 8) | raw_b[off + 1u];
                            off += 2u;
                            if (nlen == 0u || off + nlen > raw_n) { avcc_ok = false; break; }
                            annexb_cfg.insert(annexb_cfg.end(), {0u, 0u, 0u, 1u});
                            annexb_cfg.insert(annexb_cfg.end(), raw_b + off, raw_b + off + nlen);
                            off += nlen;
                        }
                        if (avcc_ok && off < raw_n) {
                            const uint32_t num_pps = raw_b[off++];
                            for (uint32_t pi = 0u; pi < num_pps && avcc_ok; ++pi) {
                                if (off + 2u > raw_n) { avcc_ok = false; break; }
                                const uint32_t nlen = (static_cast<uint32_t>(raw_b[off]) << 8) | raw_b[off + 1u];
                                off += 2u;
                                if (nlen == 0u || off + nlen > raw_n) { avcc_ok = false; break; }
                                annexb_cfg.insert(annexb_cfg.end(), {0u, 0u, 0u, 1u});
                                annexb_cfg.insert(annexb_cfg.end(), raw_b + off, raw_b + off + nlen);
                                off += nlen;
                            }
                        }
                        if (avcc_ok && !annexb_cfg.empty()) {
                            std::strcpy(codec, "video/avc");
                            cfg_ptr = annexb_cfg.data();
                            cfg_sz = annexb_cfg.size();
                        }
                    }
                    // 4) Accept other validated printable ASCII MIME strings (e.g. "video/...")
                    if (codec[0] == '\0' && raw_n > 0u && raw_b[0] >= 0x20u && raw_b[0] < 0x7Fu) {
                        size_t n = 0u;
                        bool all_ascii = true;
                        while (n < raw_n && n < 63u && raw_b[n] != 0u) {
                            if (raw_b[n] < 0x20u || raw_b[n] >= 0x7Fu) { all_ascii = false; break; }
                            ++n;
                        }
                        if (all_ascii && n >= 3u) {
                            std::memcpy(codec, raw_b, n);
                            codec[n] = '\0';
                        }
                    }
                }
                bool was_running = false;
                pthread_mutex_lock(&sess->ready_mtx);
                was_running = sess->ready_running;
                if (!was_running) {
                    const uint32_t old_ev = sess->event_handle.load(std::memory_order_acquire);
                    if (old_ev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, old_ev);
                }
                pthread_mutex_unlock(&sess->ready_mtx);
                if (!was_running) {
                    pthread_mutex_lock(&vdec_wait_mtx_);
                    std::fill(std::begin(sess->waiters), std::end(sess->waiters), VdecSession::VdecWaiter{});
                    pthread_mutex_unlock(&vdec_wait_mtx_);
                }
                const uint32_t cur_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_ACQUIRE);
                sess->engine.Configure(codec, args[0], args[1], cur_sp, cfg_ptr, cfg_sz);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 311 || tipc_cmd == 314) { // RegisterBuffer / ReleaseBuffer -> NativeSyncHandle
                const uint32_t img_id = args[0];
                {
                    bool in_decoder = false;
                    bool in_native = false;
                    pthread_mutex_lock(&vdec_img_mtx_);
                    for (const auto& img : decoder_imgs_) {
                        if (img.id == img_id) { in_decoder = true; break; }
                    }
                    if (!in_decoder) {
                        for (const auto& img : native_imgs_) {
                            if (img.id == img_id) { in_native = true; break; }
                        }
                    }
                    pthread_mutex_unlock(&vdec_img_mtx_);
                    if (in_native) {
                        WriteTipcResponse(tls, msg_type, 0x1c226fu, 0, nullptr, 0);
                        return kResultSuccess;
                    }
                }
                const bool is_rel = (tipc_cmd == 314);
                const uint32_t rel_sp = is_rel ? ~args[2] : 0u;
                const uint32_t rel_val = is_rel ? args[4] : 0u;
                const uint32_t val = sess->engine.RegisterOrReleaseBuffer(
                    img_id, is_rel, present_count_, is_rel && rel_sp != UINT32_MAX, rel_sp, rel_val);
                static uint32_t s_vbuf_logs = 0;
                if (s_vbuf_logs < 8u) {
                    ++s_vbuf_logs;
                    platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u img=%u -> syncpt=%u val=%u (cur=%u)",
                                  session_handle, tipc_cmd, img_id, sp, val, sess->engine.CompletedSyncpt());
                }
                const uint32_t out[4] = {~sp, 0u, val, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 4);
                return kResultSuccess;
            }
            if (tipc_cmd == 212) { // UnregisterBuffer
                sess->engine.UnregisterBuffer(args[0]);
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            if (tipc_cmd == 109 || tipc_cmd == 400) { // SubmitInput / SubmitInputWithInfo
                const uint64_t pts = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const bool eos = (args[2] & 0xFFu) != 0;
                uint64_t baddr = 0, bsz = 0;
                const uint8_t* pkt_ptr = nullptr;
                size_t pkt_sz = 0;
                if (tipc_buf_a0(&baddr, &bsz) && fastmem_base_ != nullptr &&
                    baddr >= 0x100000ull && baddr < 0x3F80000000ull && bsz <= 0x4000000ull) {
                    pkt_ptr = fastmem_base_ + baddr;
                    pkt_sz = static_cast<size_t>(bsz);
                }
                uint64_t sub_id = 0;
                if (!sess->engine.SubmitInput(pkt_ptr, pkt_sz, pts, eos, &sub_id)) {
                    // Input queue full: return ResultDecoderBusy (0x1c266f) so client waits on ready event.
                    WriteTipcResponse(tls, msg_type, 0x1c266fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                if (sub_id <= 4u || eos) {
                    platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u submit #%llu bytes=%zu pts=%llu eos=%u syncpt=%u/%u",
                                  session_handle, tipc_cmd, static_cast<unsigned long long>(sub_id), pkt_sz,
                                  static_cast<unsigned long long>(pts), eos ? 1u : 0u,
                                  sess->engine.CompletedSyncpt(), sess->engine.HandedSyncpt());
                }
                const uint32_t out[2] = {static_cast<uint32_t>(sub_id), static_cast<uint32_t>(sub_id >> 32)};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 2);
                return kResultSuccess;
            }
            if (tipc_cmd == 213) { // GetOutputInfo -> 16 words or 0x1c286f if empty
                video::VdecOutputInfo o{};
                if (!sess->engine.GetOutputInfo(&o, present_count_)) {
                    WriteTipcResponse(tls, msg_type, 0x1c286fu, 0, nullptr, 0);
                    return kResultSuccess;
                }
                const uint64_t pts_ns = o.pts_us * 1000ull;
                const uint32_t out[16] = {
                    o.image, o.width, o.height, o.width, o.height, 0u,
                    static_cast<uint32_t>(pts_ns), static_cast<uint32_t>(pts_ns >> 32),
                    o.end ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                WriteTipcResponse(tls, msg_type, 0, 0, out, 16);
                return kResultSuccess;
            }
            if (tipc_cmd == 8 || tipc_cmd == 207 || tipc_cmd == 115) { // Flush / Stop / Finalize
                if (tipc_cmd == 8) {
                    sess->engine.Flush();
                } else {
                    // Stop (207) and Finalize (115) must disarm & clear the submission-ready event
                    // before returning so guest teardown never wakes ClearSystemEvent on a destroyed event.
                    pthread_mutex_lock(&sess->ready_mtx);
                    sess->ready_running = false;
                    const uint32_t vev = sess->event_handle.load(std::memory_order_acquire);
                    if (vev != 0u && clear_event_fn_) clear_event_fn_(signal_event_ctx_, vev);
                    pthread_mutex_unlock(&sess->ready_mtx);
                    if (tipc_cmd == 207) {
                        sess->engine.Stop();
                    } else {
                        sess->engine.Finalize();
                    }
                }
                platform::Log("ipc: [TIPC] nx2:vdec(0x%x) cmd=%u (%s) decoded=%llu syncpt=%u/%u",
                              session_handle, tipc_cmd,
                              tipc_cmd == 8 ? "Flush" : (tipc_cmd == 207 ? "Stop" : "Finalize"),
                              static_cast<unsigned long long>(sess->engine.DecodedFrames()),
                              sess->engine.CompletedSyncpt(), sess->engine.HandedSyncpt());
                WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
                return kResultSuccess;
            }
            // Initialize (200/201/202/210) or any other command -> OK
            WriteTipcResponse(tls, msg_type, 0, 0, nullptr, 0);
            return kResultSuccess;
}

} // namespace mariachii::kernel
