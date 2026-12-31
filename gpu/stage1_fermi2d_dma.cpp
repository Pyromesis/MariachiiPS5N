// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/frame_limits.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <sys/mman.h>


namespace mariachii::gpu {


void Stage1FrontEnd::WriteFermi2dDmaMethod(uint32_t method, uint32_t value, uint32_t subchannel) {
    // FERMI_TWOD_A (0x902D on subchannel 3): full 2D subrect/scaled blitter (Switch 2 VT tiles, mipmaps, font/UI atlases!)
    if (subchannel < 8u && ((subch_class_[subchannel] & 0xFFu) == 0x2Du || (subchannel == 3u && subch_class_[3] == 0u))) {
        Ensure2dOwner();
        if (method < 0x258u) {
            fermi2d_regs_[method] = value;
        }
        if (method == 0x237u && gpu_va_fn_ != nullptr) { // pixels_from_memory.src_y0 high word -> Blit()
            wfi_pending_ = false;
            auto rt_fmt_bpp = [](uint32_t fmt) -> uint32_t {
                if (fmt >= 0xC0u && fmt <= 0xC5u) return 16u;
                if (fmt >= 0xC6u && fmt <= 0xCEu) return 8u;
                if ((fmt >= 0xCFu && fmt <= 0xE7u) || fmt == 0xF9u || fmt == 0xFAu) return 4u;
                if ((fmt >= 0xE8u && fmt <= 0xF2u) || fmt == 0xF8u) return 2u;
                if (fmt >= 0xF3u && fmt <= 0xF7u) return 1u;
                return 0u;
            };
            const uint32_t dst_fmt = fermi2d_regs_[0x80u];
            const bool dst_linear = (fermi2d_regs_[0x81u] != 0u);
            const uint32_t dst_bh = 1u << ((fermi2d_regs_[0x82u] >> 4) & 0xFu);
            const uint32_t dst_bd = 1u << std::min((fermi2d_regs_[0x82u] >> 8) & 0xFu, 4u);
            const uint32_t dst_depth = fermi2d_regs_[0x83u] > 0u ? fermi2d_regs_[0x83u] : 1u;
            const uint32_t dst_layer = fermi2d_regs_[0x84u];
            const uint32_t dst_pitch = fermi2d_regs_[0x85u];
            const uint32_t dst_w = fermi2d_regs_[0x86u];
            const uint32_t dst_h = fermi2d_regs_[0x87u];
            const uint64_t dst_addr = (static_cast<uint64_t>(fermi2d_regs_[0x88u]) << 32) | fermi2d_regs_[0x89u];

            const uint32_t src_fmt = fermi2d_regs_[0x8Cu];
            const bool src_linear = (fermi2d_regs_[0x8Du] != 0u);
            const uint32_t src_bh = 1u << ((fermi2d_regs_[0x8Eu] >> 4) & 0xFu);
            const uint32_t src_bd = 1u << std::min((fermi2d_regs_[0x8Eu] >> 8) & 0xFu, 4u);
            const uint32_t src_depth = fermi2d_regs_[0x8Fu] > 0u ? fermi2d_regs_[0x8Fu] : 1u;
            const uint32_t src_layer = fermi2d_regs_[0x90u];
            const uint32_t src_pitch = fermi2d_regs_[0x91u];
            const uint32_t src_w = fermi2d_regs_[0x92u];
            const uint32_t src_h = fermi2d_regs_[0x93u];
            const uint64_t src_addr = (static_cast<uint64_t>(fermi2d_regs_[0x94u]) << 32) | fermi2d_regs_[0x95u];

            const uint32_t bpp = rt_fmt_bpp(src_fmt);
            const uint32_t dst_bpp = rt_fmt_bpp(dst_fmt);
            const uint32_t eff_src_w = (src_linear && bpp > 0u) ? (src_pitch / bpp) : src_w;
            const uint32_t eff_dst_w = (dst_linear && dst_bpp > 0u) ? (dst_pitch / dst_bpp) : dst_w;
            if (eff_src_w == 0u || src_h == 0u || eff_dst_w == 0u || dst_h == 0u) {
                return;
            }
            const uint32_t sample_mode = fermi2d_regs_[0x223u];
            const int32_t dx0 = static_cast<int32_t>(fermi2d_regs_[0x22Cu]);
            const int32_t dy0 = static_cast<int32_t>(fermi2d_regs_[0x22Du]);
            const int32_t dw = static_cast<int32_t>(fermi2d_regs_[0x22Eu]);
            const int32_t dh = static_cast<int32_t>(fermi2d_regs_[0x22Fu]);
            const int64_t du_dx = static_cast<int64_t>(static_cast<uint64_t>(fermi2d_regs_[0x230u]) |
                                                       (static_cast<uint64_t>(fermi2d_regs_[0x231u]) << 32));
            const int64_t dv_dy = static_cast<int64_t>(static_cast<uint64_t>(fermi2d_regs_[0x232u]) |
                                                       (static_cast<uint64_t>(fermi2d_regs_[0x233u]) << 32));
            int64_t sx0_fx = static_cast<int64_t>(static_cast<uint64_t>(fermi2d_regs_[0x234u]) |
                                                  (static_cast<uint64_t>(fermi2d_regs_[0x235u]) << 32));
            int64_t sy0_fx = static_cast<int64_t>(static_cast<uint64_t>(fermi2d_regs_[0x236u]) |
                                                  (static_cast<uint64_t>(fermi2d_regs_[0x237u]) << 32));
            if ((sample_mode & 1u) != 0u) { // Origin::Corner
                sx0_fx -= (du_dx >> 33) << 32;
                sy0_fx -= (dv_dy >> 33) << 32;
            }
            const int32_t sx0 = static_cast<int32_t>(sx0_fx >> 32);
            const int32_t sy0 = static_cast<int32_t>(sy0_fx >> 32);
            const int32_t sx1 = static_cast<int32_t>((sx0_fx + du_dx * dw) >> 32);
            const int32_t sy1 = static_cast<int32_t>((sy0_fx + dv_dy * dh) >> 32);
            const int32_t sw = sx1 - sx0;
            const int32_t sh = sy1 - sy0;

            if (src_addr >= 0x100000ull && dst_addr >= 0x100000ull &&
                src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0 &&
                sw > 0 && sh > 0 && dw > 0 && dh > 0 &&
                sx0 >= 0 && sy0 >= 0 && dx0 >= 0 && dy0 >= 0 &&
                src_w <= 16384u && src_h <= 16384u && dst_w <= 16384u && dst_h <= 16384u &&
                gpu_copies_.size() < 8192u) {
                GpuCopyPacket gp{};
                gp.before_pass_index = CurrentBeforePassIndex();
                gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                gp.kind = GpuCopyKind::Fermi2DBlit;
                gp.src_rt_fmt = static_cast<uint8_t>(src_fmt & 0xFFu);
                gp.dst_rt_fmt = static_cast<uint8_t>(dst_fmt & 0xFFu);
                gp.filter_linear = ((sample_mode >> 4) & 1u) != 0 ? 1u : 0u;
                gp.dst_linear = dst_linear ? 1u : 0u;
                gp.dst_pitch = dst_pitch;
                gp.src_layer = static_cast<uint16_t>(fermi2d_regs_[0x90u] & 0xFFFFu);
                gp.dst_layer = static_cast<uint16_t>(fermi2d_regs_[0x84u] & 0xFFFFu);
                gp.src_va = src_addr;
                gp.dst_va = dst_addr;
                uint8_t src_msx = 0u, src_msy = 0u, dst_msx = 0u, dst_msy = 0u;
                if (!src_linear) LookupMsaaSurface(src_addr, src_msx, src_msy);
                if (!dst_linear) LookupMsaaSurface(dst_addr, dst_msx, dst_msy);
                gp.src_w = (src_msx | src_msy) ? ((src_w >> src_msx) > 0u ? (src_w >> src_msx) : 1u) : src_w;
                gp.src_h = (src_msx | src_msy) ? ((src_h >> src_msy) > 0u ? (src_h >> src_msy) : 1u) : src_h;
                gp.dst_w = (dst_msx | dst_msy) ? ((dst_w >> dst_msx) > 0u ? (dst_w >> dst_msx) : 1u) : dst_w;
                gp.dst_h = (dst_msx | dst_msy) ? ((dst_h >> dst_msy) > 0u ? (dst_h >> dst_msy) : 1u) : dst_h;
                gp.sx0 = sx0 >> src_msx;
                gp.sy0 = sy0 >> src_msy;
                gp.sx1 = sx1 >> src_msx;
                gp.sy1 = sy1 >> src_msy;
                if (gp.sx1 <= gp.sx0) gp.sx1 = gp.sx0 + 1;
                if (gp.sy1 <= gp.sy0) gp.sy1 = gp.sy0 + 1;
                gp.dx0 = dx0 >> dst_msx;
                gp.dy0 = dy0 >> dst_msy;
                gp.dx1 = (dx0 + dw) >> dst_msx;
                gp.dy1 = (dy0 + dh) >> dst_msy;
                if (gp.dx1 <= gp.dx0) gp.dx1 = gp.dx0 + 1;
                if (gp.dy1 <= gp.dy0) gp.dy1 = gp.dy0 + 1;
                gp.bpp = bpp > 0 ? bpp : 4u;
                gpu_copies_.push_back(gp);
                if (gp.dst_linear != 0u) channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                ForcePassBoundary();
            }

            // A source rendered this frame (or a recent submit) lives on the GPU, not in guest RAM: the recorder's GPU
            // copy (and its readback for linear destinations) is the only correct path, a software blit would write stale bytes.
            const bool src_on_gpu = IsRecentOrPassRt(src_addr);
            if (!src_on_gpu && bpp > 0 && bpp == dst_bpp && src_addr >= 0x100000ull && dst_addr >= 0x100000ull &&
                src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0 &&
                sw > 0 && sh > 0 && dw > 0 && dh > 0 &&
                sx0 >= 0 && sy0 >= 0 && dx0 >= 0 && dy0 >= 0 &&
                static_cast<uint32_t>(sx0 + sw) <= src_w && static_cast<uint32_t>(sy0 + sh) <= src_h &&
                static_cast<uint32_t>(dx0 + dw) <= dst_w && static_cast<uint32_t>(dy0 + dh) <= dst_h &&
                src_w <= 16384u && src_h <= 16384u && dst_w <= 16384u && dst_h <= 16384u) {
                auto read_guest = [&](uint64_t gva, uint8_t* out, size_t len) {
                    size_t done = 0;
                    if (gpu_va_span_fn_ != nullptr) {
                        while (done < len) {
                            uint64_t contig = 0;
                            const uint8_t* p = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                            if (!p || contig == 0) break;
                            const size_t chunk = (len - done < contig) ? (len - done) : static_cast<size_t>(contig);
                            std::memcpy(out + done, p, chunk);
                            done += chunk;
                        }
                        return;
                    }
                    while (done < len) {
                        const uint64_t cur = gva + done;
                        const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                        const size_t chunk = (len - done < rem) ? (len - done) : rem;
                        const uint8_t* p = gpu_va_fn_(cur, gpu_va_user_);
                        if (!p) break;
                        std::memcpy(out + done, p, chunk);
                        done += chunk;
                    }
                };
                const uint32_t eff_sp = src_pitch >= src_w * bpp ? src_pitch : src_w * bpp;
                const uint32_t eff_dp = dst_pitch >= dst_w * bpp ? dst_pitch : dst_w * bpp;
                const bool src_3d_bd = !src_linear && src_bd > 1u;
                const bool dst_3d_bd = !dst_linear && dst_bd > 1u;
                uint32_t eff_sbh = src_bh > 0 ? src_bh : 1u;
                if (!src_3d_bd) {
                    while (eff_sbh > 1u && src_h <= (eff_sbh >> 1) * 8u) eff_sbh >>= 1;
                }
                uint32_t eff_dbh = dst_bh > 0 ? dst_bh : 1u;
                if (!dst_3d_bd) {
                    while (eff_dbh > 1u && dst_h <= (eff_dbh >> 1) * 8u) eff_dbh >>= 1;
                }
                const size_t src_bytes = src_linear ? (static_cast<size_t>(eff_sp) * src_h)
                                       : src_3d_bd  ? BlockLinearSize3D(src_w, src_h, src_depth, bpp, eff_sbh, src_bd)
                                                    : BlockLinearSize(src_w, src_h, bpp, eff_sbh);
                const size_t dst_bytes = dst_linear ? (static_cast<size_t>(eff_dp) * dst_h)
                                       : dst_3d_bd  ? BlockLinearSize3D(dst_w, dst_h, dst_depth, bpp, eff_dbh, dst_bd)
                                                    : BlockLinearSize(dst_w, dst_h, bpp, eff_dbh);
                const uint64_t src_layer_va =
                    (!src_linear && !src_3d_bd && src_depth > 1u && src_layer > 0u && src_layer < src_depth)
                        ? (src_addr + static_cast<uint64_t>(src_layer) * src_bytes)
                        : src_addr;
                const uint64_t dst_layer_va =
                    (!dst_linear && !dst_3d_bd && dst_depth > 1u && dst_layer > 0u && dst_layer < dst_depth)
                        ? (dst_addr + static_cast<uint64_t>(dst_layer) * dst_bytes)
                        : dst_addr;
                const bool layer_oob =
                    (src_3d_bd && src_layer >= src_depth) ||
                    (dst_3d_bd && dst_layer >= dst_depth);
                const size_t lin_src_pitch = static_cast<size_t>(sw) * bpp;
                const size_t lin_dst_pitch = static_cast<size_t>(dw) * bpp;
                const size_t lin_src_sz = lin_src_pitch * static_cast<size_t>(sh);
                const size_t lin_dst_sz = lin_dst_pitch * static_cast<size_t>(dh);
                auto is_bgra_fmt = [](uint32_t fmt) -> bool {
                    return fmt == 0xCFu || fmt == 0xD0u || fmt == 0xE6u || fmt == 0xE7u;
                };
                auto is_rgba_fmt = [](uint32_t fmt) -> bool {
                    return fmt == 0xD5u || fmt == 0xD6u || fmt == 0xF9u || fmt == 0xFAu;
                };
                const bool swap_rb = (bpp == 4u) &&
                    ((is_bgra_fmt(src_fmt) && is_rgba_fmt(dst_fmt)) ||
                     (is_rgba_fmt(src_fmt) && is_bgra_fmt(dst_fmt)));
                auto swap_rb_copy = [](uint8_t* dst, const uint8_t* src, size_t nbytes) {
                    size_t i = 0;
#ifdef __AVX2__
                    const __m256i shuf = _mm256_setr_epi8(
                        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
                    for (; i + 32u <= nbytes; i += 32u) {
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_shuffle_epi8(v, shuf));
                    }
#endif
                    for (; i + 4u <= nbytes; i += 4u) {
                        const uint8_t r = src[i + 0u];
                        const uint8_t g = src[i + 1u];
                        const uint8_t b = src[i + 2u];
                        const uint8_t a = src[i + 3u];
                        dst[i + 0u] = b;
                        dst[i + 1u] = g;
                        dst[i + 2u] = r;
                        dst[i + 3u] = a;
                    }
                };
                constexpr size_t kMaxSwCopyBytes = 32ull * 1024 * 1024;
                constexpr size_t kMaxSwVolBytes = 256ull * 1024 * 1024;
                const bool full_bl_same_dims =
                    !src_linear && !dst_linear && !src_3d_bd && !dst_3d_bd &&
                    src_w == dst_w && src_h == dst_h &&
                    sx0 == 0 && sy0 == 0 && dx0 == 0 && dy0 == 0 &&
                    static_cast<uint32_t>(sw) == src_w && static_cast<uint32_t>(sh) == src_h &&
                    static_cast<uint32_t>(dw) == dst_w && static_cast<uint32_t>(dh) == dst_h;
                if (layer_oob) {
                    // Out-of-bounds 3D slice index: never read or write past the volume end.
                } else if (full_bl_same_dims && eff_sbh == eff_dbh &&
                    src_bytes > 0 && src_bytes == dst_bytes && src_bytes <= kMaxSwCopyBytes) {
                    // Identical full-surface block-linear blit: copy/swap raw swizzled bytes directly!
                    size_t done = 0;
                    while (done < src_bytes) {
                        size_t chunk = 0;
                        const uint8_t* sp = nullptr;
                        if (gpu_va_span_fn_ != nullptr) {
                            uint64_t span = 0;
                            sp = gpu_va_span_fn_(src_layer_va + done, &span, gpu_va_span_user_);
                            if (!sp || span == 0) break;
                            chunk = (src_bytes - done < span) ? (src_bytes - done) : static_cast<size_t>(span);
                        } else {
                            const uint64_t cur = src_layer_va + done;
                            const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                            chunk = (src_bytes - done < rem) ? (src_bytes - done) : rem;
                            sp = gpu_va_fn_(cur, gpu_va_user_);
                            if (!sp) break;
                        }
                        if (!swap_rb) {
                            WriteGuestBytes(dst_layer_va + done, sp, chunk);
                            done += chunk;
                        } else {
                            WriteSwappedGuestBytes(dst_layer_va + done, sp, chunk);
                            done += chunk;
                        }
                    }
                    InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                    ClearSwNativeOrderWritesRange(dst_layer_va, dst_bytes);
                    if (dma_tex_invalidations_.size() < 4096u) {
                        dma_tex_invalidations_.push_back({dst_layer_va, dst_bytes});
                    }
                    ++fermi2d_blits_executed_;
                } else if (full_bl_same_dims && eff_sbh != eff_dbh &&
                           src_bytes > 0 && dst_bytes > 0 &&
                           src_bytes <= kMaxSwCopyBytes && dst_bytes <= kMaxSwCopyBytes) {
                    // Full-surface block-linear -> block-linear with different block_height:
                    // copy/swap whole 512-byte GOBs directly without unswizzling/reswizzling!
                    ScopedDmaScratch s_src, s_dst;
                    if (s_src.Acquire(dma_scratch_src_, src_bytes) &&
                        s_dst.Acquire(dma_scratch_dst_, dst_bytes)) {
                        read_guest(src_layer_va, s_src.ptr, src_bytes);
                        const uint32_t gobs_x = (src_w * bpp + 63u) / 64u;
                        const uint32_t gobs_y = (src_h + 7u) / 8u;
                        const size_t src_bstride = static_cast<size_t>(eff_sbh) * 512u;
                        const size_t dst_bstride = static_cast<size_t>(eff_dbh) * 512u;
                        const size_t src_row_b = static_cast<size_t>(gobs_x) * src_bstride;
                        const size_t dst_row_b = static_cast<size_t>(gobs_x) * dst_bstride;
                        for (uint32_t gy = 0; gy < gobs_y; ++gy) {
                            const size_t s_yoff = static_cast<size_t>(gy / eff_sbh) * src_row_b +
                                                  static_cast<size_t>(gy % eff_sbh) * 512u;
                            const size_t d_yoff = static_cast<size_t>(gy / eff_dbh) * dst_row_b +
                                                  static_cast<size_t>(gy % eff_dbh) * 512u;
                            for (uint32_t gx = 0; gx < gobs_x; ++gx) {
                                const size_t soff = s_yoff + static_cast<size_t>(gx) * src_bstride;
                                const size_t doff = d_yoff + static_cast<size_t>(gx) * dst_bstride;
                                if (soff + 512u <= src_bytes && doff + 512u <= dst_bytes) {
                                    if (swap_rb) {
                                        swap_rb_copy(s_dst.ptr + doff, s_src.ptr + soff, 512u);
                                    } else {
                                        std::memcpy(s_dst.ptr + doff, s_src.ptr + soff, 512u);
                                    }
                                }
                            }
                        }
                        WriteGuestBytes(dst_layer_va, s_dst.ptr, dst_bytes);
                        NoteSwNativeOrderWrite(dst_layer_va, dst_bytes);
                        InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                        if (dma_tex_invalidations_.size() < 4096u) {
                            dma_tex_invalidations_.push_back({dst_layer_va, dst_bytes});
                        }
                        ++fermi2d_blits_executed_;
                    }
                } else if (src_bytes > 0 && src_bytes <= (src_3d_bd ? kMaxSwVolBytes : kMaxSwCopyBytes) &&
                    dst_bytes > 0 && dst_bytes <= (dst_3d_bd ? kMaxSwVolBytes : kMaxSwCopyBytes) &&
                    lin_src_sz <= kMaxSwCopyBytes && lin_dst_sz <= kMaxSwCopyBytes) {
                    struct GuestColIo {
                        Stage1FrontEnd* self;
                        uint64_t base_va;
                        size_t vol_bytes;
                        static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                            auto* io = static_cast<GuestColIo*>(user);
                            if (col_off + bytes > io->vol_bytes) {
                                std::memset(dst, 0, bytes);
                                return;
                            }
                            size_t done = 0;
                            if (io->self->gpu_va_span_fn_ != nullptr) {
                                while (done < bytes) {
                                    uint64_t contig = 0;
                                    const uint8_t* p = io->self->gpu_va_span_fn_(
                                        io->base_va + col_off + done, &contig, io->self->gpu_va_span_user_);
                                    if (!p || contig == 0) {
                                        std::memset(dst + done, 0, bytes - done);
                                        break;
                                    }
                                    const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                                    std::memcpy(dst + done, p, chunk);
                                    done += chunk;
                                }
                                return;
                            }
                            while (done < bytes) {
                                const uint64_t cur = io->base_va + col_off + done;
                                const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                if (!p) {
                                    std::memset(dst + done, 0, bytes - done);
                                    break;
                                }
                                std::memcpy(dst + done, p, chunk);
                                done += chunk;
                            }
                        }
                        static void Write(size_t col_off, const uint8_t* src, size_t bytes, void* user) {
                            auto* io = static_cast<GuestColIo*>(user);
                            if (col_off + bytes > io->vol_bytes) return;
                            io->self->WriteGuestBytes(io->base_va + col_off, src, bytes);
                        }
                    };
                    ScopedDmaScratch s_src, s_mid, s_lin, s_dst;
                    const bool need_scale = (sw != dw || sh != dh);
                    if ((src_3d_bd || s_src.Acquire(dma_scratch_src_, src_bytes)) &&
                        s_mid.Acquire(dma_scratch_mid_, lin_src_sz) &&
                        (!need_scale || s_lin.Acquire(dma_scratch_lin_, lin_dst_sz)) &&
                        (dst_linear || dst_3d_bd || s_dst.Acquire(dma_scratch_dst_, dst_bytes))) {
                        const bool f2d_maxwell_gob = IsMaxwellGob();
                        if (!src_3d_bd) {
                            read_guest(src_layer_va, s_src.ptr, src_bytes);
                        }
                        if (src_linear) {
                            for (int32_t y = 0; y < sh; ++y) {
                                const size_t so = static_cast<size_t>(sy0 + y) * eff_sp + static_cast<size_t>(sx0) * bpp;
                                if (so + lin_src_pitch <= src_bytes) {
                                    std::memcpy(s_mid.ptr + static_cast<size_t>(y) * lin_src_pitch,
                                                s_src.ptr + so, lin_src_pitch);
                                }
                            }
                        } else if (src_3d_bd) {
                            GuestColIo src_io{this, src_addr, src_bytes};
                            UnswizzleSubrect3DCols(s_mid.ptr, s_mid.len, static_cast<uint32_t>(lin_src_pitch),
                                                   src_w, src_h, src_depth, bpp,
                                                   static_cast<uint32_t>(sx0), static_cast<uint32_t>(sy0), src_layer,
                                                   static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                   eff_sbh, src_bd, GuestColIo::Read, &src_io, f2d_maxwell_gob);
                        } else {
                            UnswizzleSubrect(s_mid.ptr, s_mid.len, s_src.ptr, src_bytes,
                                             bpp, src_w, src_h, static_cast<uint32_t>(sx0), static_cast<uint32_t>(sy0),
                                             static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), eff_sbh,
                                             static_cast<uint32_t>(lin_src_pitch), f2d_maxwell_gob);
                        }
                        uint8_t* write_lin = s_mid.ptr;
                        size_t write_lin_sz = s_mid.len;
                        if (need_scale) {
                            for (int32_t y = 0; y < dh; ++y) {
                                const int32_t sy = (y * sh) / dh;
                                for (int32_t x = 0; x < dw; ++x) {
                                    const int32_t sx = (x * sw) / dw;
                                    std::memcpy(s_lin.ptr + static_cast<size_t>(y) * lin_dst_pitch + static_cast<size_t>(x) * bpp,
                                                s_mid.ptr + static_cast<size_t>(sy) * lin_src_pitch + static_cast<size_t>(sx) * bpp,
                                                bpp);
                                }
                            }
                            write_lin = s_lin.ptr;
                            write_lin_sz = s_lin.len;
                        }
                        if (swap_rb) {
                            swap_rb_copy(write_lin, write_lin, write_lin_sz);
                        }
                        if (dst_linear) {
                            for (int32_t y = 0; y < dh; ++y) {
                                const uint64_t gva = dst_addr + static_cast<uint64_t>(dy0 + y) * eff_dp + static_cast<uint64_t>(dx0) * bpp;
                                WriteGuestBytes(gva, write_lin + static_cast<size_t>(y) * lin_dst_pitch, lin_dst_pitch);
                            }
                            InvalidateGuestCbuf(dst_addr, dst_bytes);
                            if (dma_tex_invalidations_.size() < 4096u) {
                                dma_tex_invalidations_.push_back({dst_addr, dst_bytes});
                            }
                        } else if (dst_3d_bd) {
                            GuestColIo dst_io{this, dst_addr, dst_bytes};
                            size_t min_off = 0, max_end = 0;
                            SwizzleSubrect3DCols(dst_w, dst_h, dst_depth, bpp,
                                                 static_cast<uint32_t>(dx0), static_cast<uint32_t>(dy0), dst_layer,
                                                 static_cast<uint32_t>(dw), static_cast<uint32_t>(dh),
                                                 eff_dbh, dst_bd, write_lin, write_lin_sz,
                                                 static_cast<uint32_t>(lin_dst_pitch),
                                                 GuestColIo::Read, GuestColIo::Write, &dst_io,
                                                 f2d_maxwell_gob, &min_off, &max_end);
                            if (max_end > min_off) {
                                InvalidateGuestCbuf(dst_addr + min_off, max_end - min_off);
                                if (dma_tex_invalidations_.size() < 4096u) {
                                    dma_tex_invalidations_.push_back({dst_addr + min_off, max_end - min_off});
                                }
                            }
                        } else {
                            if (dx0 != 0 || dy0 != 0 || static_cast<uint32_t>(dw) < dst_w || static_cast<uint32_t>(dh) < dst_h) {
                                read_guest(dst_layer_va, s_dst.ptr, dst_bytes);
                            } else if (!s_dst.mapped) {
                                std::memset(s_dst.ptr, 0, dst_bytes);
                            }
                            SwizzleSubrect(s_dst.ptr, dst_bytes, write_lin, write_lin_sz,
                                           bpp, dst_w, dst_h, static_cast<uint32_t>(dx0), static_cast<uint32_t>(dy0),
                                           static_cast<uint32_t>(dw), static_cast<uint32_t>(dh), eff_dbh,
                                           static_cast<uint32_t>(lin_dst_pitch), f2d_maxwell_gob);
                            WriteGuestBytes(dst_layer_va, s_dst.ptr, dst_bytes);
                            // Track complete block-linear software Fermi2D blits as Switch 2 native-order
                            // so a hinted Maxwell-GOB TIC (tic[2] bit 24) does not scramble these bytes.
                            if (dx0 == 0 && dy0 == 0 && static_cast<uint32_t>(dw) >= dst_w &&
                                static_cast<uint32_t>(dh) >= dst_h && dst_bytes > 0u) {
                                NoteSwNativeOrderWrite(dst_layer_va, dst_bytes);
                            }
                            InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                            if (dma_tex_invalidations_.size() < 4096u) {
                                dma_tex_invalidations_.push_back({dst_layer_va, dst_bytes});
                            }
                        }
                        ++fermi2d_blits_executed_;
                    }
                }
            }
        }
        return;
    }
    // AMPERE_DMA_COPY_B / MAXWELL_DMA_COPY_A (in exact pushbuffer order!)
    if (subchannel < 8u && ((subch_class_[subchannel] & 0xFFu) == 0xB5u || (subchannel == 4u && subch_class_[4] == 0u))) {
        if (method == 0x90u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value & 0x1FFFFFFu) << 32);
        else if (method == 0x91u) dma_sem_addr_ = (dma_sem_addr_ & 0xFFFFFFFF00000000ull) | value;
        else if (method == 0x92u) dma_sem_payload_ = value;
        else if (method == 0x100u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
        else if (method == 0x101u) dma_src_addr_ = (dma_src_addr_ & 0xFFFFFFFF00000000ull) | value;
        else if (method == 0x102u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
        else if (method == 0x103u) dma_dst_addr_ = (dma_dst_addr_ & 0xFFFFFFFF00000000ull) | value;
        else if (method == 0x104u) dma_pitch_in_ = value;
        else if (method == 0x105u) dma_pitch_out_ = value;
        else if (method == 0x106u) dma_line_len_ = value;
        else if (method == 0x107u) dma_line_count_ = value;
        else if (method >= 0x1C0u && method <= 0x1C2u) dma_remap_[method - 0x1C0u] = value;
        else if (method >= 0x1C3u && method <= 0x1C8u) {
            dma_dst_params_[method - 0x1C3u] = value;
            if (method == 0x1C8u) {
                dma_dst_origin_x_ = value & 0xFFFFu;
                dma_dst_origin_y_ = (value >> 16) & 0xFFFFu;
            }
        } else if (method >= 0x1CAu && method <= 0x1CFu) {
            dma_src_params_[method - 0x1CAu] = value;
            if (method == 0x1CFu) {
                dma_src_origin_x_ = value & 0xFFFFu;
                dma_src_origin_y_ = (value >> 16) & 0xFFFFu;
            }
        } else if (method == 0x1D1u) { // NVC6B5_SET_SRC_ORIGIN_X
            dma_src_origin_x_ = value;
            dma_src_params_[5] = (dma_src_params_[5] & 0xFFFF0000u) | (value & 0xFFFFu);
        } else if (method == 0x1D2u) { // NVC6B5_SET_SRC_ORIGIN_Y
            dma_src_origin_y_ = value;
            dma_src_params_[5] = (dma_src_params_[5] & 0x0000FFFFu) | ((value & 0xFFFFu) << 16);
        } else if (method == 0x1D3u) { // NVC6B5_SET_DST_ORIGIN_X
            dma_dst_origin_x_ = value;
            dma_dst_params_[5] = (dma_dst_params_[5] & 0xFFFF0000u) | (value & 0xFFFFu);
        } else if (method == 0x1D4u) { // NVC6B5_SET_DST_ORIGIN_Y
            dma_dst_origin_y_ = value;
            dma_dst_params_[5] = (dma_dst_params_[5] & 0x0000FFFFu) | ((value & 0xFFFFu) << 16);
        }
        else if (method == 0xC0u) { // LaunchDMA
            const uint32_t xfer = value & 3u;
            const uint32_t sem_type = (value >> 3) & 3u;
            const bool src_pitch = ((value >> 7) & 1u) != 0;
            const bool dst_pitch = ((value >> 8) & 1u) != 0;
            const bool multi_line = ((value >> 9) & 1u) != 0;
            const bool remap = ((value >> 10) & 1u) != 0;
            auto read_guest = [&](uint64_t gva, uint8_t* dst, size_t len) -> size_t {
                size_t done = 0;
                if (gpu_va_span_fn_ != nullptr) {
                    while (done < len) {
                        uint64_t contig = 0;
                        const uint8_t* p = gpu_va_span_fn_(gva + done, &contig, gpu_va_span_user_);
                        if (!p || contig == 0) break;
                        const size_t chunk = (len - done < contig) ? (len - done) : static_cast<size_t>(contig);
                        std::memcpy(dst + done, p, chunk);
                        done += chunk;
                    }
                    return done;
                }
                while (done < len) {
                    const uint64_t cur = gva + done;
                    const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                    const size_t chunk = (len - done < rem) ? (len - done) : rem;
                    const uint8_t* p = gpu_va_fn_(cur, gpu_va_user_);
                    if (!p) break;
                    std::memcpy(dst + done, p, chunk);
                    done += chunk;
                }
                return done;
            };
            auto note_tex_inval = [&](uint64_t gva, uint64_t sz) {
                if (gva >= 0x100000ull && sz > 0 && dma_tex_invalidations_.size() < 16384u) {
                    dma_tex_invalidations_.push_back({gva, sz});
                }
            };
            if (xfer != 0u && dma_line_len_ > 0 && gpu_va_fn_ != nullptr) {
                wfi_pending_ = false;
                const uint32_t remap_dst_x = dma_remap_[2] & 7u;
                const uint32_t remap_comp_sz = ((dma_remap_[2] >> 16) & 3u) + 1u;
                const uint32_t remap_num_src = ((dma_remap_[2] >> 20) & 3u) + 1u;
                const uint32_t remap_num_dst = ((dma_remap_[2] >> 24) & 3u) + 1u;
                const uint32_t remap_src_bpp = remap_num_src * remap_comp_sz;
                const uint32_t remap_dst_bpp = remap_num_dst * remap_comp_sz;
                auto remap_copy_line = [&](uint64_t sbase, uint64_t dbase, uint32_t count) {
                    const uint32_t const_a = dma_remap_[0];
                    const uint32_t const_b = dma_remap_[1];
                    const uint32_t sel[4] = {
                        dma_remap_[2] & 7u,
                        (dma_remap_[2] >> 4) & 7u,
                        (dma_remap_[2] >> 8) & 7u,
                        (dma_remap_[2] >> 12) & 7u,
                    };
                    uint8_t sbuf[16]{};
                    uint8_t dbuf[16]{};
                    for (uint32_t px = 0u; px < count; ++px) {
                        const uint64_t sg = sbase + static_cast<uint64_t>(px) * remap_src_bpp;
                        const uint64_t dg = dbase + static_cast<uint64_t>(px) * remap_dst_bpp;
                        if (read_guest(sg, sbuf, remap_src_bpp) < remap_src_bpp) break;
                        bool any_no_write = false;
                        for (uint32_t c = 0u; c < remap_num_dst; ++c) {
                            if (sel[c] == 6u) {
                                any_no_write = true;
                                break;
                            }
                        }
                        if (any_no_write) {
                            (void)read_guest(dg, dbuf, remap_dst_bpp);
                        }
                        for (uint32_t c = 0u; c < remap_num_dst; ++c) {
                            const uint32_t sc = sel[c];
                            uint8_t* dp = dbuf + c * remap_comp_sz;
                            if (sc < remap_num_src) {
                                std::memcpy(dp, sbuf + sc * remap_comp_sz, remap_comp_sz);
                            } else if (sc == 4u) {
                                std::memcpy(dp, &const_a, remap_comp_sz);
                            } else if (sc == 5u) {
                                std::memcpy(dp, &const_b, remap_comp_sz);
                            }
                        }
                        WriteGuestBytes(dg, dbuf, remap_dst_bpp);
                    }
                };
                if (!multi_line && remap && remap_dst_x == 4u) {
                    // BufferClear (CONST_A)
                    const uint64_t total_bytes = static_cast<uint64_t>(dma_line_len_) * remap_comp_sz;
                    if (total_bytes > 0 && total_bytes <= 64ull * 1024 * 1024) {
                        const uint32_t val = dma_remap_[0];
                        bool queued_gpu_clear = false;
                        if (gpu_copies_.size() < 16384u) {
                            GpuCopyPacket gp{};
                            gp.before_pass_index = CurrentBeforePassIndex();
                            gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                            gp.kind = GpuCopyKind::DmaBufferClear;
                            gp.dst_va = dma_dst_addr_;
                            gp.copy_bytes = static_cast<uint32_t>(total_bytes);
                            gp.clear_value = (remap_comp_sz == 4u)
                                                 ? val
                                                 : ((remap_comp_sz == 2u)
                                                        ? ((val & 0xFFFFu) | ((val & 0xFFFFu) << 16))
                                                        : ((val & 0xFFu) * 0x01010101u));
                            gpu_copies_.push_back(gp);
                            queued_gpu_clear = true;
                            ForcePassBoundary();
                        }
                        // GPU-timeline CmdFillBuffer is authoritative for GPU-owned SSBOs:
                        // never mutate guest RAM out-of-order or falsely dirty-mark GPU-owned pages!
                        const bool skip_guest_wr =
                            queued_gpu_clear && IsInsideGpuWrittenSsbo(dma_dst_addr_, total_bytes);
                        if (!skip_guest_wr) {
                            FillGuestBytes(dma_dst_addr_, total_bytes, val, remap_comp_sz);
                        } else if (!gpu_copies_.empty()) {
                            gpu_copies_.back().skip_cpu_copy = 1u;
                            NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u),
                                                    dma_dst_addr_, total_bytes);
                        }
                        InvalidateGuestCbuf(dma_dst_addr_, total_bytes);
                        note_tex_inval(dma_dst_addr_, total_bytes);
                        ++dma_buf_clear_count_;
                        ++dma_copies_executed_;
                    }
                } else if (!multi_line && !remap && dma_line_len_ <= 64u * 1024u * 1024u) {
                    bool queued_gpu_copy = false;
                    if (dma_src_addr_ >= 0x100000ull && dma_dst_addr_ >= 0x100000ull && gpu_copies_.size() < 16384u) {
                        GpuCopyPacket gp{};
                        gp.before_pass_index = CurrentBeforePassIndex();
                        gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                        gp.kind = GpuCopyKind::DmaBufferCopy;
                        gp.src_va = dma_src_addr_;
                        gp.dst_va = dma_dst_addr_;
                        gp.copy_bytes = dma_line_len_;
                        gpu_copies_.push_back(gp);
                        if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                            channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                        }
                        queued_gpu_copy = true;
                        ForcePassBoundary();
                    }
                    MarkInlineCbuf(dma_dst_addr_, dma_line_len_);
                    // Skip guest RAM memcpy whenever src is a GPU-written SSBO: guest RAM at src is
                    // stale relative to ssbo_pool_, so copying src->dst on CPU would clobber dst (e.g.
                    // a fresh GPU->CPU readback buffer) while the authoritative GPU vkCmdCopyBuffer is
                    // queued. CPU staging -> GPU SSBO copies (src not GPU-written) still land in RAM.
                    const bool skip_guest_copy =
                        queued_gpu_copy &&
                        (IsRecentOrPassRt(dma_src_addr_) || IsInsideGpuWrittenSsbo(dma_src_addr_, dma_line_len_));

                    if (skip_guest_copy && queued_gpu_copy && !gpu_copies_.empty()) {
                        gpu_copies_.back().skip_cpu_copy = 1u;
                    }
                    if (!skip_guest_copy) {
                        PreSnapshotOverlappingVbRanges(dma_dst_addr_, dma_line_len_);
                    }
                    size_t done = skip_guest_copy ? dma_line_len_ : 0u;
                    if (!skip_guest_copy && gpu_va_span_fn_ != nullptr) {
                        while (done < dma_line_len_) {
                            uint64_t sc = 0, dc = 0;
                            const uint8_t* sp = gpu_va_span_fn_(dma_src_addr_ + done, &sc, gpu_va_span_user_);
                            uint8_t* dp = gpu_va_span_fn_(dma_dst_addr_ + done, &dc, gpu_va_span_user_);
                            if (!sp || !dp || sc == 0 || dc == 0) break;
                            size_t chunk = dma_line_len_ - done;
                            if (sc < chunk) chunk = static_cast<size_t>(sc);
                            if (dc < chunk) chunk = static_cast<size_t>(dc);
                            std::memcpy(dp, sp, chunk);
                            MarkDirtyHostPtr(dp, chunk);
                            done += chunk;
                        }
                    } else if (!skip_guest_copy) {
                        while (done < dma_line_len_) {
                            const uint64_t sg = dma_src_addr_ + done;
                            const uint64_t dg = dma_dst_addr_ + done;
                            const size_t sr = 0x1000u - static_cast<size_t>(sg & 0xFFFu);
                            const size_t dr = 0x1000u - static_cast<size_t>(dg & 0xFFFu);
                            size_t chunk = dma_line_len_ - done;
                            if (sr < chunk) chunk = sr;
                            if (dr < chunk) chunk = dr;
                            const uint8_t* sp = gpu_va_fn_(sg, gpu_va_user_);
                            uint8_t* dp = gpu_va_fn_(dg, gpu_va_user_);
                            if (!sp || !dp) break;
                            std::memcpy(dp, sp, chunk);
                            MarkDirtyHostPtr(dp, chunk);
                            done += chunk;
                        }
                    }
                    if (done > 0) {
                        InvalidateGuestCbuf(dma_dst_addr_, done);
                        note_tex_inval(dma_dst_addr_, done);
                        ClearSwNativeOrderWritesRange(dma_dst_addr_, done);
                        ++dma_copies_executed_;
                    }
                } else if (!multi_line && remap && remap_dst_x != 4u) {
                    const uint64_t src_bytes_r = static_cast<uint64_t>(dma_line_len_) * remap_src_bpp;
                    const uint64_t dst_bytes_r = static_cast<uint64_t>(dma_line_len_) * remap_dst_bpp;
                    if (src_bytes_r > 0ull && dst_bytes_r > 0ull &&
                        src_bytes_r <= 64ull * 1024u * 1024u && dst_bytes_r <= 64ull * 1024u * 1024u) {
                        const bool src_is_rt = IsRecentOrPassRt(dma_src_addr_);
                        bool queued_gpu_copy = false;
                        if (dma_src_addr_ >= 0x100000ull && dma_dst_addr_ >= 0x100000ull &&
                            gpu_copies_.size() < 16384u &&
                            (src_is_rt || MayTouchGpuWrittenSsbo(dma_src_addr_, src_bytes_r) ||
                             MayTouchGpuWrittenSsbo(dma_dst_addr_, dst_bytes_r) || dst_bytes_r <= 2ull * 1024u * 1024u)) {
                            GpuCopyPacket gp{};
                            gp.before_pass_index = CurrentBeforePassIndex();
                            gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                            gp.kind = GpuCopyKind::DmaBufferCopy;
                            gp.src_va = dma_src_addr_;
                            gp.dst_va = dma_dst_addr_;
                            gp.copy_bytes = static_cast<uint32_t>(src_bytes_r < dst_bytes_r ? src_bytes_r : dst_bytes_r);
                            gp.bpp = remap_dst_bpp;
                            gpu_copies_.push_back(gp);
                            if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                                channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                            }
                            queued_gpu_copy = true;
                            ForcePassBoundary();
                        }
                        const bool skip_guest_r =
                            queued_gpu_copy && (src_is_rt || IsInsideGpuWrittenSsbo(dma_src_addr_, src_bytes_r));
                        if (skip_guest_r && queued_gpu_copy && !gpu_copies_.empty()) {
                            gpu_copies_.back().skip_cpu_copy = 1u;
                        }
                        MarkInlineCbuf(dma_dst_addr_, dst_bytes_r);
                        if (!skip_guest_r) {
                            PreSnapshotOverlappingVbRanges(dma_dst_addr_, dst_bytes_r);
                            remap_copy_line(dma_src_addr_, dma_dst_addr_, dma_line_len_);
                        }
                        InvalidateGuestCbuf(dma_dst_addr_, dst_bytes_r);
                        note_tex_inval(dma_dst_addr_, dst_bytes_r);
                        ClearSwNativeOrderWritesRange(dma_dst_addr_, dst_bytes_r);
                        ++dma_copies_executed_;
                    }
                } else if (multi_line && src_pitch && dst_pitch && (!remap || remap_dst_x != 4u)) {
                    const uint32_t lines = dma_line_count_ > 0 ? dma_line_count_ : 1u;
                    const uint32_t src_px_bpp = remap ? remap_src_bpp : 1u;
                    const uint32_t dst_px_bpp = remap ? remap_dst_bpp : 1u;
                    const uint64_t line_src_bytes = static_cast<uint64_t>(dma_line_len_) * src_px_bpp;
                    const uint64_t line_dst_bytes = static_cast<uint64_t>(dma_line_len_) * dst_px_bpp;
                    if (line_src_bytes <= 16ull * 1024u * 1024u && line_dst_bytes <= 16ull * 1024u * 1024u && lines <= 16384u) {
                        const int32_t spitch_in = static_cast<int32_t>(dma_pitch_in_);
                        const int32_t spitch_out = static_cast<int32_t>(dma_pitch_out_);
                        const bool dst_pitch_neg = (spitch_out < 0);
                        const uint32_t abs_pin = (spitch_in < 0)
                            ? static_cast<uint32_t>(-static_cast<int64_t>(spitch_in))
                            : static_cast<uint32_t>(spitch_in);
                        const uint32_t abs_pout = dst_pitch_neg
                            ? static_cast<uint32_t>(-static_cast<int64_t>(spitch_out))
                            : static_cast<uint32_t>(spitch_out);
                        const uint64_t eff_pin = abs_pin > 0u ? abs_pin : line_src_bytes;
                        const uint64_t eff_pout = abs_pout > 0u ? abs_pout : line_dst_bytes;
                        const uint64_t ssz_pre = static_cast<uint64_t>(lines) * eff_pin;
                        const uint64_t dsz_pre = static_cast<uint64_t>(lines) * eff_pout;
                        const uint64_t sneg_span = (spitch_in < 0 && lines > 1u)
                            ? (static_cast<uint64_t>(lines - 1u) * abs_pin) : 0ull;
                        const uint64_t dneg_span = (dst_pitch_neg && lines > 1u)
                            ? (static_cast<uint64_t>(lines - 1u) * abs_pout) : 0ull;
                        const uint64_t sbase_lo = (sneg_span > 0ull && dma_src_addr_ >= sneg_span)
                            ? (dma_src_addr_ - sneg_span) : dma_src_addr_;
                        const uint64_t dbase_lo = (dneg_span > 0ull && dma_dst_addr_ >= dneg_span)
                            ? (dma_dst_addr_ - dneg_span) : dma_dst_addr_;
                        MarkInlineCbuf(dbase_lo, dsz_pre);
                        const bool src_is_rt = IsRecentOrPassRt(dma_src_addr_) || IsRecentOrPassRt(sbase_lo);
                        const bool want_gpu_copy =
                            dma_src_addr_ >= 0x100000ull && dma_dst_addr_ >= 0x100000ull &&
                            (src_is_rt ||
                             MayTouchGpuWrittenSsbo(dbase_lo, dsz_pre) ||
                             MayTouchGpuWrittenSsbo(sbase_lo, ssz_pre) ||
                             (static_cast<uint64_t>(lines) * line_dst_bytes <= 2ull * 1024u * 1024u));
                        bool queued_gpu_copy = false;
                        if (want_gpu_copy) {
                            const uint64_t copy_bytes_row = (line_src_bytes < line_dst_bytes) ? line_src_bytes : line_dst_bytes;
                            if (!dst_pitch_neg && spitch_in >= 0 &&
                                (lines == 1u || (eff_pin == line_src_bytes && eff_pout == line_dst_bytes &&
                                                 line_src_bytes == line_dst_bytes))) {
                                if (gpu_copies_.size() < 4096u) {
                                    GpuCopyPacket gp{};
                                    gp.before_pass_index = CurrentBeforePassIndex();
                                    gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                                    gp.kind = GpuCopyKind::DmaBufferCopy;
                                    gp.src_va = dma_src_addr_;
                                    gp.dst_va = dma_dst_addr_;
                                    gp.copy_bytes = static_cast<uint32_t>(copy_bytes_row * lines);
                                    gp.bpp = dst_px_bpp;
                                    gpu_copies_.push_back(gp);
                                    if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                                        channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                                    }
                                    queued_gpu_copy = true;
                                }
                            } else {
                                for (uint32_t ly = 0; ly < lines && gpu_copies_.size() < 4096u; ++ly) {
                                    const uint64_t srow = static_cast<uint64_t>(
                                        static_cast<int64_t>(dma_src_addr_) + static_cast<int64_t>(ly) * spitch_in);
                                    const uint64_t drow = static_cast<uint64_t>(
                                        static_cast<int64_t>(dma_dst_addr_) + static_cast<int64_t>(ly) * spitch_out);
                                    GpuCopyPacket gp{};
                                    gp.before_pass_index = CurrentBeforePassIndex();
                                    gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                                    gp.kind = GpuCopyKind::DmaBufferCopy;
                                    gp.dst_pitch = abs_pout;
                                    gp.dst_pitch_neg = dst_pitch_neg ? 1u : 0u;
                                    gp.src_va = srow;
                                    gp.dst_va = drow;
                                    gp.copy_bytes = static_cast<uint32_t>(copy_bytes_row);
                                    gp.bpp = dst_px_bpp;
                                    gpu_copies_.push_back(gp);
                                    if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                                        channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                                    }
                                    queued_gpu_copy = true;
                                }
                            }
                        }
                        if (queued_gpu_copy) ForcePassBoundary();
                        const bool skip_guest_ml =
                            queued_gpu_copy && (src_is_rt || IsInsideGpuWrittenSsbo(sbase_lo, ssz_pre));
                        if (skip_guest_ml && queued_gpu_copy) {
                            for (size_t gi = gpu_copies_.size(); gi > 0u; --gi) {
                                auto& g = gpu_copies_[gi - 1u];
                                if (g.kind != GpuCopyKind::DmaBufferCopy ||
                                    g.before_compute_index != static_cast<uint32_t>(computes_.size())) break;
                                g.skip_cpu_copy = 1u;
                            }
                        }
                        if (!skip_guest_ml) {
                            PreSnapshotOverlappingVbRanges(dbase_lo, dsz_pre);
                            for (uint32_t ly = 0; ly < lines; ++ly) {
                                const uint64_t sbase = static_cast<uint64_t>(
                                    static_cast<int64_t>(dma_src_addr_) + static_cast<int64_t>(ly) * spitch_in);
                                const uint64_t dbase = static_cast<uint64_t>(
                                    static_cast<int64_t>(dma_dst_addr_) + static_cast<int64_t>(ly) * spitch_out);
                                if (remap) {
                                    remap_copy_line(sbase, dbase, dma_line_len_);
                                    continue;
                                }
                                size_t done = 0;
                                while (done < dma_line_len_) {
                                    const uint64_t sg = sbase + done;
                                    const uint64_t dg = dbase + done;
                                    const size_t sr = 0x1000u - static_cast<size_t>(sg & 0xFFFu);
                                    const size_t dr = 0x1000u - static_cast<size_t>(dg & 0xFFFu);
                                    size_t chunk = dma_line_len_ - done;
                                    if (sr < chunk) chunk = sr;
                                    if (dr < chunk) chunk = dr;
                                    const uint8_t* sp = gpu_va_fn_(sg, gpu_va_user_);
                                    uint8_t* dp = gpu_va_fn_(dg, gpu_va_user_);
                                    if (!sp || !dp) break;
                                    std::memcpy(dp, sp, chunk);
                                    MarkDirtyHostPtr(dp, chunk);
                                    done += chunk;
                                }
                            }
                        }
                        InvalidateGuestCbuf(dbase_lo, dsz_pre);
                        note_tex_inval(dbase_lo, dsz_pre);
                        ClearSwNativeOrderWritesRange(dbase_lo, dsz_pre);
                        ++dma_copies_executed_;
                    }
                } else if (multi_line && src_pitch && !dst_pitch) {
                    // CopyPitchToBlockLinear (Switch 2 streamed textures, VT tiles, UI/font atlases, 3D volumes!)
                    const uint32_t base_bpp = remap ? (remap_num_dst * remap_comp_sz) : 1u;
                    uint32_t dw = dma_dst_params_[1];
                    const uint32_t dh = dma_dst_params_[2];
                    const uint32_t dd = dma_dst_params_[3] > 0u ? dma_dst_params_[3] : 1u;
                    const uint32_t dlayer = dma_dst_params_[4];
                    uint32_t dx = dma_dst_origin_x_;
                    const uint32_t dy = dma_dst_origin_y_;
                    uint32_t copy_len = dma_line_len_;
                    uint32_t eff_bpp = base_bpp;
                    if (!remap) {
                        uint32_t bpp_shift = 4u;
                        auto min_tz = [&](uint32_t v) {
                            const uint32_t tz = v ? static_cast<uint32_t>(__builtin_ctz(v)) : 32u;
                            if (tz < bpp_shift) bpp_shift = tz;
                        };
                        min_tz(dw);
                        min_tz(copy_len);
                        min_tz(dx);
                        min_tz(static_cast<uint32_t>(dma_dst_addr_));
                        dw >>= bpp_shift;
                        copy_len >>= bpp_shift;
                        dx >>= bpp_shift;
                        eff_bpp = base_bpp << bpp_shift;
                    }
                    const bool p2bl_oob = (dx >= dw || dy >= dh);
                    if (!p2bl_oob && copy_len > dw - dx) copy_len = dw - dx;
                    const uint32_t dbh = 1u << ((dma_dst_params_[0] >> 4) & 0xFu);
                    const uint32_t dbd = 1u << std::min((dma_dst_params_[0] >> 8) & 0xFu, 4u);
                    uint32_t eff_dbh = dbh > 0 ? dbh : 1u;
                    if (dbd == 1u) {
                        while (eff_dbh > 1u && dh <= (eff_dbh >> 1) * 8u) eff_dbh >>= 1;
                    }
                    const uint32_t lines = dma_line_count_ > 0 ? dma_line_count_ : 1u;
                    const uint32_t spitch = dma_pitch_in_ > 0 ? dma_pitch_in_ : (dma_line_len_ * base_bpp);
                    const size_t src_bytes = static_cast<size_t>(spitch) * lines;
                    const bool multi_slice = (dd > 1u && dlayer < dd && dy < dh && lines > (dh - dy));
                    if (p2bl_oob) {
                    } else if (dbd > 1u || multi_slice) {
                        const size_t vol_bytes = BlockLinearSize3D(dw, dh, dd, eff_bpp, eff_dbh, dbd);
                        if (dw > 0 && dh > 0 && dw <= 16384u && dh <= 16384u &&
                            dlayer < dd &&
                            src_bytes > 0 && src_bytes <= 32ull * 1024 * 1024 &&
                            vol_bytes > 0 && vol_bytes <= 256ull * 1024 * 1024) {
                            struct GuestColIo {
                                Stage1FrontEnd* self;
                                uint64_t base_va;
                                size_t vol_bytes;
                                static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIo*>(user);
                                    if (col_off + bytes > io->vol_bytes) {
                                        std::memset(dst, 0, bytes);
                                        return;
                                    }
                                    size_t done = 0;
                                    if (io->self->gpu_va_span_fn_ != nullptr) {
                                        while (done < bytes) {
                                            uint64_t contig = 0;
                                            const uint8_t* p = io->self->gpu_va_span_fn_(
                                                io->base_va + col_off + done, &contig, io->self->gpu_va_span_user_);
                                            if (!p || contig == 0) {
                                                std::memset(dst + done, 0, bytes - done);
                                                break;
                                            }
                                            const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                                            std::memcpy(dst + done, p, chunk);
                                            done += chunk;
                                        }
                                        return;
                                    }
                                    while (done < bytes) {
                                        const uint64_t cur = io->base_va + col_off + done;
                                        const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                        const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                        const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                        if (!p) {
                                            std::memset(dst + done, 0, bytes - done);
                                            break;
                                        }
                                        std::memcpy(dst + done, p, chunk);
                                        done += chunk;
                                    }
                                }
                                static void Write(size_t col_off, const uint8_t* src, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIo*>(user);
                                    if (col_off + bytes > io->vol_bytes) return;
                                    io->self->WriteGuestBytes(io->base_va + col_off, src, bytes);
                                }
                            };
                            ScopedDmaScratch s_src;
                            if (s_src.Acquire(dma_scratch_src_, src_bytes)) {
                                read_guest(dma_src_addr_, s_src.ptr, src_bytes);
                                GuestColIo dst_io{this, dma_dst_addr_, vol_bytes};
                                size_t min_off = 0, max_end = 0;
                                SwizzleSubrect3DCols(dw, dh, dd, eff_bpp, dx, dy, dlayer,
                                                     copy_len, lines, eff_dbh, dbd,
                                                     s_src.ptr, src_bytes, spitch,
                                                     GuestColIo::Read, GuestColIo::Write, &dst_io,
                                                     IsMaxwellGob(), &min_off, &max_end);
                                if (max_end > min_off) {
                                    InvalidateGuestCbuf(dma_dst_addr_ + min_off, max_end - min_off);
                                    note_tex_inval(dma_dst_addr_ + min_off, max_end - min_off);
                                    NoteSwNativeOrderWrite(dma_dst_addr_, vol_bytes);
                                    if (dx == 0u && dy == 0u && copy_len * 2u >= dw && lines * 2u >= dh &&
                                        dma_dst_addr_ >= 0x100000ull &&
                                        dma_cpu_tex_uploads_.size() < 16384u) {
                                        dma_cpu_tex_uploads_.push_back({dma_dst_addr_, vol_bytes});
                                    }
                                }
                                ++dma_pitch_to_bl_count_;
                                ++dma_copies_executed_;
                            }
                        }
                    } else {
                        const size_t dst_bytes = BlockLinearSize(dw, dh, eff_bpp, eff_dbh);
                        const size_t dst_layer_align = 512ull * eff_dbh * dbd;
                        const size_t dst_layer_stride = (dst_bytes + dst_layer_align - 1ull) & ~(dst_layer_align - 1ull);
                        if (dw > 0 && dh > 0 && dw <= 16384u && dh <= 16384u &&
                            src_bytes > 0 && src_bytes <= 32ull * 1024 * 1024 &&
                            dst_bytes > 0 && dst_bytes <= 32ull * 1024 * 1024) {
                            const uint64_t dst_layer_va =
                                (dlayer > 0u && dd > 1u && dlayer < dd)
                                    ? (dma_dst_addr_ + static_cast<uint64_t>(dlayer) * dst_layer_stride)
                                    : dma_dst_addr_;
                            const bool is_subrect_2d = (dx != 0u || dy != 0u || copy_len < dw || lines < dh);
                            if (is_subrect_2d && dst_bytes > dma_scratch_dst_.capacity()) {
                                // Large 2D subrect: swizzle only touched GOB columns directly into guest RAM
                                // without mmap/munmap TLB shootdowns or full-surface read/write!
                                struct GuestColIo2D {
                                    Stage1FrontEnd* self;
                                    uint64_t base_va;
                                    size_t total_bytes;
                                    static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                                        auto* io = static_cast<GuestColIo2D*>(user);
                                        if (col_off + bytes > io->total_bytes) {
                                            std::memset(dst, 0, bytes);
                                            return;
                                        }
                                        size_t done = 0;
                                        while (done < bytes) {
                                            const uint64_t cur = io->base_va + col_off + done;
                                            const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                            const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                            const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                            if (!p) {
                                                std::memset(dst + done, 0, bytes - done);
                                                break;
                                            }
                                            std::memcpy(dst + done, p, chunk);
                                            done += chunk;
                                        }
                                    }
                                    static void Write(size_t col_off, const uint8_t* src, size_t bytes, void* user) {
                                        auto* io = static_cast<GuestColIo2D*>(user);
                                        if (col_off + bytes > io->total_bytes) return;
                                        io->self->WriteGuestBytes(io->base_va + col_off, src, bytes);
                                    }
                                };
                                ScopedDmaScratch s_src;
                                if (s_src.Acquire(dma_scratch_src_, src_bytes)) {
                                    read_guest(dma_src_addr_, s_src.ptr, src_bytes);
                                    GuestColIo2D dst_io{this, dst_layer_va, dst_bytes};
                                    size_t min_off = 0, max_end = 0;
                                    SwizzleSubrect3DCols(dw, dh, /*dd=*/1u, eff_bpp, dx, dy, /*dlayer=*/0u,
                                                         copy_len, lines, eff_dbh, /*dbd=*/1u,
                                                         s_src.ptr, src_bytes, spitch,
                                                         GuestColIo2D::Read, GuestColIo2D::Write, &dst_io,
                                                         IsMaxwellGob(), &min_off, &max_end);
                                    if (max_end > min_off) {
                                        InvalidateGuestCbuf(dst_layer_va + min_off, max_end - min_off);
                                        note_tex_inval(dst_layer_va + min_off, max_end - min_off);
                                        NoteSwNativeOrderWrite(dst_layer_va, dst_bytes);
                                        if (dx == 0u && dy == 0u && copy_len * 2u >= dw && lines * 2u >= dh &&
                                            dst_layer_va >= 0x100000ull &&
                                            dma_cpu_tex_uploads_.size() < 16384u) {
                                            dma_cpu_tex_uploads_.push_back({dst_layer_va, dst_bytes});
                                        }
                                    }
                                    ++dma_pitch_to_bl_count_;
                                    ++dma_copies_executed_;
                                }
                            } else {
                                ScopedDmaScratch s_src, s_dst;
                                if (s_src.Acquire(dma_scratch_src_, src_bytes) &&
                                    s_dst.Acquire(dma_scratch_dst_, dst_bytes)) {
                                    read_guest(dma_src_addr_, s_src.ptr, src_bytes);
                                    // Preserve existing dst surface bytes if copying a subrect
                                    if (is_subrect_2d) {
                                        read_guest(dst_layer_va, s_dst.ptr, dst_bytes);
                                    } else if (!s_dst.mapped) {
                                        std::memset(s_dst.ptr, 0, dst_bytes);
                                    }
                                    SwizzleSubrect(s_dst.ptr, dst_bytes, s_src.ptr, src_bytes,
                                                   eff_bpp, dw, dh, dx, dy, copy_len, lines, eff_dbh, spitch,
                                                   IsMaxwellGob());
                                    WriteGuestBytes(dst_layer_va, s_dst.ptr, dst_bytes);
                                    InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                                    note_tex_inval(dst_layer_va, dst_bytes);
                                    NoteSwNativeOrderWrite(dst_layer_va, dst_bytes);
                                    if (dx == 0u && dy == 0u && copy_len * 2u >= dw && lines * 2u >= dh &&
                                        dst_layer_va >= 0x100000ull && dst_bytes > 0u &&
                                        dma_cpu_tex_uploads_.size() < 16384u) {
                                        dma_cpu_tex_uploads_.push_back({dst_layer_va, dst_bytes});
                                    }
                                    ++dma_pitch_to_bl_count_;
                                    ++dma_copies_executed_;
                                }
                            }
                        }
                    }
                } else if (multi_line && !src_pitch && dst_pitch) {
                    // CopyBlockLinearToPitch: queue GPU-side ImageToBuffer readback for GPU-resident
                    // sources (rt_pool_ / vol_pool_), and also run SW deswizzle for CPU-resident textures.
                    const uint32_t src_bpp_i2b = remap ? remap_src_bpp : 1u;
                    const uint32_t dst_bpp_i2b = remap ? remap_dst_bpp : 1u;
                    const uint32_t base_bpp = src_bpp_i2b;
                    const uint32_t sw = dma_src_params_[1];
                    const uint32_t sh = dma_src_params_[2];
                    const uint32_t sd = dma_src_params_[3] > 0u ? dma_src_params_[3] : 1u;
                    const uint32_t slayer = dma_src_params_[4];
                    const uint32_t sx = dma_src_origin_x_;
                    const uint32_t sy = dma_src_origin_y_;
                    const bool bl2p_oob = (sx >= sw || sy >= sh);
                    const uint32_t bl2p_len = (!bl2p_oob && dma_line_len_ > sw - sx) ? (sw - sx) : dma_line_len_;
                    const uint32_t sbh = 1u << ((dma_src_params_[0] >> 4) & 0xFu);
                    const uint32_t sbd = 1u << std::min((dma_src_params_[0] >> 8) & 0xFu, 4u);
                    const uint32_t lines = dma_line_count_ > 0 ? dma_line_count_ : 1u;
                    const int32_t spitch_out = static_cast<int32_t>(dma_pitch_out_);
                    const bool dst_pitch_neg = (spitch_out < 0);
                    const uint32_t abs_pitch = dst_pitch_neg
                        ? static_cast<uint32_t>(-static_cast<int64_t>(spitch_out))
                        : static_cast<uint32_t>(spitch_out);
                    const uint32_t dpitch = abs_pitch > 0 ? abs_pitch : (dma_line_len_ * dst_bpp_i2b);
                    uint32_t eff_sbh = sbh > 0 ? sbh : 1u;
                    if (sbd == 1u) {
                        while (eff_sbh > 1u && sh <= (eff_sbh >> 1) * 8u) eff_sbh >>= 1;
                    }
                    const size_t src_bytes = BlockLinearSize(sw, sh, base_bpp, eff_sbh);
                    const size_t dst_bytes = static_cast<size_t>(dpitch) * lines;
                    if (!bl2p_oob && dma_src_addr_ >= 0x100000ull && dma_dst_addr_ >= 0x100000ull &&
                        sw > 0 && sh > 0 && lines > 0 && bl2p_len > 0 &&
                        gpu_copies_.size() < 4096u) {
                        GpuCopyPacket gp{};
                        gp.before_pass_index = CurrentBeforePassIndex();
                        gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                        gp.kind = GpuCopyKind::DmaImageToBuffer;
                        gp.dst_linear = 1u;
                        gp.dst_pitch_neg = dst_pitch_neg ? 1u : 0u;
                        gp.dst_pitch = dpitch;
                        gp.src_layer = static_cast<uint16_t>(slayer & 0xFFFFu);
                        gp.src_va = dma_src_addr_;
                        gp.dst_va = dma_dst_addr_;
                        gp.src_w = sw;
                        gp.src_h = sh;
                        gp.dst_w = bl2p_len;
                        gp.dst_h = lines;
                        gp.sx0 = static_cast<int32_t>(sx);
                        gp.sy0 = static_cast<int32_t>(sy);
                        gp.sx1 = static_cast<int32_t>(sx + bl2p_len);
                        gp.sy1 = static_cast<int32_t>(sy + lines);
                        gp.dx0 = 0;
                        gp.dy0 = 0;
                        gp.dx1 = static_cast<int32_t>(bl2p_len);
                        gp.dy1 = static_cast<int32_t>(lines);
                        gp.bpp = base_bpp;
                        gpu_copies_.push_back(gp);
                        channels_[cur_channel_].producer_mask |= kProdDmaReadback;
                        ForcePassBoundary();
                    }
                    const bool src_on_gpu = IsRecentOrPassRt(dma_src_addr_);
                    const bool multi_slice = (sd > 1u && slayer < sd && sy < sh && lines > (sh - sy));
                    if (bl2p_oob) {
                    } else if (!src_on_gpu && (sbd > 1u || multi_slice)) {
                        const size_t vol_bytes = BlockLinearSize3D(sw, sh, sd, base_bpp, eff_sbh, sbd);
                        if (sw > 0 && sh > 0 && sw <= 16384u && sh <= 16384u &&
                            slayer < sd &&
                            vol_bytes > 0 && vol_bytes <= 256ull * 1024 * 1024 &&
                            dst_bytes > 0 && dst_bytes <= 32ull * 1024 * 1024) {
                            struct GuestColIo {
                                Stage1FrontEnd* self;
                                uint64_t base_va;
                                size_t vol_bytes;
                                static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIo*>(user);
                                    if (col_off + bytes > io->vol_bytes) {
                                        std::memset(dst, 0, bytes);
                                        return;
                                    }
                                    size_t done = 0;
                                    if (io->self->gpu_va_span_fn_ != nullptr) {
                                        while (done < bytes) {
                                            uint64_t contig = 0;
                                            const uint8_t* p = io->self->gpu_va_span_fn_(
                                                io->base_va + col_off + done, &contig, io->self->gpu_va_span_user_);
                                            if (!p || contig == 0) {
                                                std::memset(dst + done, 0, bytes - done);
                                                break;
                                            }
                                            const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                                            std::memcpy(dst + done, p, chunk);
                                            done += chunk;
                                        }
                                        return;
                                    }
                                    while (done < bytes) {
                                        const uint64_t cur = io->base_va + col_off + done;
                                        const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                        const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                        const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                        if (!p) {
                                            std::memset(dst + done, 0, bytes - done);
                                            break;
                                        }
                                        std::memcpy(dst + done, p, chunk);
                                        done += chunk;
                                    }
                                }
                            };
                            ScopedDmaScratch s_dst;
                            if (s_dst.Acquire(dma_scratch_dst_, dst_bytes, /*zero=*/true)) {
                                GuestColIo src_io{this, dma_src_addr_, vol_bytes};
                                UnswizzleSubrect3DCols(s_dst.ptr, dst_bytes, dpitch,
                                                       sw, sh, sd, base_bpp,
                                                       sx, sy, slayer, bl2p_len, lines,
                                                       eff_sbh, sbd, GuestColIo::Read, &src_io,
                                                       IsMaxwellGob());
                                WriteGuestBytes(dma_dst_addr_, s_dst.ptr, dst_bytes);
                                InvalidateGuestCbuf(dma_dst_addr_, dst_bytes);
                                note_tex_inval(dma_dst_addr_, dst_bytes);
                                ++dma_copies_executed_;
                            }
                        }
                    } else if (!src_on_gpu && sw > 0 && sh > 0 && sw <= 16384u && sh <= 16384u &&
                        src_bytes > 0 && src_bytes <= 32ull * 1024 * 1024 &&
                        dst_bytes > 0 && dst_bytes <= 32ull * 1024 * 1024) {
                        const uint64_t src_layer_va =
                            (slayer > 0u && sd > 1u && slayer < sd)
                                ? (dma_src_addr_ + static_cast<uint64_t>(slayer) * src_bytes)
                                : dma_src_addr_;
                        ScopedDmaScratch s_src, s_dst;
                        if (s_src.Acquire(dma_scratch_src_, src_bytes) &&
                            s_dst.Acquire(dma_scratch_dst_, dst_bytes, /*zero=*/true)) {
                            read_guest(src_layer_va, s_src.ptr, src_bytes);
                            UnswizzleSubrect(s_dst.ptr, dst_bytes, s_src.ptr, src_bytes,
                                             base_bpp, sw, sh, sx, sy, bl2p_len, lines, eff_sbh, dpitch,
                                             IsMaxwellGob());
                            WriteGuestBytes(dma_dst_addr_, s_dst.ptr, dst_bytes);
                            InvalidateGuestCbuf(dma_dst_addr_, dst_bytes);
                            note_tex_inval(dma_dst_addr_, dst_bytes);
                            ++dma_copies_executed_;
                        }
                    }
                } else if (multi_line && !src_pitch && !dst_pitch) {
                    // CopyBlockLinearToBlockLinear
                    const uint32_t base_bpp = remap ? (remap_num_dst * remap_comp_sz) : 1u;
                    uint32_t sw = dma_src_params_[1];
                    const uint32_t sh = dma_src_params_[2];
                    const uint32_t sd = dma_src_params_[3] > 0u ? dma_src_params_[3] : 1u;
                    const uint32_t slayer = dma_src_params_[4];
                    uint32_t sx = dma_src_origin_x_;
                    const uint32_t sy = dma_src_origin_y_;
                    const uint32_t sbh = 1u << ((dma_src_params_[0] >> 4) & 0xFu);
                    const uint32_t sbd = 1u << std::min((dma_src_params_[0] >> 8) & 0xFu, 4u);
                    uint32_t eff_sbh = sbh > 0 ? sbh : 1u;
                    if (sbd == 1u) {
                        while (eff_sbh > 1u && sh <= (eff_sbh >> 1) * 8u) eff_sbh >>= 1;
                    }
                    uint32_t dw = dma_dst_params_[1];
                    const uint32_t dh = dma_dst_params_[2];
                    const uint32_t dd = dma_dst_params_[3] > 0u ? dma_dst_params_[3] : 1u;
                    const uint32_t dlayer = dma_dst_params_[4];
                    uint32_t dx = dma_dst_origin_x_;
                    const uint32_t dy = dma_dst_origin_y_;
                    uint32_t copy_len = dma_line_len_;
                    uint32_t eff_bpp = base_bpp;
                    if (!remap) {
                        uint32_t bpp_shift = 4u;
                        auto min_tz = [&](uint32_t v) {
                            const uint32_t tz = v ? static_cast<uint32_t>(__builtin_ctz(v)) : 32u;
                            if (tz < bpp_shift) bpp_shift = tz;
                        };
                        min_tz(sw);
                        min_tz(dw);
                        min_tz(copy_len);
                        min_tz(sx);
                        min_tz(dx);
                        min_tz(static_cast<uint32_t>(dma_src_addr_));
                        min_tz(static_cast<uint32_t>(dma_dst_addr_));
                        sw >>= bpp_shift;
                        dw >>= bpp_shift;
                        copy_len >>= bpp_shift;
                        sx >>= bpp_shift;
                        dx >>= bpp_shift;
                        eff_bpp = base_bpp << bpp_shift;
                    }
                    const uint32_t dbh = 1u << ((dma_dst_params_[0] >> 4) & 0xFu);
                    const uint32_t dbd = 1u << std::min((dma_dst_params_[0] >> 8) & 0xFu, 4u);
                    uint32_t eff_dbh = dbh > 0 ? dbh : 1u;
                    if (dbd == 1u) {
                        while (eff_dbh > 1u && dh <= (eff_dbh >> 1) * 8u) eff_dbh >>= 1;
                    }
                    const bool bl2bl_oob = (sx >= sw || sy >= sh || dx >= dw || dy >= dh);
                    if (!bl2bl_oob) {
                        if (copy_len > sw - sx) copy_len = sw - sx;
                        if (copy_len > dw - dx) copy_len = dw - dx;
                    }
                    const uint32_t lines = dma_line_count_ > 0 ? dma_line_count_ : 1u;
                    const uint32_t mid_pitch = copy_len * eff_bpp;
                    const size_t src_bytes = BlockLinearSize(sw, sh, eff_bpp, eff_sbh);
                    const size_t dst_bytes = BlockLinearSize(dw, dh, eff_bpp, eff_dbh);
                    const size_t mid_bytes = static_cast<size_t>(mid_pitch) * lines;
                    if (!bl2bl_oob && dma_src_addr_ >= 0x100000ull && dma_dst_addr_ >= 0x100000ull &&
                        sw > 0 && sh > 0 && dw > 0 && dh > 0 && lines > 0 && copy_len > 0 &&
                        gpu_copies_.size() < 8192u) {
                        GpuCopyPacket gp{};
                        gp.before_pass_index = CurrentBeforePassIndex();
                        gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                        gp.kind = GpuCopyKind::DmaImageCopy;
                        gp.src_layer = static_cast<uint16_t>(slayer & 0xFFFFu);
                        gp.dst_layer = static_cast<uint16_t>(dlayer & 0xFFFFu);
                        gp.src_va = dma_src_addr_;
                        gp.dst_va = dma_dst_addr_;
                        gp.src_w = sw;
                        gp.src_h = sh;
                        gp.dst_w = dw;
                        gp.dst_h = dh;
                        gp.sx0 = static_cast<int32_t>(sx);
                        gp.sy0 = static_cast<int32_t>(sy);
                        gp.sx1 = static_cast<int32_t>(sx + copy_len);
                        gp.sy1 = static_cast<int32_t>(sy + lines);
                        gp.dx0 = static_cast<int32_t>(dx);
                        gp.dy0 = static_cast<int32_t>(dy);
                        gp.dx1 = static_cast<int32_t>(dx + copy_len);
                        gp.dy1 = static_cast<int32_t>(dy + lines);
                        gp.bpp = eff_bpp;
                        gpu_copies_.push_back(gp);
                        ForcePassBoundary();
                    }
                    const bool src_on_gpu_bl = IsRecentOrPassRt(dma_src_addr_);
                    const size_t src_layer_align = 512ull * eff_sbh * sbd;
                    const size_t src_layer_stride = (src_bytes + src_layer_align - 1ull) & ~(src_layer_align - 1ull);
                    const size_t dst_layer_align = 512ull * eff_dbh * dbd;
                    const size_t dst_layer_stride = (dst_bytes + dst_layer_align - 1ull) & ~(dst_layer_align - 1ull);
                    const uint64_t src_layer_va =
                        (slayer > 0u && sd > 1u && slayer < sd)
                            ? (dma_src_addr_ + static_cast<uint64_t>(slayer) * src_layer_stride)
                            : dma_src_addr_;
                    const uint64_t dst_layer_va =
                        (dlayer > 0u && dd > 1u && dlayer < dd)
                            ? (dma_dst_addr_ + static_cast<uint64_t>(dlayer) * dst_layer_stride)
                            : dma_dst_addr_;
                    constexpr size_t kMaxSwBlBytes = 32ull * 1024 * 1024;
                    constexpr size_t kMaxSwVolBytes = 256ull * 1024 * 1024;
                    const bool multi_slice_src = (sd > 1u && slayer < sd && sy < sh && lines > (sh - sy));
                    const bool multi_slice_dst = (dd > 1u && dlayer < dd && dy < dh && lines > (dh - dy));
                    const bool use_3d_cols = (sbd > 1u || dbd > 1u || multi_slice_src || multi_slice_dst);
                    const bool identical_full_bl =
                        !src_on_gpu_bl && !remap && !use_3d_cols &&
                        sw == dw && sh == dh && eff_sbh == eff_dbh &&
                        sx == 0u && sy == 0u && dx == 0u && dy == 0u &&
                        copy_len == dw && lines == dh &&
                        src_bytes == dst_bytes && src_bytes > 0 && src_bytes <= kMaxSwBlBytes;
                    if (bl2bl_oob) {
                    } else if (identical_full_bl) {
                        PreSnapshotOverlappingVbRanges(dst_layer_va, src_bytes);
                        size_t done = 0;
                        if (gpu_va_span_fn_ != nullptr) {
                            while (done < src_bytes) {
                                uint64_t sc = 0, dc = 0;
                                const uint8_t* sp = gpu_va_span_fn_(src_layer_va + done, &sc, gpu_va_span_user_);
                                uint8_t* dp = gpu_va_span_fn_(dst_layer_va + done, &dc, gpu_va_span_user_);
                                if (!sp || !dp || sc == 0 || dc == 0) break;
                                size_t chunk = src_bytes - done;
                                if (sc < chunk) chunk = static_cast<size_t>(sc);
                                if (dc < chunk) chunk = static_cast<size_t>(dc);
                                std::memcpy(dp, sp, chunk);
                                MarkDirtyHostPtr(dp, chunk);
                                done += chunk;
                            }
                        } else if (gpu_va_fn_ != nullptr) {
                            while (done < src_bytes) {
                                const uint64_t sg = src_layer_va + done;
                                const uint64_t dg = dst_layer_va + done;
                                const size_t sr = 0x1000u - static_cast<size_t>(sg & 0xFFFu);
                                const size_t dr = 0x1000u - static_cast<size_t>(dg & 0xFFFu);
                                size_t chunk = src_bytes - done;
                                if (sr < chunk) chunk = sr;
                                if (dr < chunk) chunk = dr;
                                const uint8_t* sp = gpu_va_fn_(sg, gpu_va_user_);
                                uint8_t* dp = gpu_va_fn_(dg, gpu_va_user_);
                                if (!sp || !dp) break;
                                std::memcpy(dp, sp, chunk);
                                MarkDirtyHostPtr(dp, chunk);
                                done += chunk;
                            }
                        }
                        InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                        note_tex_inval(dst_layer_va, dst_bytes);
                        ClearSwNativeOrderWritesRange(dst_layer_va, dst_bytes);
                        ++dma_bl_to_bl_count_;
                        ++dma_copies_executed_;
                    } else if (!src_on_gpu_bl && use_3d_cols && sw > 0 && sh > 0 && dw > 0 && dh > 0 &&
                        !(sbd > 1u && slayer >= sd) && !(dbd > 1u && dlayer >= dd) &&
                        mid_bytes > 0 && mid_bytes <= kMaxSwBlBytes) {
                        const size_t src_vol_bytes = BlockLinearSize3D(sw, sh, sd, eff_bpp, eff_sbh, sbd);
                        const size_t dst_vol_bytes = BlockLinearSize3D(dw, dh, dd, eff_bpp, eff_dbh, dbd);
                        if (src_vol_bytes > 0 && src_vol_bytes <= kMaxSwVolBytes &&
                            dst_vol_bytes > 0 && dst_vol_bytes <= kMaxSwVolBytes) {
                            struct GuestColIo {
                                Stage1FrontEnd* self;
                                uint64_t base_va;
                                size_t vol_bytes;
                                static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIo*>(user);
                                    if (col_off + bytes > io->vol_bytes) {
                                        std::memset(dst, 0, bytes);
                                        return;
                                    }
                                    size_t done = 0;
                                    if (io->self->gpu_va_span_fn_ != nullptr) {
                                        while (done < bytes) {
                                            uint64_t contig = 0;
                                            const uint8_t* p = io->self->gpu_va_span_fn_(
                                                io->base_va + col_off + done, &contig, io->self->gpu_va_span_user_);
                                            if (!p || contig == 0) {
                                                std::memset(dst + done, 0, bytes - done);
                                                break;
                                            }
                                            const size_t chunk = (bytes - done < contig) ? (bytes - done) : static_cast<size_t>(contig);
                                            std::memcpy(dst + done, p, chunk);
                                            done += chunk;
                                        }
                                        return;
                                    }
                                    while (done < bytes) {
                                        const uint64_t cur = io->base_va + col_off + done;
                                        const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                        const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                        const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                        if (!p) {
                                            std::memset(dst + done, 0, bytes - done);
                                            break;
                                        }
                                        std::memcpy(dst + done, p, chunk);
                                        done += chunk;
                                    }
                                }
                                static void Write(size_t col_off, const uint8_t* src, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIo*>(user);
                                    if (col_off + bytes > io->vol_bytes) return;
                                    io->self->WriteGuestBytes(io->base_va + col_off, src, bytes);
                                }
                            };
                            ScopedDmaScratch s_mid;
                            if (s_mid.Acquire(dma_scratch_mid_, mid_bytes, /*zero=*/true)) {
                                const bool dma_maxwell_gob = IsMaxwellGob();
                                const uint32_t eff_sz = (sd > 1u) ? slayer : 0u;
                                const uint32_t eff_dz = (dd > 1u) ? dlayer : 0u;
                                GuestColIo src_io{this, dma_src_addr_, src_vol_bytes};
                                GuestColIo dst_io{this, dma_dst_addr_, dst_vol_bytes};
                                UnswizzleSubrect3DCols(s_mid.ptr, mid_bytes, mid_pitch,
                                                       sw, sh, sd, eff_bpp,
                                                       sx, sy, eff_sz, copy_len, lines,
                                                       eff_sbh, sbd, GuestColIo::Read, &src_io,
                                                       dma_maxwell_gob);
                                size_t min_off = 0, max_end = 0;
                                SwizzleSubrect3DCols(dw, dh, dd, eff_bpp,
                                                     dx, dy, eff_dz, copy_len, lines,
                                                     eff_dbh, dbd, s_mid.ptr, mid_bytes, mid_pitch,
                                                     GuestColIo::Read, GuestColIo::Write, &dst_io,
                                                     dma_maxwell_gob, &min_off, &max_end);
                                if (max_end > min_off) {
                                    InvalidateGuestCbuf(dma_dst_addr_ + min_off, max_end - min_off);
                                    note_tex_inval(dma_dst_addr_ + min_off, max_end - min_off);
                                }
                                ++dma_bl_to_bl_count_;
                                ++dma_copies_executed_;
                            }
                        }
                    } else if (!src_on_gpu_bl && sw > 0 && sh > 0 && dw > 0 && dh > 0 &&
                        src_bytes > 0 && src_bytes <= kMaxSwBlBytes &&
                        dst_bytes > 0 && dst_bytes <= kMaxSwBlBytes &&
                        mid_bytes > 0 && mid_bytes <= kMaxSwBlBytes) {
                        const bool is_subrect_bl = (sx != 0u || sy != 0u || copy_len < sw || lines < sh ||
                                                    dx != 0u || dy != 0u || copy_len < dw || lines < dh);
                        if (is_subrect_bl &&
                            (src_bytes > dma_scratch_src_.capacity() || dst_bytes > dma_scratch_dst_.capacity())) {
                            struct GuestColIoBl2D {
                                Stage1FrontEnd* self;
                                uint64_t base_va;
                                size_t total_bytes;
                                static void Read(size_t col_off, uint8_t* dst, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIoBl2D*>(user);
                                    if (col_off + bytes > io->total_bytes) {
                                        std::memset(dst, 0, bytes);
                                        return;
                                    }
                                    size_t done = 0;
                                    while (done < bytes) {
                                        const uint64_t cur = io->base_va + col_off + done;
                                        const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                                        const size_t chunk = (bytes - done < rem) ? (bytes - done) : rem;
                                        const uint8_t* p = io->self->gpu_va_fn_(cur, io->self->gpu_va_user_);
                                        if (!p) {
                                            std::memset(dst + done, 0, bytes - done);
                                            break;
                                        }
                                        std::memcpy(dst + done, p, chunk);
                                        done += chunk;
                                    }
                                }
                                static void Write(size_t col_off, const uint8_t* src, size_t bytes, void* user) {
                                    auto* io = static_cast<GuestColIoBl2D*>(user);
                                    if (col_off + bytes > io->total_bytes) return;
                                    io->self->WriteGuestBytes(io->base_va + col_off, src, bytes);
                                }
                            };
                            ScopedDmaScratch s_mid;
                            if (s_mid.Acquire(dma_scratch_mid_, mid_bytes, /*zero=*/true)) {
                                const bool dma_maxwell_gob = IsMaxwellGob();
                                GuestColIoBl2D src_io{this, src_layer_va, src_bytes};
                                GuestColIoBl2D dst_io{this, dst_layer_va, dst_bytes};
                                UnswizzleSubrect3DCols(s_mid.ptr, mid_bytes, mid_pitch,
                                                       sw, sh, /*sd=*/1u, eff_bpp,
                                                       sx, sy, /*sz=*/0u, copy_len, lines,
                                                       eff_sbh, /*sbd=*/1u, GuestColIoBl2D::Read, &src_io,
                                                       dma_maxwell_gob);
                                size_t min_off = 0, max_end = 0;
                                SwizzleSubrect3DCols(dw, dh, /*dd=*/1u, eff_bpp,
                                                     dx, dy, /*dz=*/0u, copy_len, lines,
                                                     eff_dbh, /*dbd=*/1u, s_mid.ptr, mid_bytes, mid_pitch,
                                                     GuestColIoBl2D::Read, GuestColIoBl2D::Write, &dst_io,
                                                     dma_maxwell_gob, &min_off, &max_end);
                                if (max_end > min_off) {
                                    InvalidateGuestCbuf(dst_layer_va + min_off, max_end - min_off);
                                    note_tex_inval(dst_layer_va + min_off, max_end - min_off);
                                }
                                ++dma_bl_to_bl_count_;
                                ++dma_copies_executed_;
                            }
                        } else {
                            ScopedDmaScratch s_mid, s_src, s_dst;
                            if (s_mid.Acquire(dma_scratch_mid_, mid_bytes, /*zero=*/true) &&
                                s_src.Acquire(dma_scratch_src_, src_bytes) &&
                                s_dst.Acquire(dma_scratch_dst_, dst_bytes)) {
                                read_guest(src_layer_va, s_src.ptr, src_bytes);
                                const bool dma_maxwell_gob = IsMaxwellGob();
                                UnswizzleSubrect(s_mid.ptr, mid_bytes, s_src.ptr, src_bytes,
                                                 eff_bpp, sw, sh, sx, sy, copy_len, lines, eff_sbh, mid_pitch,
                                                 dma_maxwell_gob);
                                if (dx != 0 || dy != 0 || copy_len < dw || lines < dh) {
                                    read_guest(dst_layer_va, s_dst.ptr, dst_bytes);
                                } else if (!s_dst.mapped) {
                                    std::memset(s_dst.ptr, 0, dst_bytes);
                                }
                                SwizzleSubrect(s_dst.ptr, dst_bytes, s_mid.ptr, mid_bytes,
                                               eff_bpp, dw, dh, dx, dy, copy_len, lines, eff_dbh, mid_pitch,
                                               dma_maxwell_gob);
                                WriteGuestBytes(dst_layer_va, s_dst.ptr, dst_bytes);
                                InvalidateGuestCbuf(dst_layer_va, dst_bytes);
                                note_tex_inval(dst_layer_va, dst_bytes);
                                ++dma_bl_to_bl_count_;
                                ++dma_copies_executed_;
                            }
                        }
                    }
                }
            }
            if (sem_type == 1u || sem_type == 2u) {
                uint32_t pay = dma_sem_payload_;
                if ((value & (1u << 19)) != 0u) { // NVC7B5_LAUNCH_DMA_SEMAPHORE_REDUCTION_ENABLE
                    const uint32_t dma_red_op = (value >> 14) & 0xFu;
                    // NVC7B5_LAUNCH_DMA_SEMAPHORE_REDUCTION_SIGN (bit 18): 0 = SIGNED, 1 = UNSIGNED.
                    const bool is_signed = ((value >> 18) & 1u) == 0u;
                    uint32_t cur = 0u;
                    SemaphoreWord(dma_sem_addr_, &cur);
                    if (dma_red_op <= 7u) {
                        pay = ReduceSemaphoreValue(MapHostDmaReductionOp(dma_red_op), is_signed, cur, pay);
                    } else if (dma_red_op == 0xAu || dma_red_op == 0xBu || dma_red_op == 0xCu) {
                        float fc = 0.0f, fp = 0.0f;
                        std::memcpy(&fc, &cur, 4);
                        std::memcpy(&fp, &pay, 4);
                        const float fr = (dma_red_op == 0xAu) ? (fc + fp)
                                       : (dma_red_op == 0xBu) ? (fc < fp ? fc : fp)
                                                              : (fc > fp ? fc : fp);
                        std::memcpy(&pay, &fr, 4);
                    }
                }
                wfi_pending_ = false;
                ReleaseSemaphore(dma_sem_addr_, pay, sem_type == 2u);
            }
        }
        return;
    }

}

} // namespace mariachii::gpu
