// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/stage1_internal.h"
#include "cpu/cpu_state.h"
#include "gpu/debug_server.h"
#include "gpu/parallel_recorder.h"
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

void Stage1FrontEnd::ResolveSplitMethod(uint64_t entry_gva, bool park) {
    uint32_t found = UINT32_MAX;
    for (uint32_t k = 0u; k < parked_split_count_; ++k) {
        if (parked_splits_[k].resume_gva == entry_gva) {
            found = k;
            break;
        }
    }
    const bool has_resume = (found != UINT32_MAX);
    ChannelState::ParkedSplitMethod resume{};
    if (has_resume) {
        resume = parked_splits_[found];
        for (uint32_t k = found + 1u; k < parked_split_count_; ++k) {
            parked_splits_[k - 1u] = parked_splits_[k];
        }
        --parked_split_count_;
    }
    const bool can_park = park || (has_resume && rem_method_ < kM3dMacroBase);
    if (can_park && rem_words_ != 0u && entry_gva != split_method_end_) {
        if (parked_split_count_ == ChannelState::kMaxParkedSplits) {
            for (uint32_t k = 1u; k < ChannelState::kMaxParkedSplits; ++k) {
                parked_splits_[k - 1u] = parked_splits_[k];
            }
            --parked_split_count_;
        }
        parked_splits_[parked_split_count_++] = {split_method_end_, rem_words_, rem_mode_, rem_method_, rem_subch_};
        rem_words_ = 0u;
    }
    if (has_resume) {
        rem_words_ = resume.rem_words;
        rem_mode_ = resume.rem_mode;
        rem_method_ = resume.rem_method;
        rem_subch_ = resume.rem_subch;
        split_method_end_ = entry_gva;
    }
}

void Stage1FrontEnd::WriteMethod(uint32_t method, uint32_t value, uint32_t subchannel) {
    const uint64_t tp_w0 = prof_frame_ ? platform::NowNs() : 0ull;
    struct WmProfGuard {
        Stage1FrontEnd* s; uint64_t t0;
        ~WmProfGuard() { if (t0 != 0ull) { s->prof_wm_ns_ += platform::NowNs() - t0; ++s->prof_wm_calls_; } }
    } wm_prof{this, tp_w0};
    if (method == 0x0u && subchannel < 8u) { // SetObject
        const uint32_t cls = value & 0xFFFFu;
        subch_class_[subchannel] = cls;
        const uint32_t low = cls & 0xFFu;
        if (low == 0x97u || low == 0xC0u || low == 0xB5u) {
            if ((cls >> 8) < 0xC5u) seen_maxwell_class_ = true;
            else seen_ampere_class_ = true;
        }
        RefreshSubchFlags();
        return;
    }
    const bool subch0_m3d =
        (subchannel == 0u && (subch_class_[0] & 0xFFu) != 0xB5u &&
         (subch_class_[0] & 0xFFu) != 0x2Du && (subch_class_[0] & 0xFFu) != 0xC0u);
    const bool is_compute_subch =
        (subchannel == 1u && (subch_class_[1] & 0xFFu) != 0xB5u && (subch_class_[1] & 0xFFu) != 0x2Du) ||
        (subchannel < 8u && (subch_class_[subchannel] & 0xFFu) == 0xC0u);
    if (subch0_m3d && method > 0x01Eu) Ensure3dOwner();
    if (subch0_m3d && method == kM3dMmeShadowRamControl) {
        regs_[kM3dMmeShadowRamControl] = value;
        SetShadowRamMode(value);
        return;
    }
    if (__builtin_expect(shadow_active_, 0) &&
        (shadow_ram_special_ || (method < kNumRegs && shadow_saved_[method])) &&
        subch0_m3d && method < kNumRegs) {
        ApplyShadowRam(method, value);
    }
    if (__builtin_expect(subch0_m3d && method < kNumRegs, 1)) {
        if ((method_needs_action_[method] & 1u) == 0u) {
            regs_[method] = value;
            jit_ctx_.state_dirty_mask |= reg_dirty_bits_[method];
            return;
        }
        if (__builtin_expect(method >= 0x080u && method != kM3dMmeDmaRead && method != kM3dMmeDmaReadFifoed &&
                             method != kM3dMmeDmaWrite && method != kM3dMmeDmaReduction && method != kM3dMmeDmaSync, 1)) {
            regs_[method] = value;
            jit_ctx_.state_dirty_mask |= reg_dirty_bits_[method];
            goto m3d_action_fast;
        }
    }
    if (subch0_m3d &&
        (method == kM3dMmeDmaRead || method == kM3dMmeDmaReadFifoed ||
         method == kM3dMmeDmaWrite || method == kM3dMmeDmaReduction || method == kM3dMmeDmaSync)) {
        ExecuteMmeDmaOp(method, value, regs_, /*is_compute=*/false);
        return;
    }
    if (method == 0x4u) {
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
        return;
    }
    if (method == 0x5u) {
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFF00000000ull) | value;
        return;
    }
    if (method == 0x6u) {
        pull_sem_payload_ = value;
        return;
    }
    if (method == 0x7u) { // Puller SemaphoreOperation: 2 = release, 1 / 4 / 8 = acquire, 0x10 = reduction
        const uint32_t op = value & 0x1Fu;
        if (op == 2u) {
            // SEMAPHORED.RELEASE_WFI_DIS (bit 20 == 1) allows front-end progress without
            // waiting for engine writes.
            const auto point = (value & (1u << 20)) != 0u
                                   ? ReleasePoint::InputsConsumed : ReleasePoint::Completion;
            wfi_pending_ = false;
            ReleaseSemaphore(pull_sem_addr_, pull_sem_payload_, (value & (1u << 24)) == 0u, point);
        } else if (op == 0x10u) {
            const auto point = (value & (1u << 20)) != 0u
                                   ? ReleasePoint::InputsConsumed : ReleasePoint::Completion;
            const uint32_t red_op = MapHostDmaReductionOp((value >> 27) & 0xFu);
            const bool is_signed = ((value >> 31) & 1u) == 0u;
            uint32_t cur = 0u;
            SemaphoreWord(pull_sem_addr_, &cur);
            wfi_pending_ = false;
            ReleaseSemaphore(pull_sem_addr_, ReduceSemaphoreValue(red_op, is_signed, cur, pull_sem_payload_),
                             (value & (1u << 24)) == 0u, point);
        } else if (op == 1u || op == 4u || op == 8u) {
            uint8_t acq_prod = kProdNone;
            bool acq_need_cs_bar = false;
            if (!AcquireMet(pull_sem_addr_, op, pull_sem_payload_, &acq_prod, nullptr, false, &acq_need_cs_bar)) {
                MarkComputeBarrier(4u);
                ChannelState& ch = channels_[cur_channel_];
                ch.suspended = true;
                ch.acq_addr = pull_sem_addr_;
                ch.acq_op = op;
                ch.acq_value = pull_sem_payload_;
                ch.acq_is_64b = false;
                ch.cpu_poll_generation = 0;
                suspend_now_ = true;
            } else if (acq_prod != kProdNone) {
                if (acq_need_cs_bar) MarkComputeBarrier(4u);
                channels_[cur_channel_].producer_mask |= static_cast<uint8_t>(acq_prod | kProdCrossChannelAcq);
            }
        }
        return;
    }
    if (method == 0x9u || method == 0xBu || method == 0xDu) {
        // Puller FB_FLUSH / MEM_OP_B / MEM_OP_D
        MarkComputeBarrier(5u);
        return;
    }
    if (method == 0x1Eu) {
        // Puller NVC56F_WFI
        MarkComputeBarrier(5u);
        wfi_pending_ = true;
        return;
    }
    if (method == 0x17u) { // NVC56F/NVC76F_SEM_ADDR_LO
        amp_sem_addr_ = (amp_sem_addr_ & ~0xFFFFFFFFull) | (value & ~3u);
        return;
    }
    if (method == 0x18u) { // NVC56F/NVC76F_SEM_ADDR_HI
        amp_sem_addr_ = (amp_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value & 0x1FFFFFFu) << 32);
        return;
    }
    if (method == 0x19u) { // NVC56F/NVC76F_SEM_PAYLOAD_LO
        amp_sem_payload_ = (amp_sem_payload_ & ~0xFFFFFFFFull) | value;
        return;
    }
    if (method == 0x1Au) { // NVC56F/NVC76F_SEM_PAYLOAD_HI
        amp_sem_payload_ = (amp_sem_payload_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
        return;
    }
    if (method == 0x1Bu) { // Legacy Maxwell SemaphoreRelease vs Ampere NVC56F/NVC76F_SEM_EXECUTE
        if (IsMaxwell3D()) {
            ReleaseSemaphore(pull_sem_addr_, value, false);
        } else {
            ExecuteAmpereSemExecute(value);
        }
        return;
    }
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
    // Inline I2M / Engine Upload (0x60..0x6D) on Maxwell3D (subch 0), KeplerCompute (subch 1), KeplerMemory (subch 2/3)
    if (subchannel < 8u && method >= 0x60u && method <= 0x6Du) {
        auto& u = upload_[subchannel];
        if (subchannel == 0 && method < kNumRegs) regs_[method] = value;
        else if (subchannel == 1 && method < 0x800u) compute_regs_[method] = value;
        if (method == 0x60u) u.line_len = value;
        else if (method == 0x61u) u.line_count = value;
        else if (method == 0x62u) u.dst_addr = (u.dst_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
        else if (method == 0x63u) u.dst_addr = (u.dst_addr & 0xFFFFFFFF00000000ull) | value;
        else if (method == 0x64u) u.dst_pitch = value;
        else if (method == 0x6Cu) { // exec_upload
            u.linear = (value & 1u) != 0;
            u.cur_line = 0;
            u.line_off = 0;
            u.cached_dst = nullptr;
            u.cached_contig = 0;
            u.inv_sent = false;
            u.may_hit_ssbo = false;
            u.record_inline_copy = false;
            u.inline_copy_idx = UINT32_MAX;
            u.inline_copy_off = 0u;
            u.inline_copy_end = 0u;
            u.inline_copy_pass_cnt = 0u;
            u.inline_copy_comp_cnt = 0u;
            u.inline_copy_draw_cnt = 0u;
            u.active = u.linear && u.line_len > 0 && u.line_len <= 16u * 1024u * 1024u;
            if (!u.linear) {
                static uint32_t s_bl_i2m = 0;
                if (s_bl_i2m < 12u) {
                    ++s_bl_i2m;
                    platform::Log("stage1: I2M_BL subch=%u dst=0x%llx len=%u lines=%u val=0x%x",
                                  subchannel, static_cast<unsigned long long>(u.dst_addr), u.line_len, u.line_count, value);
                }
            }
            if (u.active) {
                ++i2m_uploads_executed_;
                const uint32_t lines = u.line_count > 0 ? u.line_count : 1u;
                const uint32_t pitch = u.dst_pitch > 0 ? u.dst_pitch : u.line_len;
                const uint64_t total_span = (lines > 1u)
                    ? (static_cast<uint64_t>(lines - 1u) * pitch + u.line_len)
                    : static_cast<uint64_t>(u.line_len);
                PreSnapshotOverlappingVbRanges(u.dst_addr, total_span);
                NoteGuestWriteForTicTsc(u.dst_addr, total_span);
                u.may_hit_ssbo = MayTouchGpuWrittenSsbo(u.dst_addr, total_span);
                // Same-frame first-use GPU-written buffers (e.g. BVH scratch/counters allocated
                // and reused across compute dispatches before SetGpuWrittenFilter sees them)
                // still need chronological GPU-timeline InlineBufferWrite packets. Reserve the
                // top 1 MiB / 4096 slots for confirmed start-of-frame may_hit_ssbo hits.
                u.record_inline_copy = !u.may_hit_ssbo &&
                                       (!computes_.empty() || !passes_.empty()) &&
                                       total_span <= 65536u &&
                                       gpu_copies_.size() < 12288u &&
                                       inline_copy_data_.size() + total_span <= 3u * 1024u * 1024u;
                if (u.record_inline_copy && lines == 1u && total_span >= 4u) {
                    if (inline_copy_data_.capacity() < 1024u * 1024u) {
                        inline_copy_data_.reserve(1024u * 1024u);
                    }
                    const uint32_t base_off = static_cast<uint32_t>(inline_copy_data_.size());
                    inline_copy_data_.resize(static_cast<size_t>(base_off) + static_cast<size_t>(total_span));
                    GpuCopyPacket gp{};
                    gp.before_pass_index = CurrentBeforePassIndex();
                    gp.before_compute_index = static_cast<uint32_t>(computes_.size());
                    gp.kind = GpuCopyKind::InlineBufferWrite;
                    gp.skip_cpu_copy = 0u;
                    gp.src_va = base_off;
                    gp.dst_va = u.dst_addr;
                    gp.copy_bytes = 0u;
                    gpu_copies_.push_back(gp);
                    u.inline_copy_idx = static_cast<uint32_t>(gpu_copies_.size() - 1u);
                    u.inline_copy_off = base_off;
                    u.inline_copy_end = base_off + static_cast<uint32_t>(total_span);
                    u.inline_copy_pass_cnt = static_cast<uint32_t>(passes_.size());
                    u.inline_copy_comp_cnt = static_cast<uint32_t>(computes_.size());
                    u.inline_copy_draw_cnt = static_cast<uint32_t>(draws_.size());
                }
                MarkInlineCbuf(u.dst_addr, total_span);
                InvalidateGuestCbuf(u.dst_addr, total_span);
                if (u.dst_addr >= 0x100000ull && total_span > 0 && dma_tex_invalidations_.size() < 4096u) {
                    dma_tex_invalidations_.push_back({u.dst_addr, total_span});
                }
                u.inv_sent = true;
                if (gpu_va_span_fn_ != nullptr) {
                    uint64_t contig = 0;
                    u.cached_dst = gpu_va_span_fn_(u.dst_addr, &contig, gpu_va_span_user_);
                    u.cached_contig = (u.cached_dst != nullptr) ? contig : 0ull;
                    if (!u.may_hit_ssbo && u.cached_dst != nullptr && u.cached_contig > 0ull) {
                        const size_t mark_sz = (total_span < u.cached_contig)
                                                   ? static_cast<size_t>(total_span)
                                                   : static_cast<size_t>(u.cached_contig);
                        MarkDirtyHostPtr(u.cached_dst, mark_sz);
                    }
                }
            }
        } else if (method == 0x6Du) { // data_upload
            if (u.active) {
                const uint32_t lines = u.line_count > 0 ? u.line_count : 1u;
                if (u.cur_line < lines) {
                    const uint32_t rem = u.line_len - u.line_off;
                    const uint32_t take = rem < 4u ? rem : 4u;
                    bool skip_guest_wr = false;
                    if (__builtin_expect(u.may_hit_ssbo || u.record_inline_copy, 0)) {
                        const uint32_t pitch = u.dst_pitch > 0 ? u.dst_pitch : u.line_len;
                        const uint64_t gva = u.dst_addr + static_cast<uint64_t>(u.cur_line) * pitch + u.line_off;
                        if (!u.may_hit_ssbo && u.inline_copy_idx != UINT32_MAX &&
                            u.inline_copy_idx + 1u == gpu_copies_.size()) {
                            auto& back = gpu_copies_.back();
                            if (u.inline_copy_end != 0u &&
                                u.inline_copy_off + take <= u.inline_copy_end &&
                                u.inline_copy_comp_cnt == static_cast<uint32_t>(computes_.size()) &&
                                u.inline_copy_pass_cnt == static_cast<uint32_t>(passes_.size()) &&
                                u.inline_copy_draw_cnt == static_cast<uint32_t>(draws_.size()) &&
                                back.kind == GpuCopyKind::InlineBufferWrite &&
                                back.skip_cpu_copy == 0u &&
                                back.dst_va + back.copy_bytes == gva) {
                                std::memcpy(inline_copy_data_.data() + u.inline_copy_off, &value, take);
                                u.inline_copy_off += take;
                                back.copy_bytes += take;
                            } else {
                                const bool pass_ok = passes_.empty()
                                                         ? (back.before_pass_index == 0u)
                                                         : (back.before_pass_index == passes_.size() ||
                                                            (back.before_pass_index + 1u == passes_.size() &&
                                                             passes_.back().draw_count == 0u &&
                                                             passes_.back().rt_clear_mask == 0u &&
                                                             !passes_.back().clear_on_load &&
                                                             !passes_.back().clear_depth_on_load &&
                                                             !passes_.back().clear_stencil_on_load &&
                                                             passes_.back().clear_rect_count == 0u));
                                if (pass_ok &&
                                    back.kind == GpuCopyKind::InlineBufferWrite &&
                                    back.skip_cpu_copy == 0u &&
                                    back.dst_va + back.copy_bytes == gva &&
                                    back.src_va + back.copy_bytes == inline_copy_data_.size() &&
                                    back.before_compute_index == static_cast<uint32_t>(computes_.size()) &&
                                    back.copy_bytes + take <= 65536u &&
                                    inline_copy_data_.size() + take <= 4u * 1024u * 1024u) {
                                    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
                                    inline_copy_data_.insert(inline_copy_data_.end(), bytes, bytes + take);
                                    back.copy_bytes += take;
                                } else {
                                    u.inline_copy_end = 0u;
                                    if (RecordInlineSsboWrite(gva, &value, take, false, false) && !gpu_copies_.empty()) {
                                        u.inline_copy_idx = static_cast<uint32_t>(gpu_copies_.size() - 1u);
                                    }
                                }
                            }
                        } else {
                            u.inline_copy_end = 0u;
                            const bool defer_guest = u.may_hit_ssbo && (!passes_.empty() || !computes_.empty()) && IsInsideGpuWrittenSsbo(gva, take);
                            const bool rec = RecordInlineSsboWrite(gva, &value, take, defer_guest, /*force_pass_boundary=*/u.may_hit_ssbo);
                            if (rec && !u.may_hit_ssbo && !gpu_copies_.empty()) {
                                u.inline_copy_idx = static_cast<uint32_t>(gpu_copies_.size() - 1u);
                            }
                            skip_guest_wr = rec && defer_guest;
                            if (skip_guest_wr && !gpu_copies_.empty()) {
                                NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), gva, take);
                            }
                        }
                    }
                    if (!skip_guest_wr) {
                        if (u.cached_dst != nullptr && u.cached_contig >= take) {
                            std::memcpy(u.cached_dst, &value, take);
                            if (__builtin_expect(u.may_hit_ssbo, 0)) {
                                MarkDirtyHostPtr(u.cached_dst, take);
                            }
                            u.cached_dst += take;
                            u.cached_contig -= take;
                        } else {
                            const uint32_t pitch = u.dst_pitch > 0 ? u.dst_pitch : u.line_len;
                            const uint64_t gva = u.dst_addr + static_cast<uint64_t>(u.cur_line) * pitch + u.line_off;
                            if (gpu_va_span_fn_ != nullptr) {
                                uint64_t contig = 0;
                                uint8_t* ptr = gpu_va_span_fn_(gva, &contig, gpu_va_span_user_);
                                if (ptr != nullptr && contig >= take) {
                                    std::memcpy(ptr, &value, take);
                                    const uint64_t mark_span = u.may_hit_ssbo
                                                                   ? static_cast<uint64_t>(take)
                                                                   : (static_cast<uint64_t>(rem) < contig
                                                                          ? static_cast<uint64_t>(rem)
                                                                          : contig);
                                    MarkDirtyHostPtr(ptr, static_cast<size_t>(mark_span));
                                    u.cached_dst = ptr + take;
                                    u.cached_contig = contig - take;
                                } else {
                                    WriteGuestBytes(gva, &value, take);
                                    u.cached_dst = nullptr;
                                    u.cached_contig = 0;
                                }
                            } else {
                                WriteGuestBytes(gva, &value, take);
                            }
                            if (!u.inv_sent) InvalidateGuestCbuf(gva, take);
                        }
                    } else {
                        u.cached_dst = nullptr;
                        u.cached_contig = 0;
                    }
                    u.line_off += take;
                    if (u.line_off >= u.line_len) {
                        u.line_off = 0;
                        ++u.cur_line;
                        u.cached_dst = nullptr;
                        u.cached_contig = 0;
                        if (u.cur_line >= lines) u.active = false;
                    }
                }
            }
        }
        return;
    }
    if (subch0_m3d) {
        if (method == kM3dMmeCodePtr) {
            const uint64_t off = IsMaxwell3D() ? static_cast<uint64_t>(value)
                                               : (static_cast<uint64_t>(value) * 3u);
            mme_write_offset_ = off < mme_code_ram_.size() ? static_cast<uint32_t>(off)
                                                           : static_cast<uint32_t>(mme_code_ram_.size());
            return;
        }
        if (method == kM3dMmeCodeData) {
            if (mme_write_offset_ < mme_code_ram_.size()) {
                mme_code_ram_[mme_write_offset_++] = value;
                ++stats_.mme_code_words;
                mme_dirty_ = true;
                UpdateFast3dFlags();
                compute_on3d_dirty_ = true;
            }
            return;
        }
        if (method == kM3dMmeBindPtr) {
            mme_bind_ptr_ = value;
            return;
        }
        if (method == kM3dMmeBindData) {
            if (mme_bind_ptr_ < 256u) {
                mme_positions_[mme_bind_ptr_++] = value;
                ++stats_.mme_binds;
                mme_dirty_ = true;
                UpdateFast3dFlags();
                compute_on3d_dirty_ = true;
            }
            return;
        }
    }
    if (!is_compute_subch && method < kNumRegs) {
        regs_[method] = value;
        jit_ctx_.state_dirty_mask |= reg_dirty_bits_[method];
    }

    if (is_compute_subch) {
        if (method == kM3dMmeCodePtr) channels_[cur_channel_].compute_uploaded = true;
        if (method == kM3dMmeBindPtr) channels_[cur_channel_].compute_positions_bound = true;
        if (method == kM3dMmeCodePtr) {
            const uint64_t off = static_cast<uint64_t>(value) * 3u;
            compute_mme_write_offset_ = off < compute_mme_code_ram_.size()
                                            ? static_cast<uint32_t>(off)
                                            : static_cast<uint32_t>(compute_mme_code_ram_.size());
            return;
        }
        if (method == kM3dMmeCodeData) {
            if (compute_mme_write_offset_ < compute_mme_code_ram_.size()) {
                compute_mme_code_ram_[compute_mme_write_offset_++] = value;
                compute_mme_dirty_ = true;
            }
            return;
        }
        if (method == kM3dMmeBindPtr) {
            compute_mme_bind_ptr_ = value;
            return;
        }
        if (method == kM3dMmeBindData) {
            if (compute_mme_bind_ptr_ < 256u) {
                compute_mme_positions_[compute_mme_bind_ptr_++] = value;
                compute_mme_dirty_ = true;
            }
            return;
        }
        if (method == tegra::kM3dBindlessTexCbSlot) {
            compute_tex_cb_index_ = value & 0x1Fu;
            return;
        }
        if (method < 0x800u) {
            compute_regs_[method] = value;
        }
        if (method == kM3dMmeDmaRead || method == kM3dMmeDmaReadFifoed ||
            method == kM3dMmeDmaWrite || method == kM3dMmeDmaReduction || method == kM3dMmeDmaSync) {
            ExecuteMmeDmaOp(method, value, compute_regs_, /*is_compute=*/true);
            return;
        }
        if (method == 0x107u) { // Inline QMD last word
            uint64_t qmd_gpu = 0;
            bool qmd_mapped = false;
            if (gpu_va_fn_ != nullptr) {
                qmd_gpu = ((static_cast<uint64_t>(compute_regs_[0xC6]) << 32) | compute_regs_[0xC7]) << 8;
                bool skip_qmd_ram = false;
                if (qmd_gpu >= 0x100000ull && MayTouchGpuWrittenSsbo(qmd_gpu, 256u)) {
                    const bool defer_guest = (!passes_.empty() || !computes_.empty()) && IsInsideGpuWrittenSsbo(qmd_gpu, 256u);
                    const bool rec = RecordInlineSsboWrite(qmd_gpu, &compute_regs_[0xC8], 256u, defer_guest);
                    skip_qmd_ram = rec && defer_guest;
                    if (skip_qmd_ram && !gpu_copies_.empty()) {
                        NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), qmd_gpu, 256u);
                        qmd_mapped = true;
                    }
                }
                if (!skip_qmd_ram) {
                    if (uint8_t* dst = gpu_va_fn_(qmd_gpu, gpu_va_user_)) {
                        std::memcpy(dst, &compute_regs_[0xC8], 64u * 4u);
                        qmd_mapped = true;
                    }
                }
            }
            const uint32_t ctrl = compute_regs_[0xA7];
            if ((ctrl & (1u << 24)) != 0u || (compute_regs_[0xCC] & (1u << 12)) == 0u) {
                if (qmd_gpu >= 0x100000ull) {
                    SignalComputeQmd(qmd_gpu, 3u, qmd_mapped ? &compute_regs_[0xC8] : nullptr);
                } else {
                    EnqueueComputeQmd(&compute_regs_[0xC8]);
                }
            }
            return;
        }
        if (method == 0xAFu || method == 0xB0u) { // PCAS Launch / QMD Signal
            if (method == 0xAFu && IsMaxwellCompute()) {
                if (compute_regs_[0xAD] != 0 && gpu_va_fn_ != nullptr) {
                    const uint64_t qmd_gpu = static_cast<uint64_t>(compute_regs_[0xAD]) << 8;
                    uint32_t qmd[64];
                    if (const uint8_t* src = gpu_va_fn_(qmd_gpu, gpu_va_user_)) {
                        std::memcpy(qmd, src, sizeof(qmd));
                        if (__builtin_expect(HasDeferredInlineOverlay(qmd_gpu, sizeof(qmd)), 0)) {
                            ApplyDeferredInlineOverlay(qmd_gpu, reinterpret_cast<uint8_t*>(qmd), sizeof(qmd));
                        }
                        EnqueueComputeQmd(qmd);
                    }
                }
                return;
            }
            const bool fire = (method == 0xAFu && (value & 2u) != 0) ||
                              (method == 0xB0u && ((value & 15u) >= 2u));
            if (fire && compute_regs_[0xAD] != 0 && gpu_va_fn_ != nullptr) {
                const uint64_t qmd_gpu = static_cast<uint64_t>(compute_regs_[0xAD]) << 8;
                const uint32_t sig_arg = (method == 0xAFu) ? 3u : value;
                SignalComputeQmd(qmd_gpu, sig_arg);
            }
            return;
        }
        if (method == 0x044u || method == 0x0A5u) {
            MarkComputeBarrier(1u);
            return;
        }
        if (method == 0x087u || method == 0x369u || method == 0x3DDu || method == 0x5A6u) {
            if ((method == 0x087u || method == 0x369u) && (value & 1u) != 0u) shader_cache_invalidated_ = true;
            MarkComputeBarrier(2u);
            return;
        }
        if (method == 0x4A2u || method == 0x4CEu || method == 0x484u || method == 0x4CDu || method == 0x50Au) {
            if (method == 0x484u || method == 0x4CDu || method == 0x50Au) {
                tic_pool_snap_needed_ = true;
                SnapshotActiveTicTscPools(true, false);
            }
            MarkComputeBarrier(3u);
            return;
        }
        if (method == 0x483u || method == 0x4CCu || method == 0x509u) {
            tsc_pool_snap_needed_ = true;
            SnapshotActiveTicTscPools(false, true);
            return;
        }
        if (method == 0x05Au) {
            if ((value & 3u) == 1u) MarkComputeBarrier(4u); // Acquire only (Release/Report does not stall SKED)
            return;
        }
        if (method == kM3dSemReport) {
            ExecuteReportSemaphore(compute_regs_[kM3dSemAddrHi], compute_regs_[kM3dSemAddrLo],
                                   compute_regs_[kM3dSemPayload], value, /*is_3d=*/false);
        }
        return;
    }

m3d_action_fast:
    // Inline constant-buffer upload words (writes directly into guest cbuf memory at regs_[kM3dCbAddr] + regs_[kM3dCbPos])
    if (method >= kM3dCbDataFirst && method <= kM3dCbDataLast) {
        WriteInlineCbufWord(value);
        return;
    }

    // Track Switch 2 native SM86 shader VAs: pipelines[stage].reserved[0..1] at base + 5 (hi8) / + 6 (lo32)
    if (method >= kM3dPipelineBase && method < kM3dPipelineBase + 6 * 0x10) {
        const uint32_t rel = method - kM3dPipelineBase;
        const uint32_t st = rel >> 4;
        const uint32_t word = rel & 0xFu;
        const uint32_t base = kM3dPipelineBase + st * 0x10;
        if (IsMaxwell3D()) {
            if (word == 1 && program_region_va_ >= 0x100000ull) {
                RecordShaderVa(st, program_region_va_ + static_cast<uint64_t>(regs_[base + 1]));
            }
        } else if (word == 6) {
            const uint64_t native_va =
                (static_cast<uint64_t>(regs_[base + 5] & 0xFFu) << 32) | regs_[base + 6];
            if (native_va >= 0x100000ull && (native_va & 0xFFFFFFFFull) != 0) {
                RecordShaderVa(st, native_va);
            }
        }
        return;
    }

    // Track RT[0..7] address/width/height/format/depth/base_layer changes (0x200..0x27F, stride 0x10)
    if (method >= kM3dRt0AddrHi && method < kM3dRt0AddrHi + 8u * 0x10u) {
        const uint32_t word = (method - kM3dRt0AddrHi) & 0xFu;
        if (word == 0u || word == 1u || word == 2u || word == 3u || word == 4u || word == 6u || word == 7u || word == 8u) {
            UpdateActiveRt();
        }
        return;
    }

    switch (method) {
    case kM3dRtControl:
        UpdateActiveRt();
        break;

    case 0x8C4u: // falcon[4] -> ProcessFirmwareCall4 (Maxwell3D shadow_scratch[0] = 1)
        regs_[0xD00u] = 1u;
        break;

    case kM3dProgramRegionLo:
        program_region_va_ = (static_cast<uint64_t>(regs_[kM3dProgramRegionHi]) << 32) | value;
        jit_ctx_.state_dirty_mask |= kDirtyProg;
        break;

    case kM3dTscPoolLo: {
        const uint64_t next_tsc = (static_cast<uint64_t>(regs_[kM3dTscPoolHi] & 0xFFu) << 32) | value;
        if (next_tsc != tsc_pool_va_) {
            tsc_pool_snap_needed_ = true;
            SnapshotActiveTicTscPools(false, true);
        }
        tsc_pool_va_ = next_tsc;
        break;
    }

    case kM3dTicPoolLo: {
        const uint64_t next_tic = (static_cast<uint64_t>(regs_[kM3dTicPoolHi] & 0xFFu) << 32) | value;
        if (next_tic != tic_pool_va_) {
            tic_pool_snap_needed_ = true;
            SnapshotActiveTicTscPools(true, false);
        }
        tic_pool_va_ = next_tic;
        break;
    }

    case kM3dCbBindVs:
    case kM3dCbBindTc:
    case kM3dCbBindTe:
    case kM3dCbBindGs:
    case kM3dCbBindFs: {
        const uint32_t st_idx = (method == kM3dCbBindVs) ? 0u
                              : ((method == kM3dCbBindFs) ? 1u
                              : ((method == kM3dCbBindGs) ? 2u
                              : ((method == kM3dCbBindTe) ? 3u : 4u)));
        BindConstBufferFast(st_idx, value);
        break;
    }

    case kM3dZetaAddrLo: {
        if (__builtin_expect(channel_rt_stale_, 0)) {
            jit_ctx_.state_dirty_mask &= ~kDirtyRt;
            UpdateActiveRt();
        } else {
            FlushActiveRt();
        }
        const uint64_t z_va = (static_cast<uint64_t>(regs_[kM3dZetaAddrHi] & 0xFFu) << 32) | value;
        if (z_va != current_zeta_va_) {
            current_zeta_va_ = z_va;
            if (!passes_.empty() &&
                (passes_.back().draw_count > 0 || passes_.back().clear_depth_on_load ||
                 passes_.back().clear_stencil_on_load || passes_.back().clear_rect_count > 0u)) {
                StartNewPass(false, false);
            } else if (!passes_.empty()) {
                auto& pb = passes_.back();
                pb.zeta_va = ((regs_[tegra::kM3dZetaEnable] & 1u) != 0) ? z_va : 0ull;
                pb.zeta_fmt = (pb.zeta_va != 0ull) ? static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu) : 0u;
                uint32_t zw = 0u, zh = 0u;
                ScaledZetaDims(zw, zh);
                const uint32_t zd_raw = regs_[kM3dZetaDepth];
                const uint32_t zlayers = ((zd_raw >> 16) & 1u) ? 1u : ((zd_raw & 0xFFFFu) > 0u ? (zd_raw & 0xFFFFu) : 1u);
                pb.zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
                pb.zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
                pb.zeta_layers = static_cast<uint16_t>(zlayers <= 8u ? zlayers : 8u);
                pb.zeta_layer = static_cast<uint16_t>(regs_[kM3dZetaLayerOffset] & 0xFFFFu);
                if (pb.rt_va == 0 && pb.zeta_va != 0 && zw >= 16u && zh >= 16u) {
                    pb.width = pb.zeta_width;
                    pb.height = pb.zeta_height;
                }
            }
        }
        break;
    }

    case kM3dZetaLayerOffset: {
        if (__builtin_expect(channel_rt_stale_, 0)) {
            jit_ctx_.state_dirty_mask &= ~kDirtyRt;
            UpdateActiveRt();
        } else {
            FlushActiveRt();
        }
        const uint16_t layer = static_cast<uint16_t>(value & 0xFFFFu);
        if (!passes_.empty() && passes_.back().zeta_layer != layer) {
            if (passes_.back().draw_count > 0 || passes_.back().clear_depth_on_load ||
                passes_.back().clear_stencil_on_load || passes_.back().clear_rect_count > 0u) {
                StartNewPass(false, false);
            } else {
                passes_.back().zeta_layer = layer;
            }
        }
        break;
    }

    case kM3dClearSurface: {
        MarkComputeBarrier(6u);
        if (__builtin_expect(channel_rt_stale_, 0)) {
            jit_ctx_.state_dirty_mask &= ~kDirtyRt;
            UpdateActiveRt();
        } else {
            FlushActiveRt();
        }
        ++stats_.clears;
        wfi_pending_ = false;
        const uint32_t re_ovr = regs_[0x651u];
        const uint32_t re_mode = regs_[0x556u];
        if (re_ovr == 2u || (re_ovr == 0u && re_mode == 0u)) break;
        const bool zeta_en = (regs_[tegra::kM3dZetaEnable] & 1u) != 0;
        const uint32_t clr_layer = (value >> 10) & 0xFFFFu;
        const uint32_t active_z_layer = regs_[kM3dZetaLayerOffset] & 0xFFFFu;
        const uint32_t zd_raw_clr = regs_[kM3dZetaDepth];
        const uint32_t zlayers_clr = ((zd_raw_clr >> 16) & 1u)
                                         ? 1u
                                         : ((zd_raw_clr & 0xFFFFu) > 0u ? (zd_raw_clr & 0xFFFFu) : 1u);
        const uint32_t target_z_layer = active_z_layer + clr_layer;
        const bool clr_z = ((value & 1u) != 0) && zeta_en;
        const bool clr_s = ((value & 2u) != 0) && zeta_en;
        const uint32_t cmask = (value >> 2) & 0xFu;
        // LOAD_OP_CLEAR writes all 4 channels: require full RGBA (0xF) or RGB (0x7) so partial/alpha-only
        // channel clears never wipe untouched color channels via LOAD_OP_CLEAR.
        const bool clr_rgba = (cmask == 0xFu || cmask == 0x7u);
        const uint32_t clr_rt = (value >> 6) & 0xFu;
        // Respect Maxwell3D ClearControl (0x43E): bit 4=use_clear_rect, bit 8=use_scissor, bit 12=use_viewport_clip0.
        bool partial_scissor = false;
        uint32_t rtw = 0, rth = 0;
        (void)ActiveRt0Va(&rtw, &rth);
        uint32_t rx0 = 0u, ry0 = 0u, rx1 = rtw, ry1 = rth;
        const uint32_t cc = regs_[kM3dClearControl];
        const bool use_scissor = ((cc & (1u << 8)) != 0u) && ((regs_[kM3dScissor0Enable] & 1u) != 0u);
        if (use_scissor && rtw >= 16u && rth >= 16u) {
            const uint32_t sc_x0 = regs_[kM3dScissor0Horiz] & 0xFFFFu;
            const uint32_t sc_x1 = (regs_[kM3dScissor0Horiz] >> 16) & 0xFFFFu;
            const uint32_t sc_y0 = regs_[kM3dScissor0Vert] & 0xFFFFu;
            const uint32_t sc_y1 = (regs_[kM3dScissor0Vert] >> 16) & 0xFFFFu;
            if (sc_x0 > rx0) rx0 = sc_x0;
            if (sc_y0 > ry0) ry0 = sc_y0;
            if (sc_x1 < rx1) rx1 = sc_x1;
            if (sc_y1 < ry1) ry1 = sc_y1;
            // Dynamic-resolution RTs can be GOB-padded in Maxwell3D RT width/height (up to 64px x 8px),
            // so a (0,0)-(logical_w,logical_h) scissor covering within 1 GOB of (rtw,rth) is a full clear.
            const uint32_t gob_tol_x = (rtw >= 128u) ? 63u : 0u;
            const uint32_t gob_tol_y = (rth >= 64u) ? 7u : 0u;
            if (sc_x0 > 0u || sc_y0 > 0u || (sc_x1 + gob_tol_x) < rtw || (sc_y1 + gob_tol_y) < rth) {
                partial_scissor = true;
            }
        }
        if ((cc & (1u << 4)) != 0u && rtw >= 16u && rth >= 16u) {
            // ClearRect (0x35B/0x35C = byte offset 0x0D6C/0x0D70 in Maxwell3D): check if smaller than active RT
            const uint32_t cr_x0 = regs_[0x35Bu] & 0xFFFFu;
            const uint32_t cr_x1 = (regs_[0x35Bu] >> 16) & 0xFFFFu;
            const uint32_t cr_y0 = regs_[0x35Cu] & 0xFFFFu;
            const uint32_t cr_y1 = (regs_[0x35Cu] >> 16) & 0xFFFFu;
            if (cr_x0 > rx0) rx0 = cr_x0;
            if (cr_y0 > ry0) ry0 = cr_y0;
            if (cr_x1 < rx1) rx1 = cr_x1;
            if (cr_y1 < ry1) ry1 = cr_y1;
            const uint32_t gob_tol_x = (rtw >= 128u) ? 63u : 0u;
            const uint32_t gob_tol_y = (rth >= 64u) ? 7u : 0u;
            if (cr_x0 > 0u || cr_y0 > 0u || (cr_x1 + gob_tol_x) < rtw || (cr_y1 + gob_tol_y) < rth) {
                partial_scissor = true;
            }
        }
        if (partial_scissor) {
            // Execute partial scissor / ClearRect clears via vkCmdClearAttachments inside the active pass!
            const uint8_t amask = static_cast<uint8_t>(
                ((clr_rgba && clr_rt < 8u) ? 1u : 0u) |
                (clr_z ? 2u : 0u) |
                (clr_s ? 4u : 0u));
            if (amask != 0u && rx1 > rx0 && ry1 > ry0) {
                if (passes_.empty() || passes_.back().draw_count > 0u || passes_.back().clear_rect_count >= 8u) {
                    StartNewPass(false, false);
                }
                if (!passes_.empty() && passes_.back().clear_rect_count < 8u) {
                    auto& cr = passes_.back().clear_rects[passes_.back().clear_rect_count++];
                    cr.x0 = static_cast<uint16_t>(rx0);
                    cr.y0 = static_cast<uint16_t>(ry0);
                    cr.x1 = static_cast<uint16_t>(rx1);
                    cr.y1 = static_cast<uint16_t>(ry1);
                    cr.aspect_mask = amask;
                    cr.rt_index = static_cast<uint8_t>(clr_rt & 7u);
                    cr.stencil = static_cast<uint8_t>(regs_[tegra::kM3dClearStencil] & 0xFFu);
                    cr.base_layer = static_cast<uint8_t>(clr_layer & 0xFFu);
                    std::memcpy(cr.color, &regs_[kM3dClearColor0], sizeof(cr.color));
                    std::memcpy(&cr.depth, &regs_[kM3dClearDepth], sizeof(cr.depth));
                }
            }
            break;
        }
        const bool clr_any_rt = clr_rgba && (clr_rt < 8u) && !partial_scissor && (clr_layer == 0u);
        const bool clr_rt0 = clr_rgba && (clr_rt == 0u) && (current_rt_va_ != 0u) && !partial_scissor && (clr_layer == 0u);
        const bool valid_z_clr_layer = (clr_layer == 0u) || (clr_layer < zlayers_clr && target_z_layer < 64u);
        const bool eff_clr_z = clr_z && !partial_scissor && valid_z_clr_layer;
        const bool eff_clr_s = clr_s && !partial_scissor && valid_z_clr_layer;
        if (!clr_any_rt && !eff_clr_z && !eff_clr_s) break;
        const bool z_clr_other_layer = (eff_clr_z || eff_clr_s) && !clr_any_rt && (target_z_layer != active_z_layer);
        const uint16_t eff_z_layer_u16 = static_cast<uint16_t>(target_z_layer);
        const uint16_t eff_z_layers_u16 = static_cast<uint16_t>(
            std::min<uint32_t>(std::max<uint32_t>(zlayers_clr, target_z_layer + 1u), 8u));
        // Never merge a full LOAD_OP_CLEAR into a pass that already queued partial ClearRectOps:
        // LOAD_OP_CLEAR runs before vkCmdClearAttachments, which would reverse clear ordering and
        // overwrite the full clear inside the stale partial scissor rectangle.
        auto ensure_clear_rt_slot = [&](PassBatch& pb_dst, uint32_t mrt) {
            if (mrt >= 8u) return;
            const uint32_t rtc = regs_[kM3dRtControl];
            const uint32_t idx = ((rtc & 15u) > mrt) ? ((rtc >> (4u + mrt * 3u)) & 7u) : mrt;
            const uint32_t rbase = kM3dRt0AddrHi + idx * 0x10u;
            const uint64_t rva = (static_cast<uint64_t>(regs_[rbase] & 0xFFu) << 32) | regs_[rbase + 1u];
            const uint8_t rf = static_cast<uint8_t>(regs_[rbase + 4u] & 0xFFu);
            if (rva >= 0x100000ull && rf != 0u) {
                if (pb_dst.rt_vas[mrt] == 0ull) pb_dst.rt_vas[mrt] = rva;
                if (pb_dst.rt_fmts[mrt] == 0u) pb_dst.rt_fmts[mrt] = rf;
                if (tegra::IsSrgbRtFormat(rf)) pb_dst.rt_srgb_mask |= static_cast<uint8_t>(1u << mrt);
                if (mrt == 0u && pb_dst.rt_va == 0ull) pb_dst.rt_va = rva;
                if (pb_dst.rt_count < static_cast<uint8_t>(mrt + 1u)) {
                    pb_dst.rt_count = static_cast<uint8_t>(mrt + 1u);
                }
            }
        };
        const bool need_new_clr_pass =
            passes_.empty() || passes_.back().draw_count > 0 || passes_.back().clear_rect_count > 0u ||
            z_clr_other_layer ||
            ((eff_clr_z || eff_clr_s) &&
             (passes_.back().clear_depth_on_load || passes_.back().clear_stencil_on_load) &&
             passes_.back().zeta_layer != eff_z_layer_u16) ||
            ((eff_clr_z || eff_clr_s) && passes_.back().zeta_va != 0ull &&
             current_zeta_va_ != passes_.back().zeta_va);
        if (need_new_clr_pass) {
            StartNewPass(clr_rt0, eff_clr_z);
            if (!passes_.empty()) {
                auto& pb = passes_.back();
                if (clr_any_rt) {
                    ensure_clear_rt_slot(pb, clr_rt);
                    pb.rt_clear_mask |= static_cast<uint8_t>(1u << clr_rt);
                    std::memcpy(pb.rt_clear_colors[clr_rt], &regs_[kM3dClearColor0], sizeof(pb.clear_color));
                    if (clr_rt == 0u) {
                        std::memcpy(pb.clear_color, &regs_[kM3dClearColor0], sizeof(pb.clear_color));
                    }
                }
                if (eff_clr_z || eff_clr_s) {
                    pb.zeta_va = current_zeta_va_;
                    pb.zeta_fmt = static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu);
                    uint32_t zw = 0u, zh = 0u;
                    ScaledZetaDims(zw, zh);
                    pb.zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
                    pb.zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
                    pb.zeta_layers = eff_z_layers_u16;
                    pb.zeta_layer = eff_z_layer_u16;
                    if (z_clr_other_layer) {
                        // Isolate non-zero-layer depth/stencil clears as depth-only passes so unrelated color RTs
                        // cannot shrink the render area or mismatch layer counts.
                        pb.rt_va = 0ull;
                        std::memset(pb.rt_vas, 0, sizeof(pb.rt_vas));
                        pb.rt_count = 0u;
                        pb.clear_on_load = false;
                        pb.rt_clear_mask = 0u;
                        if (zw >= 16u && zh >= 16u) {
                            pb.width = pb.zeta_width;
                            pb.height = pb.zeta_height;
                        }
                    }
                }
                if (eff_clr_s) {
                    pb.clear_stencil_on_load = true;
                    pb.clear_stencil = static_cast<uint8_t>(regs_[tegra::kM3dClearStencil] & 0xFFu);
                }
            }
        } else {
            // Refresh zeta/RT metadata from current regs before merging clears into an empty placeholder pass,
            // because guests write RT0/Zeta width & height (0x202/0x203/0x48A/0x48B) AFTER RT0 Lo / Zeta Lo.
            auto& pb = passes_.back();
            if (current_zeta_va_ != 0 && zeta_en) {
                pb.zeta_va = current_zeta_va_;
                pb.zeta_fmt = static_cast<uint8_t>(regs_[kM3dZetaFormat] & 0xFFu);
                uint32_t zw = 0u, zh = 0u;
                ScaledZetaDims(zw, zh);
                pb.zeta_width = static_cast<uint16_t>(zw <= ParallelRecorder::kMaxRtDimW ? zw : ParallelRecorder::kMaxRtDimW);
                pb.zeta_height = static_cast<uint16_t>(zh <= ParallelRecorder::kMaxRtDimH ? zh : ParallelRecorder::kMaxRtDimH);
                pb.zeta_layers = (eff_clr_z || eff_clr_s)
                                     ? eff_z_layers_u16
                                     : static_cast<uint16_t>(zlayers_clr <= 8u ? zlayers_clr : 8u);
                pb.zeta_layer = (eff_clr_z || eff_clr_s)
                                    ? eff_z_layer_u16
                                    : static_cast<uint16_t>(active_z_layer);
                if (pb.rt_va == 0 && zw >= 16u && zh >= 16u) {
                    pb.width = pb.zeta_width;
                    pb.height = pb.zeta_height;
                }
            } else if (!zeta_en) {
                pb.zeta_va = 0ull;
                pb.zeta_fmt = 0u;
            }
            if (clr_rt0) {
                pb.clear_on_load = true;
            }
            if (clr_any_rt) {
                ensure_clear_rt_slot(pb, clr_rt);
                pb.rt_clear_mask |= static_cast<uint8_t>(1u << clr_rt);
                std::memcpy(pb.rt_clear_colors[clr_rt], &regs_[kM3dClearColor0], sizeof(pb.clear_color));
                if (clr_rt == 0u) {
                    std::memcpy(pb.clear_color, &regs_[kM3dClearColor0], sizeof(pb.clear_color));
                }
            }
            if (eff_clr_z) {
                pb.clear_depth_on_load = true;
                std::memcpy(&pb.clear_depth, &regs_[kM3dClearDepth], sizeof(pb.clear_depth));
            }
            if (eff_clr_s) {
                pb.clear_stencil_on_load = true;
                pb.clear_stencil = static_cast<uint8_t>(regs_[tegra::kM3dClearStencil] & 0xFFu);
            }
            if (clr_any_rt || eff_clr_z || eff_clr_s) {
                uint8_t msx = 0u, msy = 0u;
                MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
                if (clr_any_rt && clr_rt < pb.rt_count && clr_rt < 8u) {
                    const uint64_t rva = (clr_rt == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[clr_rt];
                    if (rva >= 0x100000ull) {
                        const bool is_lin = ((pb.rt_linear_mask >> clr_rt) & 1u) != 0u;
                        RecordMsaaSurface(rva, is_lin ? 0u : msx, is_lin ? 0u : msy);
                        const uint64_t span = PassRtSpanBytes(pb);
                        const uint64_t end_va = (span > 0ull) ? (rva + span) : rva;
                        RecordRecentRtVa(rva, end_va);
                    }
                }
                if ((eff_clr_z || eff_clr_s) && pb.zeta_va >= 0x100000ull) {
                    const bool z_lin = ((regs_[kM3dZetaTileMode] >> 12) & 1u) != 0u;
                    RecordMsaaSurface(pb.zeta_va, z_lin ? 0u : msx, z_lin ? 0u : msy);
                    RecordRecentRtVa(pb.zeta_va);
                }
            }
        }
        // Mirror whole-surface unconditional full-RGBA zero RT clears into any overlapping GPU SSBOs
        // (zero-cost no-op when no GPU buffer aliases this RT address). Require exact whole-target
        // coverage (surface clip, scissor, no clear rect / viewport clip, full render area) and
        // zero tiling-padding bytes so neighboring SSBOs can never be clobbered.
        if (clr_any_rt && cmask == 0xFu && !partial_scissor && clr_layer == 0u &&
            ((cc & ((1u << 4) | (1u << 12))) == 0u) &&
            ((re_ovr == 1u) || (re_ovr == 0u && re_mode == 1u)) &&
            regs_[kM3dClearColor0] == 0u && regs_[kM3dClearColor0 + 1u] == 0u &&
            regs_[kM3dClearColor0 + 2u] == 0u && regs_[kM3dClearColor0 + 3u] == 0u &&
            !passes_.empty() && gpu_copies_.size() < 4096u) {
            const uint32_t rtc0 = regs_[kM3dRtControl];
            const uint32_t ridx = (rtc0 != 0u) ? ((rtc0 >> (4u + clr_rt * 3u)) & 7u) : clr_rt;
            const uint32_t rbase = kM3dRt0AddrHi + ridx * 0x10u;
            const uint64_t rva = (static_cast<uint64_t>(regs_[rbase] & 0xFFu) << 32) | regs_[rbase + 1u];
            const uint32_t rw = regs_[rbase + 2u];
            const uint32_t rh = regs_[rbase + 3u];
            const uint8_t rfmt = static_cast<uint8_t>(regs_[rbase + 4u] & 0xFFu);
            const uint32_t rmem = regs_[rbase + 5u];
            const uint32_t rarr = regs_[rbase + 6u];
            const uint32_t rdepth = (rarr & 0xFFFFu) > 0u ? (rarr & 0xFFFFu) : 1u;
            const bool rvol = ((rarr >> 16) & 1u) != 0u;
            const bool rlin = ((rmem >> 12) & 1u) != 0u;
            uint8_t msx = 0u, msy = 0u;
            if (!rlin) MsaaSamplesLog2(regs_[kM3dAntiAliasSamplesMode], msx, msy);
            const uint32_t lw = (!rlin && msx != 0u && rw > 0u) ? ((rw >> msx) > 0u ? (rw >> msx) : 1u) : rw;
            const uint32_t lh = (!rlin && msy != 0u && rh > 0u) ? ((rh >> msy) > 0u ? (rh >> msy) : 1u) : rh;
            const uint32_t bpp = tegra::RtFormatBpp(rfmt);
            const uint32_t clip_w = (regs_[kM3dSurfaceClipX] >> 16) & 0xFFFFu;
            const uint32_t clip_h = (regs_[kM3dSurfaceClipY] >> 16) & 0xFFFFu;
            const bool clip_covers =
                (clip_w == 0u || clip_w >= lw) && (clip_h == 0u || clip_h >= lh);
            bool exact_scissor_covers = true;
            if (use_scissor) {
                const bool lower_left = (regs_[kM3dWindowOrigin] & 1u) != 0u;
                const int64_t ch = (clip_h != 0u) ? static_cast<int64_t>(clip_h) : static_cast<int64_t>(lh);
                const uint32_t sx0 = regs_[kM3dScissor0Horiz] & 0xFFFFu;
                const uint32_t sx1 = (regs_[kM3dScissor0Horiz] >> 16) & 0xFFFFu;
                const int64_t sy0_raw = static_cast<int64_t>(regs_[kM3dScissor0Vert] & 0xFFFFu);
                const int64_t sy1_raw = static_cast<int64_t>((regs_[kM3dScissor0Vert] >> 16) & 0xFFFFu);
                const int64_t min_y = lower_left ? (ch - sy1_raw) : sy0_raw;
                const int64_t max_y = lower_left ? (ch - sy0_raw) : sy1_raw;
                exact_scissor_covers =
                    (sx0 == 0u && sx1 >= lw && min_y <= 0 && max_y >= static_cast<int64_t>(lh));
            }
            const bool area_covers = (passes_.back().width >= lw && passes_.back().height >= lh);
            const uint32_t bh_gobs = 1u << ((rmem >> 4) & 7u);
            const size_t rt_bytes = !rlin ? BlockLinearSize(rw, rh, bpp, bh_gobs) : 0u;
            const size_t pixel_bytes = static_cast<size_t>(rw) * rh * bpp;
            const bool all_bytes_are_pixels = (!rlin && pixel_bytes > 0u && rt_bytes == pixel_bytes);
            if (rva >= 0x100000ull && !rvol && rdepth <= 1u && rw > 0u && rh > 0u && bpp > 0u &&
                clip_covers && exact_scissor_covers && area_covers && all_bytes_are_pixels &&
                rt_bytes >= 4u && rt_bytes <= 64ull * 1024 * 1024 &&
                (MayTouchGpuWrittenSsbo(rva, rt_bytes) || !computes_.empty() || !draws_.empty())) {
                    GpuCopyPacket zp{};
                    zp.kind = GpuCopyKind::DmaBufferClear;
                    zp.before_pass_index = static_cast<uint32_t>(passes_.size() - 1u);
                    zp.before_compute_index = static_cast<uint32_t>(computes_.size());
                    zp.dst_va = rva;
                    zp.copy_bytes = static_cast<uint32_t>(rt_bytes);
                zp.clear_value = 0u;
                gpu_copies_.push_back(zp);
            }
        }
        break;
    }

    case kM3dSetZpassPixelCount: {
        const bool en = (value & 1u) != 0u;
        zpass_ever_set_ = true;
        if (zpass_enabled_ && !en) {
            FlushOpenOccSpan();
        }
        zpass_enabled_ = en;
        break;
    }

    case kM3dClearReportValue: {
        // TYPE == 0x01 resets ZPASS_PIXEL_CNT / ZPASS_PIXEL_CNT64 hardware counter.
        if ((value & 0xFFu) == 0x01u) {
            FlushOpenOccSpan();
            zpass_acc_first_span_ = static_cast<uint32_t>(occ_spans_.size());
            zpass_cleared_this_frame_ = true;
        }
        break;
    }

    case 0x044u: // WAIT_FOR_IDLE
    case 0x0A5u: // WAIT_FOR_IDLE_SCG_TYPE
        MarkComputeBarrier(1u);
        break;
    case 0x087u: // INVALIDATE_SHADER_CACHES
    case 0x369u: // INVALIDATE_SHADER_CACHES_NO_WFI
        if ((value & 1u) != 0u) shader_cache_invalidated_ = true;
        MarkComputeBarrier(2u);
        break;
    case 0x3DDu: // INVALIDATE_TEXTURE_DATA_CACHE
    case 0x4A2u: // INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI
    case 0x4CEu: // INVALIDATE_TEXTURE_DATA_CACHE_LINES (pixel data, not TIC header)
        MarkComputeBarrier(3u);
        break;
    case 0x484u: // INVALIDATE_TEXTURE_HEADER_CACHE
    case 0x4CDu: // INVALIDATE_TEXTURE_HEADER_CACHE_LINES
    case 0x50Au: // INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI
        tic_pool_snap_needed_ = true;
        SnapshotActiveTicTscPools(true, false);
        MarkComputeBarrier(3u);
        break;
    case 0x483u: // INVALIDATE_SAMPLER_CACHE
    case 0x4CCu: // INVALIDATE_SAMPLER_CACHE_LINES
    case 0x509u: // INVALIDATE_SAMPLER_CACHE_NO_WFI
        tsc_pool_snap_needed_ = true;
        SnapshotActiveTicTscPools(false, true);
        break;
    case 0x05Au: // REPORT_SEMAPHORE_EXECUTE
        if ((value & 3u) == 1u) MarkComputeBarrier(4u);
        break;

    case kM3dSemReport: {
        ExecuteReportSemaphore(regs_[kM3dSemAddrHi], regs_[kM3dSemAddrLo],
                               regs_[kM3dSemPayload], value, /*is_3d=*/true);
        break;
    }

    case kM3dVertexCount:
        regs_[kM3dIndexCount] = 0;
        break;
    case kM3dIndexCount:
        regs_[kM3dVertexCount] = 0;
        break;

    case kM3dIndex32Subseq:
    case kM3dIndex16Subseq:
    case kM3dIndex8Subseq: {
        ++jit_ctx_.cur_instance_idx;
        const uint32_t vcnt = (value >> 16) & 0xFFFu;
        const uint32_t ifirst = value & 0xFFFFu;
        const uint32_t topo = (value >> 28) & 0xFu;
        if (!draws_.empty() && !passes_.empty() &&
            draws_.back().pass_index == passes_.back().pass_index &&
            draws_.back().vertex_count == (vcnt > 0 ? vcnt : 3u) &&
            draws_.back().first_vertex == ifirst &&
            draws_.back().topology == topo) {
            ++draws_.back().instance_count;
            break;
        }
        ++stats_.direct_draws;
        regs_[kM3dIndexFirst] = ifirst;
        regs_[kM3dIndexCount] = vcnt;
        regs_[kM3dIndexFormat] = (method == kM3dIndex32Subseq) ? 2u : (method == kM3dIndex16Subseq ? 1u : 0u);
        regs_[kM3dDrawBegin] = topo;
        EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
        regs_[kM3dVertexCount] = 0;
        regs_[kM3dIndexCount] = 0;
        break;
    }

    case kM3dIndex32First:
    case kM3dIndex16First:
    case kM3dIndex8First: {
        jit_ctx_.cur_instance_idx = 0;
        jit_ctx_.cur_draw_subsequent = 0u;
        ++stats_.direct_draws;
        regs_[kM3dIndexFirst] = value & 0xFFFFu;
        const uint32_t vcnt = (value >> 16) & 0xFFFu;
        regs_[kM3dIndexCount] = vcnt;
        regs_[kM3dIndexFormat] = (method == kM3dIndex32First) ? 2u : (method == kM3dIndex16First ? 1u : 0u);
        regs_[kM3dDrawBegin] = (value >> 28) & 0xFu;
        EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
        regs_[kM3dVertexCount] = 0;
        regs_[kM3dIndexCount] = 0;
        break;
    }

    case kM3dDrawBegin: {
        const uint32_t inst_id = (value >> 26) & 3u;
        if (inst_id == 0u) {
            jit_ctx_.cur_instance_idx = 0;
            jit_ctx_.cur_draw_subsequent = 0u;
        } else if (inst_id == 1u) {
            ++jit_ctx_.cur_instance_idx;
            jit_ctx_.cur_draw_subsequent = 1u;
        } else {
            jit_ctx_.cur_draw_subsequent = 0u;
        }
        break;
    }

    case kM3dDrawEnd:
    case kM3dDrawInlineIndex: {
        // GPU-indirect indexed macros (kind==2, e.g. m=0xe50) must stay indexed even when the
        // CPU-side indirect indexCount is 0 (written/compacted on GPU before vkCmdDrawIndexedIndirect).
        const bool indexed = (method == kM3dDrawEnd &&
                              (regs_[kM3dIndexCount] > 0 || pending_indirect_kind_ == 2u));
        uint32_t vcnt = 3u;
        if (indexed && regs_[kM3dIndexCount] > 0) {
            vcnt = regs_[kM3dIndexCount];
        } else if (pending_indirect_kind_ != 0u) {
            vcnt = 0u;
        } else if (regs_[kM3dVertexCount] > 0) {
            vcnt = regs_[kM3dVertexCount];
        }
        if (pending_indirect_kind_ == 0u && (vcnt == 0 || vcnt > 1048576u)) vcnt = 3u;
        if (jit_ctx_.cur_draw_subsequent != 0u &&
            jit_ctx_.state_dirty_mask == 0u &&
            pending_indirect_kind_ == 0u &&
            !draws_.empty() && !passes_.empty() &&
            draws_.back().pass_index == passes_.back().pass_index &&
            draws_.back().vertex_count == vcnt &&
            ((draws_.back().draw_flags & 1u) != 0u) == indexed) {
            ++draws_.back().instance_count;
            jit_ctx_.cur_draw_subsequent = 0u;
            regs_[kM3dVertexCount] = 0;
            regs_[kM3dIndexCount] = 0;
            break;
        }
        ++stats_.direct_draws;
        EmitDrawPacket(vcnt, 1, indexed);
        jit_ctx_.cur_draw_subsequent = 0u;
        regs_[kM3dVertexCount] = 0;
        regs_[kM3dIndexCount] = 0;
        break;
    }

    case kAmpereRootTableSelect:
        root_table_sel_ = value & 7u;
        root_table_off_ = (value >> 8) & 0xFFu;
        break;

    case kAmpereRootTableLoad:
        LoadAmpereRootWord(value);
        break;

    case kAmpereDrawTopology:
        regs_[kM3dDrawBegin] = AmpereToMaxwellTopology(value);
        break;

    case kAmpereDrawFirstIndex:
        regs_[kM3dIndexFirst] = value;
        break;

    case kAmpereDrawFirstVertex: {
        const uint32_t fv = (pending_fifo_indirect_gva_ != 0ull && value == cur_fifo_bv_sentinel_) ? 0u : value;
        regs_[kAmpereDrawFirstVertex] = fv;
        regs_[kM3dVertexFirst] = fv;
        break;
    }

    case kAmpereDrawIndexCount:
    case kAmpereDrawVertexCount:
        KickAmpereDraw(method == kAmpereDrawIndexCount, value);
        break;

    default:
        // NX2 MME macro calls (method >= 0xE00; even addresses start a macro call)
        if (subchannel == 0 && method >= kM3dMacroBase && (method & 1u) == 0) {
            ExecuteMacroCall(method, &value, 1);
        }
        break;
    }
}


void Stage1FrontEnd::KickAmpereDraw(bool indexed, uint32_t v) {
    regs_[indexed ? kM3dIndexCount : kM3dVertexCount] = v;
    regs_[indexed ? kM3dVertexCount : kM3dIndexCount] = 0u;
    jit_ctx_.cur_instance_idx = 0u;
    jit_ctx_.cur_draw_subsequent = 0u;
    InvalidateSubseqFold();
    const uint64_t ind_gva = pending_fifo_indirect_gva_;
    const uint64_t ind_cnt_gva = (ind_gva != 0ull) ? pending_fifo_indirect_count_gva_ : 0ull;
    const uint32_t fifo_bv = (ind_gva != 0ull) ? pending_fifo_hle_bv_off_ : UINT32_MAX;
    const uint32_t fifo_bi = (ind_gva != 0ull) ? pending_fifo_hle_bi_off_ : UINT32_MAX;
    if (ind_gva != 0ull && regs_[kM3dGlobalBaseInstance] == cur_fifo_bi_sentinel_) {
        regs_[kM3dGlobalBaseInstance] = 0u;
    }
    ClearPendingFifoIndirect();
    const uint32_t icnt =
        (ind_gva != 0ull)
            ? 1u
            : (((regs_[kAmpereDrawCtrl] & 0x200u) != 0u) ? regs_[kAmpereDrawInstCount] : 1u);
    if (ind_gva == 0ull && (v == 0u || icnt == 0u)) {
        return;
    }
    ++stats_.direct_draws;
    const uint64_t prev_cnt = pending_indirect_count_gva_;
    const uint32_t prev_bank = pending_hle_cb_bank_;
    const uint32_t prev_bv = pending_hle_bv_off_;
    const uint32_t prev_bi = pending_hle_bi_off_;
    if (ind_cnt_gva != 0ull) pending_indirect_count_gva_ = ind_cnt_gva;
    if (fifo_bv != UINT32_MAX || fifo_bi != UINT32_MAX) {
        pending_hle_cb_bank_ = 17u;
        pending_hle_bv_off_ = fifo_bv;
        pending_hle_bi_off_ = fifo_bi;
    }
    EmitDrawPacket(ind_gva != 0ull ? 0u : v, icnt, indexed, ind_gva);
    if (ind_cnt_gva != 0ull) pending_indirect_count_gva_ = prev_cnt;
    if (fifo_bv != UINT32_MAX || fifo_bi != UINT32_MAX) {
        pending_hle_cb_bank_ = prev_bank;
        pending_hle_bv_off_ = prev_bv;
        pending_hle_bi_off_ = prev_bi;
    }
    regs_[kM3dVertexCount] = 0;
    regs_[kM3dIndexCount] = 0;
}

[[gnu::noinline]] bool Stage1FrontEnd::TryFastM3dActionSlow(uint32_t m, uint32_t v) {
    if (m == kAmpereRootTableSelect) {
        regs_[m] = v;
        root_table_sel_ = v & 7u;
        root_table_off_ = (v >> 8) & 0xFFu;
        return true;
    }
    if (m == kAmpereRootTableLoad) {
        regs_[m] = v;
        LoadAmpereRootWord(v);
        return true;
    }
    if (m == kM3dDrawEnd) {
        regs_[kM3dDrawEnd] = v;
        const bool indexed = (regs_[kM3dIndexCount] > 0 || pending_indirect_kind_ == 2u);
        uint32_t vcnt = 3u;
        if (indexed && regs_[kM3dIndexCount] > 0) {
            vcnt = regs_[kM3dIndexCount];
        } else if (pending_indirect_kind_ != 0u) {
            vcnt = 0u;
        } else if (regs_[kM3dVertexCount] > 0) {
            vcnt = regs_[kM3dVertexCount];
        }
        if (pending_indirect_kind_ == 0u && (vcnt == 0 || vcnt > 1048576u)) vcnt = 3u;
        if (jit_ctx_.cur_draw_subsequent != 0u &&
            jit_ctx_.state_dirty_mask == 0u &&
            pending_indirect_kind_ == 0u &&
            !draws_.empty() && !passes_.empty() &&
            draws_.back().pass_index == passes_.back().pass_index &&
            draws_.back().vertex_count == vcnt &&
            ((draws_.back().draw_flags & 1u) != 0u) == indexed) {
            ++draws_.back().instance_count;
        } else {
            ++stats_.direct_draws;
            EmitDrawPacket(vcnt, 1, indexed);
        }
        jit_ctx_.cur_draw_subsequent = 0u;
        regs_[kM3dVertexCount] = 0;
        regs_[kM3dIndexCount] = 0;
        return true;
    }
    if (m == kAmpereDrawIndexCount || m == kAmpereDrawVertexCount) {
        regs_[m] = v;
        KickAmpereDraw(m == kAmpereDrawIndexCount, v);
        return true;
    }
    if (m >= kM3dIndex32First && m <= kM3dIndex8Subseq) {
        regs_[m] = v;
        if (m >= kM3dIndex32Subseq) {
            ++jit_ctx_.cur_instance_idx;
            const uint32_t vcnt = (v >> 16) & 0xFFFu;
            const uint32_t ifirst = v & 0xFFFFu;
            const uint32_t topo = (v >> 28) & 0xFu;
            if (!draws_.empty() && !passes_.empty() &&
                draws_.back().pass_index == passes_.back().pass_index &&
                draws_.back().vertex_count == (vcnt > 0 ? vcnt : 3u) &&
                draws_.back().first_vertex == ifirst &&
                draws_.back().topology == topo) {
                ++draws_.back().instance_count;
                return true;
            }
            ++stats_.direct_draws;
            regs_[kM3dIndexFirst] = ifirst;
            regs_[kM3dIndexCount] = vcnt;
            regs_[kM3dIndexFormat] = (m == kM3dIndex32Subseq) ? 2u : (m == kM3dIndex16Subseq ? 1u : 0u);
            regs_[kM3dDrawBegin] = topo;
            EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
            regs_[kM3dVertexCount] = 0;
            regs_[kM3dIndexCount] = 0;
            return true;
        }
        jit_ctx_.cur_instance_idx = 0;
        jit_ctx_.cur_draw_subsequent = 0u;
        ++stats_.direct_draws;
        regs_[kM3dIndexFirst] = v & 0xFFFFu;
        const uint32_t vcnt = (v >> 16) & 0xFFFu;
        regs_[kM3dIndexCount] = vcnt;
        regs_[kM3dIndexFormat] = (m == kM3dIndex32First) ? 2u : (m == kM3dIndex16First ? 1u : 0u);
        regs_[kM3dDrawBegin] = (v >> 28) & 0xFu;
        EmitDrawPacket(vcnt > 0 ? vcnt : 3u, 1, true);
        regs_[kM3dVertexCount] = 0;
        regs_[kM3dIndexCount] = 0;
        return true;
    }
    if (m == 0x044u || m == 0x0A5u) {
        regs_[m] = v;
        MarkComputeBarrier(1u);
        return true;
    }
    if (m == 0x087u || m == 0x369u) {
        regs_[m] = v;
        if ((v & 1u) != 0u) shader_cache_invalidated_ = true;
        MarkComputeBarrier(2u);
        return true;
    }
    if (m == 0x3DDu || m == 0x4A2u || m == 0x4CEu || m == 0x484u || m == 0x4CDu || m == 0x50Au) {
        regs_[m] = v;
        if (m == 0x484u || m == 0x4CDu || m == 0x50Au) {
            tic_pool_snap_needed_ = true;
            SnapshotActiveTicTscPools(true, false);
        }
        MarkComputeBarrier(3u);
        return true;
    }
    if (m == 0x483u || m == 0x4CCu || m == 0x509u) {
        regs_[m] = v;
        tsc_pool_snap_needed_ = true;
        SnapshotActiveTicTscPools(false, true);
        return true;
    }
    if (m == kM3dMmeDmaReadFifoed || m == kM3dMmeDmaRead) {
        ExecuteMmeDmaOp(m, v, regs_, /*is_compute=*/false);
        return true;
    }
    if (m == 0x05Au) {
        regs_[0x05Au] = v;
        if ((v & 3u) == 1u) MarkComputeBarrier(4u);
        return true;
    }
    if (m == 0x004u) {
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v) << 32);
        return true;
    }
    if (m == 0x005u) {
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFF00000000ull) | v;
        return true;
    }
    if (m == 0x006u) {
        pull_sem_payload_ = v;
        return true;
    }
    if (m == 0x009u || m == 0x00Bu || m == 0x00Du) {
        MarkComputeBarrier(5u);
        return true;
    }
    if (m == 0x01Eu) {
        MarkComputeBarrier(5u);
        wfi_pending_ = true;
        return true;
    }
    if (m == 0x017u) {
        amp_sem_addr_ = (amp_sem_addr_ & ~0xFFFFFFFFull) | (v & ~3u);
        return true;
    }
    if (m == 0x018u) {
        amp_sem_addr_ = (amp_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v & 0x1FFFFFFu) << 32);
        return true;
    }
    if (m == 0x019u) {
        amp_sem_payload_ = (amp_sem_payload_ & ~0xFFFFFFFFull) | v;
        return true;
    }
    if (m == 0x01Au) {
        amp_sem_payload_ = (amp_sem_payload_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v) << 32);
        return true;
    }
    if (m == 0x01Bu) {
        if (IsMaxwell3D()) {
            ReleaseSemaphore(pull_sem_addr_, v, false);
        } else {
            ExecuteAmpereSemExecute(v);
        }
        return true;
    }
    return false;
}

[[gnu::noinline]] bool Stage1FrontEnd::TryFastComputeAction(uint32_t m, uint32_t v) {
    if (m == 0x6Du) {
        return TryFastUpload0x6d(1u, v);
    }
    if (m >= 0x60u && m <= 0x64u) {
        compute_regs_[m] = v;
        auto& up = upload_[1];
        if (m == 0x60u) up.line_len = v;
        else if (m == 0x61u) up.line_count = v;
        else if (m == 0x62u) up.dst_addr = (up.dst_addr & 0xFFFFFFFFull) | (static_cast<uint64_t>(v) << 32);
        else if (m == 0x63u) up.dst_addr = (up.dst_addr & 0xFFFFFFFF00000000ull) | v;
        else up.dst_pitch = v;
        return true;
    }
    switch (m) {
    case 0x004u:
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v) << 32);
        return true;
    case 0x005u:
        pull_sem_addr_ = (pull_sem_addr_ & 0xFFFFFFFF00000000ull) | v;
        return true;
    case 0x006u:
        pull_sem_payload_ = v;
        return true;
    case 0x007u: {
        const uint32_t op = v & 0x1Fu;
        if (op == 2u) {
            const auto point = (v & (1u << 20)) != 0u
                                   ? ReleasePoint::InputsConsumed : ReleasePoint::Completion;
            wfi_pending_ = false;
            ReleaseSemaphore(pull_sem_addr_, pull_sem_payload_, (v & (1u << 24)) == 0u, point);
        } else if (op == 0x10u) {
            const auto point = (v & (1u << 20)) != 0u
                                   ? ReleasePoint::InputsConsumed : ReleasePoint::Completion;
            const uint32_t red_op = MapHostDmaReductionOp((v >> 27) & 0xFu);
            const bool is_signed = ((v >> 31) & 1u) == 0u;
            uint32_t cur = 0u;
            SemaphoreWord(pull_sem_addr_, &cur);
            wfi_pending_ = false;
            ReleaseSemaphore(pull_sem_addr_, ReduceSemaphoreValue(red_op, is_signed, cur, pull_sem_payload_),
                             (v & (1u << 24)) == 0u, point);
        } else if (op == 1u || op == 4u || op == 8u) {
            uint8_t acq_prod = kProdNone;
            bool acq_need_cs_bar = false;
            if (!AcquireMet(pull_sem_addr_, op, pull_sem_payload_, &acq_prod, nullptr, false, &acq_need_cs_bar)) {
                MarkComputeBarrier(4u);
                ChannelState& ch = channels_[cur_channel_];
                ch.suspended = true;
                ch.acq_addr = pull_sem_addr_;
                ch.acq_op = op;
                ch.acq_value = pull_sem_payload_;
                ch.acq_is_64b = false;
                ch.cpu_poll_generation = 0;
                suspend_now_ = true;
            } else if (acq_prod != kProdNone) {
                if (acq_need_cs_bar) MarkComputeBarrier(4u);
                channels_[cur_channel_].producer_mask |= static_cast<uint8_t>(acq_prod | kProdCrossChannelAcq);
            }
        }
        return true;
    }
    case 0x009u:
    case 0x00Bu:
    case 0x00Du:
        MarkComputeBarrier(5u);
        return true;
    case 0x01Eu:
        MarkComputeBarrier(5u);
        wfi_pending_ = true;
        return true;
    case 0x017u:
        amp_sem_addr_ = (amp_sem_addr_ & ~0xFFFFFFFFull) | (v & ~3u);
        return true;
    case 0x018u:
        amp_sem_addr_ = (amp_sem_addr_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v & 0x1FFFFFFu) << 32);
        return true;
    case 0x019u:
        amp_sem_payload_ = (amp_sem_payload_ & ~0xFFFFFFFFull) | v;
        return true;
    case 0x01Au:
        amp_sem_payload_ = (amp_sem_payload_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(v) << 32);
        return true;
    case 0x01Bu:
        if (IsMaxwell3D()) {
            ReleaseSemaphore(pull_sem_addr_, v, false);
        } else {
            ExecuteAmpereSemExecute(v);
        }
        return true;
    case 0x044u:
    case 0x0A5u:
        compute_regs_[m] = v;
        MarkComputeBarrier(1u);
        return true;
    case 0x05Au:
        compute_regs_[0x05Au] = v;
        if ((v & 3u) == 1u) MarkComputeBarrier(4u);
        return true;
    case 0x087u:
    case 0x369u:
    case 0x3DDu:
    case 0x5A6u:
        compute_regs_[m] = v;
        if ((m == 0x087u || m == 0x369u) && (v & 1u) != 0u) shader_cache_invalidated_ = true;
        MarkComputeBarrier(2u);
        return true;
    case 0x4A2u:
    case 0x4CEu:
    case 0x484u:
    case 0x4CDu:
    case 0x50Au:
        compute_regs_[m] = v;
        if (m != 0x4A2u && m != 0x4CEu) {
            tic_pool_snap_needed_ = true;
            SnapshotActiveTicTscPools(true, false);
        }
        MarkComputeBarrier(3u);
        return true;
    case 0x483u:
    case 0x4CCu:
    case 0x509u:
        compute_regs_[m] = v;
        tsc_pool_snap_needed_ = true;
        SnapshotActiveTicTscPools(false, true);
        return true;
    case 0x0AFu:
    case 0x0B0u: {
        compute_regs_[m] = v;
        if (m == 0x0AFu && IsMaxwellCompute()) {
            if (compute_regs_[0xAD] != 0 && gpu_va_fn_ != nullptr) {
                const uint64_t qmd_gpu = static_cast<uint64_t>(compute_regs_[0xAD]) << 8;
                if (__builtin_expect(raw_capture_active_, 0)) NoteRawCaptureReadRange(qmd_gpu, 256u);
                uint32_t qmd[64];
                if (const uint8_t* src = gpu_va_fn_(qmd_gpu, gpu_va_user_)) {
                    std::memcpy(qmd, src, sizeof(qmd));
                    if (__builtin_expect(HasDeferredInlineOverlay(qmd_gpu, sizeof(qmd)), 0)) {
                        ApplyDeferredInlineOverlay(qmd_gpu, reinterpret_cast<uint8_t*>(qmd), sizeof(qmd));
                    }
                    EnqueueComputeQmd(qmd);
                }
            }
            return true;
        }
        const bool fire = (m == 0x0AFu && (v & 2u) != 0u) ||
                          (m == 0x0B0u && ((v & 15u) >= 2u));
        if (fire && compute_regs_[0xAD] != 0 && gpu_va_fn_ != nullptr) {
            const uint64_t qmd_gpu = static_cast<uint64_t>(compute_regs_[0xAD]) << 8;
            const uint32_t sig_arg = (m == 0x0AFu) ? 3u : v;
            SignalComputeQmd(qmd_gpu, sig_arg);
        }
        return true;
    }
    case 0x107u: {
        compute_regs_[0x107u] = v;
        uint64_t qmd_gpu = 0;
        bool qmd_mapped = false;
        if (gpu_va_fn_ != nullptr) {
            qmd_gpu = ((static_cast<uint64_t>(compute_regs_[0xC6]) << 32) | compute_regs_[0xC7]) << 8;
            bool skip_qmd_ram = false;
            if (qmd_gpu >= 0x100000ull && MayTouchGpuWrittenSsbo(qmd_gpu, 256u)) {
                const bool defer_guest = (!passes_.empty() || !computes_.empty()) && IsInsideGpuWrittenSsbo(qmd_gpu, 256u);
                const bool rec = RecordInlineSsboWrite(qmd_gpu, &compute_regs_[0xC8], 256u, defer_guest);
                skip_qmd_ram = rec && defer_guest;
                if (skip_qmd_ram && !gpu_copies_.empty()) {
                    NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), qmd_gpu, 256u);
                    qmd_mapped = true;
                }
            }
            if (!skip_qmd_ram) {
                if (uint8_t* dst = gpu_va_fn_(qmd_gpu, gpu_va_user_)) {
                    std::memcpy(dst, &compute_regs_[0xC8], 64u * 4u);
                    qmd_mapped = true;
                }
            }
        }
        const uint32_t ctrl = compute_regs_[0xA7];
        if ((ctrl & (1u << 24)) != 0u || (compute_regs_[0xCC] & (1u << 12)) == 0u) {
            if (qmd_gpu >= 0x100000ull) {
                SignalComputeQmd(qmd_gpu, 3u, qmd_mapped ? &compute_regs_[0xC8] : nullptr);
            } else {
                EnqueueComputeQmd(&compute_regs_[0xC8]);
            }
        }
        return true;
    }
    case kM3dSemReport: {
        compute_regs_[kM3dSemReport] = v;
        ExecuteReportSemaphore(compute_regs_[kM3dSemAddrHi], compute_regs_[kM3dSemAddrLo],
                               compute_regs_[kM3dSemPayload], v, /*is_3d=*/false);
        return true;
    }
    default:
        return false;
    }
}


} // namespace mariachii::gpu
