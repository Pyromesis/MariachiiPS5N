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

    if (__builtin_expect(subchannel < 8u &&
            ((subch_class_[subchannel] & 0xFFu) == 0x2Du || (subchannel == 3u && subch_class_[3] == 0u) ||
             (subch_class_[subchannel] & 0xFFu) == 0xB5u || (subchannel == 4u && subch_class_[4] == 0u)), 0)) {
        WriteFermi2dDmaMethod(method, value, subchannel);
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
                pb.zeta_width = static_cast<uint16_t>(zw <= frame_limits::kMaxRtDimW ? zw : frame_limits::kMaxRtDimW);
                pb.zeta_height = static_cast<uint16_t>(zh <= frame_limits::kMaxRtDimH ? zh : frame_limits::kMaxRtDimH);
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
                    pb.zeta_width = static_cast<uint16_t>(zw <= frame_limits::kMaxRtDimW ? zw : frame_limits::kMaxRtDimW);
                    pb.zeta_height = static_cast<uint16_t>(zh <= frame_limits::kMaxRtDimH ? zh : frame_limits::kMaxRtDimH);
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
                pb.zeta_width = static_cast<uint16_t>(zw <= frame_limits::kMaxRtDimW ? zw : frame_limits::kMaxRtDimW);
                pb.zeta_height = static_cast<uint16_t>(zh <= frame_limits::kMaxRtDimH ? zh : frame_limits::kMaxRtDimH);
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
