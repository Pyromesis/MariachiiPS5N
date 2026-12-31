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


bool Stage1FrontEnd::EnqueueShaderCbufHints(uint64_t vs_va, uint64_t fs_va,
                                            const uint32_t need_mask[3], const uint32_t need_sizes[3][18],
                                            uint64_t gs_va) {
    if (vs_va == 0ull) return false;
    const uint32_t head = hint_q_head_.load(std::memory_order_relaxed);
    const uint32_t tail = hint_q_tail_.load(std::memory_order_acquire);
    if (head - tail >= kHintQueueCap) return false;
    auto& q = hint_queue_[head & (kHintQueueCap - 1u)];
    q.vs_va = vs_va;
    q.fs_va = fs_va;
    q.gs_va = gs_va;
    std::memcpy(q.need_mask, need_mask, sizeof(q.need_mask));
    std::memcpy(q.need_sizes, need_sizes, sizeof(q.need_sizes));
    hint_q_head_.store(head + 1u, std::memory_order_release);
    return true;
}

uint32_t Stage1FrontEnd::DrainShaderCbufHints() {
    uint32_t tail = hint_q_tail_.load(std::memory_order_relaxed);
    const uint32_t head = hint_q_head_.load(std::memory_order_acquire);
    uint32_t drained = 0u;
    while (tail != head) {
        const auto& q = hint_queue_[tail & (kHintQueueCap - 1u)];
        RegisterShaderCbufHints(q.vs_va, q.fs_va, q.need_mask, q.need_sizes, q.gs_va);
        ++tail;
        ++drained;
    }
    if (drained > 0u) {
        hint_q_tail_.store(tail, std::memory_order_release);
    }
    return drained;
}

void Stage1FrontEnd::RegisterShaderCbufHints(uint64_t vs_va, uint64_t fs_va,
                                             const uint32_t need_mask[3], const uint32_t need_sizes[3][18],
                                             uint64_t gs_va) {
    if (vs_va == 0) return;
    last_hint_vs_ = 0;
    last_hint_ptr_ = nullptr;
    std::fill_n(hint_l1_, kHintL1Slots, HintL1Slot{});
    ++cbuf_ver_;
    last_cbuf_ver_ = 0;
    last_cbuf_stages_ = 0;
    last_cbuf_block_ = nullptr;
    auto round_cb_sz = [](uint32_t s) -> uint32_t {
        if (s == 0u) return 0u;
        const uint32_t r = (s + 255u) & ~255u;
        return (r < 256u) ? 256u : r;
    };
    const uint64_t kh = ((vs_va >> 8) * 0x9e3779b97f4a7c15ull) ^
                        ((gs_va >> 8) * 0x517cc1b727220a95ull) ^
                        ((fs_va >> 8) * 0xbf58476d1ce4e5b9ull);
    const uint32_t base = static_cast<uint32_t>((kh ^ (kh >> 33)) & (kCbufHintSlots - 1u));
    for (uint32_t p = 0; p < 16u; ++p) {
        auto& h = cbuf_hints_[(base + p) & (kCbufHintSlots - 1u)];
        if (h.vs_va == vs_va && h.gs_va == gs_va && h.fs_va == fs_va) {
            for (uint32_t st = 0; st < 3u; ++st) {
                h.mask[st] |= need_mask[st];
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    const uint32_t rsz = round_cb_sz(need_sizes[st][cb]);
                    if (rsz > h.sizes[st][cb]) h.sizes[st][cb] = rsz;
                }
            }
            return;
        }
        if (h.vs_va == 0) {
            h.vs_va = vs_va;
            h.gs_va = gs_va;
            h.fs_va = fs_va;
            for (uint32_t st = 0; st < 3u; ++st) {
                h.mask[st] = need_mask[st];
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    h.sizes[st][cb] = round_cb_sz(need_sizes[st][cb]);
                }
            }
            return;
        }
    }
}

bool Stage1FrontEnd::SnapshotGuestCbuf(uint64_t gva, uint32_t sz, uint64_t* out_host_va) {
    if (!ubo_ring_ || !gpu_va_fn_ || gva < 0x100000ull || sz == 0) return false;
    const uint64_t tp_snap0 = prof_frame_ ? platform::NowNs() : 0ull;
    struct SnapProfGuard {
        Stage1FrontEnd* s; uint64_t t0; uint32_t sz;
        ~SnapProfGuard() {
            if (t0 != 0ull) {
                s->prof_snap_ns_ += platform::NowNs() - t0;
                ++s->prof_snap_cnt_;
                s->prof_snap_bytes_ += sz;
            }
        }
    } snap_prof{this, tp_snap0, sz};
    void* dst_cpu = nullptr;
    uint64_t host_va = 0;
    const bool has_overlay = HasDeferredInlineOverlay(gva, sz);
    if (!has_overlay && current_cb_page_ptr_ != nullptr && (gva & ~0xFFFull) == current_cb_page_va_ &&
        static_cast<uint32_t>(gva & 0xFFFu) + sz <= 0x1000u) {
        if (!ubo_ring_->PushCopySlot(cur_ubo_slot_, current_cb_page_ptr_ + (gva & 0xFFFu), sz, 256, &host_va)) return false;
        if (out_host_va) *out_host_va = host_va;
        return true;
    }
    if (gpu_va_span_fn_ != nullptr) {
        const uint8_t* src0 = nullptr;
        uint64_t contig = 0;
        if (gva == last_snap_gva_ && last_snap_ptr_ != nullptr) {
            src0 = last_snap_ptr_;
            contig = last_snap_contig_;
        } else {
            const uint32_t pslot = static_cast<uint32_t>(((gva >> 14) ^ (gva >> 24)) & (kInlineCbPtrCacheSlots - 1u));
            const auto& pe = inline_cb_ptr_cache_[pslot];
            if (pe.ptr != nullptr && gva >= pe.gva && (gva - pe.gva) < pe.contig) {
                const uint64_t delta = gva - pe.gva;
                src0 = pe.ptr + delta;
                contig = pe.contig - delta;
            } else {
                src0 = gpu_va_span_fn_(gva, &contig, gpu_va_span_user_);
                if (src0 == nullptr) return false;
                inline_cb_ptr_cache_[pslot] = {gva, src0, contig};
            }
            last_snap_gva_ = gva;
            last_snap_ptr_ = src0;
            last_snap_contig_ = contig;
        }
        if (contig >= sz && !has_overlay) {
            if (!ubo_ring_->PushCopySlot(cur_ubo_slot_, src0, sz, 256, &host_va)) return false;
            if (out_host_va) *out_host_va = host_va;
            return true;
        }
        if (!ubo_ring_->AllocateSlot(cur_ubo_slot_, sz, 256, &dst_cpu, &host_va)) return false;
        auto* dst = static_cast<uint8_t*>(dst_cpu);
        uint32_t copied = static_cast<uint32_t>(contig < sz ? contig : sz);
        std::memcpy(dst, src0, copied);
        while (copied < sz) {
            uint64_t c2 = 0;
            const uint8_t* s2 = gpu_va_span_fn_(gva + copied, &c2, gpu_va_span_user_);
            if (s2 == nullptr || c2 == 0) break;
            const uint32_t take = (sz - copied < c2) ? (sz - copied) : static_cast<uint32_t>(c2);
            std::memcpy(dst + copied, s2, take);
            copied += take;
        }
        if (copied < sz) std::memset(dst + copied, 0, sz - copied);
        if (__builtin_expect(has_overlay, 0)) {
            ApplyDeferredInlineOverlay(gva, dst, sz);
        }
        if (out_host_va) *out_host_va = host_va;
        return true;
    }
    const uint32_t first_pg_rem = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
    if (sz <= first_pg_rem && !has_overlay) {
        const uint8_t* src = gpu_va_fn_(gva, gpu_va_user_);
        if (src == nullptr || !ubo_ring_->PushCopySlot(cur_ubo_slot_, src, sz, 256, &host_va)) return false;
        if (out_host_va) *out_host_va = host_va;
        return true;
    }
    if (!ubo_ring_->AllocateSlot(cur_ubo_slot_, sz, 256, &dst_cpu, &host_va)) return false;
    auto* dst = static_cast<uint8_t*>(dst_cpu);
    uint32_t copied = 0;
    while (copied < sz) {
        const uint64_t pg_gva = gva + copied;
        const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(pg_gva & 0xFFFu);
        const uint32_t chunk = (sz - copied < pg_rem) ? (sz - copied) : pg_rem;
        const uint8_t* p = gpu_va_fn_(pg_gva, gpu_va_user_);
        if (p == nullptr) break;
        std::memcpy(dst + copied, p, chunk);
        copied += chunk;
    }
    if (copied < sz) std::memset(dst + copied, 0, sz - copied);
    if (copied == 0) return false;
    if (__builtin_expect(has_overlay, 0)) {
        ApplyDeferredInlineOverlay(gva, dst, sz);
    }
    if (out_host_va) *out_host_va = host_va;
    return true;
}

void Stage1FrontEnd::BumpCbufFrameEpoch() {
    if (prof_frame_) ++prof_cbuf_cache_bumps_;
    ++cbuf_frame_epoch_;
    if (cbuf_frame_epoch_ == 0u) {
        std::memset(cbuf_frame_cache_, 0, sizeof(cbuf_frame_cache_));
        cbuf_frame_epoch_ = 1u;
    }
    cbuf_frame_cache_max_sz_ = 0u;
    cbuf_cache_min_gva_ = UINT64_MAX;
    cbuf_cache_max_end_ = 0ull;
    std::memset(cbuf_active_nonempty_mask_, 0, sizeof(cbuf_active_nonempty_mask_));
    std::memset(cbuf_active_overflow_mask_, 0, sizeof(cbuf_active_overflow_mask_));
    std::memset(cbuf_active_cnt_, 0, sizeof(cbuf_active_cnt_));
    for (auto& rs : recent_cbuf_snap_) rs.epoch = 0u;
    last_cleared_static_epoch_ = 0u;
}

bool Stage1FrontEnd::GuestCbufMatchesSnapshot(uint64_t gva, uint32_t sz, uint64_t host_va) const {
    if (!ubo_ring_ || !gpu_va_fn_ || gva < 0x100000ull || sz == 0u) return false;
    const uint64_t rbase = ubo_ring_->GpuBase();
    const size_t rcap = ubo_ring_->Capacity();
    if (host_va < rbase || (host_va - rbase) + sz > rcap) return false;
    const uint8_t* snap = ubo_ring_->MappedBase() + (host_va - rbase);
    if (gpu_va_span_fn_ != nullptr) {
        const uint32_t pslot = static_cast<uint32_t>(((gva >> 14) ^ (gva >> 24)) & (kInlineCbPtrCacheSlots - 1u));
        const auto& pe = inline_cb_ptr_cache_[pslot];
        if (pe.ptr != nullptr && gva >= pe.gva && (gva - pe.gva) + sz <= pe.contig) {
            return std::memcmp(snap, pe.ptr + (gva - pe.gva), sz) == 0;
        }
        uint32_t checked = 0u;
        while (checked < sz) {
            uint64_t contig = 0u;
            const uint8_t* src = gpu_va_span_fn_(gva + checked, &contig, gpu_va_span_user_);
            if (src == nullptr || contig == 0u) return false;
            const uint32_t take = (sz - checked < contig) ? (sz - checked) : static_cast<uint32_t>(contig);
            if (std::memcmp(snap + checked, src, take) != 0) return false;
            checked += take;
        }
        return true;
    }
    uint32_t checked = 0u;
    while (checked < sz) {
        const uint64_t pg_gva = gva + checked;
        const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(pg_gva & 0xFFFu);
        const uint32_t take = (sz - checked < pg_rem) ? (sz - checked) : pg_rem;
        const uint8_t* src = gpu_va_fn_(pg_gva, gpu_va_user_);
        if (src == nullptr) return false;
        if (std::memcmp(snap + checked, src, take) != 0) return false;
        checked += take;
    }
    return true;
}

bool Stage1FrontEnd::LookupCbufFrameCache(uint64_t gva, uint32_t sz, uint64_t* out_host_va, uint32_t* out_sz) {
    if (__builtin_expect(HasDeferredInlineOverlay(gva, sz), 0)) return false;
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const auto& rs = recent_cbuf_snap_[ri];
        if (rs.epoch == cbuf_frame_epoch_ && rs.submit_epoch == cbuf_submit_epoch_ &&
            rs.gva == gva && rs.sz >= sz) {
            *out_host_va = rs.host_va;
            if (out_sz) *out_sz = rs.sz;
            return true;
        }
    }
    if (gva == last_inline_cb_va_ && last_inline_cb_epoch_ == cb_inline_epoch_) {
        return false;
    }
    const uint32_t set_base = static_cast<uint32_t>((((gva >> 8) ^ (gva >> 20)) & (kCbufCacheSets - 1u)) << 1);
    uint32_t fslot = set_base;
    if (cbuf_frame_cache_[set_base].epoch == cbuf_frame_epoch_ &&
        cbuf_frame_cache_[set_base].gva == gva && cbuf_frame_cache_[set_base].sz >= sz) {
        fslot = set_base;
    } else if (cbuf_frame_cache_[set_base + 1u].epoch == cbuf_frame_epoch_ &&
               cbuf_frame_cache_[set_base + 1u].gva == gva && cbuf_frame_cache_[set_base + 1u].sz >= sz) {
        fslot = set_base + 1u;
    } else {
        return false;
    }
    auto& slot = cbuf_frame_cache_[fslot];
    if (slot.submit_epoch != cbuf_submit_epoch_) {
        bool clean_skip = false;
        if (fastmem_base_ != nullptr && gpu_va_span_fn_ != nullptr) {
            const uint8_t* dp = ActiveDirtyPages();
            if (dp != nullptr) {
                const uint32_t pslot = static_cast<uint32_t>(((gva >> 14) ^ (gva >> 24)) & (kInlineCbPtrCacheSlots - 1u));
                const auto& pe = inline_cb_ptr_cache_[pslot];
                const uint8_t* src = nullptr;
                uint64_t contig = 0u;
                if (pe.ptr != nullptr && gva >= pe.gva && (gva - pe.gva) < pe.contig) {
                    const uint64_t delta = gva - pe.gva;
                    src = pe.ptr + delta;
                    contig = pe.contig - delta;
                } else {
                    src = gpu_va_span_fn_(gva, &contig, gpu_va_span_user_);
                    if (src != nullptr) inline_cb_ptr_cache_[pslot] = {gva, src, contig};
                }
                if (src != nullptr && contig >= sz && src >= fastmem_base_) {
                    const uint64_t cva = static_cast<uint64_t>(src - fastmem_base_);
                    if (cva < 0x4000000000ull) {
                        if (contig >= slot.sz &&
                            !cpu::IsGuestDirtyPageRange(dp, cva, slot.sz) &&
                            (dirty_pages_next_ == nullptr ||
                             !cpu::IsGuestDirtyPageRange(dirty_pages_next_, cva, slot.sz))) {
                            clean_skip = true;
                        } else if (sz < slot.sz &&
                                   !cpu::IsGuestDirtyPageRange(dp, cva, sz) &&
                                   (dirty_pages_next_ == nullptr ||
                                    !cpu::IsGuestDirtyPageRange(dirty_pages_next_, cva, sz))) {
                            // Requested prefix [0..sz) is clean even though tail [sz..slot.sz) was dirtied:
                            // skip memcmp without promoting slot.submit_epoch so larger lookups still validate.
                            *out_host_va = slot.host_va;
                            if (out_sz) *out_sz = sz;
                            return true;
                        }
                    }
                }
            }
        }
        if (clean_skip) {
            slot.submit_epoch = cbuf_submit_epoch_;
        } else {
            const uint64_t tm0 = prof_frame_ ? platform::NowNs() : 0ull;
            const bool m1 = GuestCbufMatchesSnapshot(gva, sz, slot.host_va);
            if (!m1) {
                if (tm0 != 0ull) prof_cbuf_match_ns_ += platform::NowNs() - tm0;
                slot.epoch = 0u;
                return false;
            }
            if (slot.sz == sz || GuestCbufMatchesSnapshot(gva + sz, slot.sz - sz, slot.host_va + sz)) {
                slot.submit_epoch = cbuf_submit_epoch_;
            }
            if (tm0 != 0ull) prof_cbuf_match_ns_ += platform::NowNs() - tm0;
        }
    }
    *out_host_va = slot.host_va;
    if (out_sz) *out_sz = slot.sz;
    return true;
}

void Stage1FrontEnd::StoreCbufFrameCache(uint64_t gva, uint64_t host_va, uint32_t sz) {
    if (gva == last_inline_cb_va_ && last_inline_cb_epoch_ == cb_inline_epoch_) {
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            if (recent_cbuf_snap_[ri].epoch == cbuf_frame_epoch_ &&
                recent_cbuf_snap_[ri].submit_epoch == cbuf_submit_epoch_ &&
                recent_cbuf_snap_[ri].gva == gva) {
                recent_cbuf_snap_[ri] = {gva, host_va, sz, cbuf_frame_epoch_, cbuf_submit_epoch_};
                return;
            }
        }
        recent_cbuf_snap_[recent_cbuf_snap_next_++ & 3u] = {gva, host_va, sz, cbuf_frame_epoch_, cbuf_submit_epoch_};
        return;
    }
    const uint32_t set_base = static_cast<uint32_t>((((gva >> 8) ^ (gva >> 20)) & (kCbufCacheSets - 1u)) << 1);
    uint32_t fslot = set_base;
    const auto& w0 = cbuf_frame_cache_[set_base];
    const auto& w1 = cbuf_frame_cache_[set_base + 1u];
    const bool a0 = (w0.epoch == cbuf_frame_epoch_);
    const bool a1 = (w1.epoch == cbuf_frame_epoch_);
    if (a0 && w0.gva == gva) {
        fslot = set_base;
    } else if (a1 && w1.gva == gva) {
        fslot = set_base + 1u;
    } else if (!a0) {
        fslot = set_base;
    } else if (!a1) {
        fslot = set_base + 1u;
    } else {
        // Both ways occupied by different GVAs: evict the older submit_epoch way (pseudo-LRU).
        fslot = (w0.submit_epoch <= w1.submit_epoch) ? set_base : (set_base + 1u);
    }
    const bool was_active = (cbuf_frame_cache_[fslot].epoch == cbuf_frame_epoch_);
    const uint64_t prev_gva = cbuf_frame_cache_[fslot].gva;
    const uint32_t prev_sz = cbuf_frame_cache_[fslot].sz;
    cbuf_frame_cache_[fslot] = {gva, host_va, sz, cbuf_frame_epoch_, cbuf_submit_epoch_};
    const uint64_t b_s = gva >> 12;
    const uint64_t b_e = (gva + (sz ? sz : 1u) - 1ull) >> 12;
    const uint64_t prev_s = prev_gva >> 12;
    const uint64_t prev_e = (prev_gva + (prev_sz ? prev_sz : 1u) - 1ull) >> 12;
    const bool same_bkts = was_active && prev_s == b_s && prev_e == b_e;
    if (!same_bkts) {
        const uint64_t b_end = (b_e - b_s < kCbufActiveBuckets) ? b_e : (b_s + kCbufActiveBuckets - 1ull);
        for (uint64_t bi = b_s; bi <= b_end; ++bi) {
            const uint32_t b = static_cast<uint32_t>(bi & (kCbufActiveBuckets - 1u));
            const uint32_t w = b >> 6;
            const uint64_t bit = 1ull << (b & 63u);
            if ((cbuf_active_overflow_mask_[w] & bit) != 0ull) continue;
            uint8_t& cnt = cbuf_active_cnt_[b];
            bool dup = false;
            if (was_active) {
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (cbuf_active_bkt_[b][k] == static_cast<uint16_t>(fslot)) { dup = true; break; }
                }
            }
            if (dup) continue;
            if (cnt < kCbufActiveBucketCap) {
                cbuf_active_bkt_[b][cnt++] = static_cast<uint16_t>(fslot);
                cbuf_active_nonempty_mask_[w] |= bit;
            } else {
                cbuf_active_overflow_mask_[w] |= bit;
            }
        }
    }
    if (sz > cbuf_frame_cache_max_sz_) cbuf_frame_cache_max_sz_ = sz;
    if (gva < cbuf_cache_min_gva_) cbuf_cache_min_gva_ = gva;
    const uint64_t gva_end = gva + (sz ? sz : 1u);
    if (gva_end > cbuf_cache_max_end_) cbuf_cache_max_end_ = gva_end;
    if (!(same_bkts && prev_gva == gva && prev_sz >= sz)) {
        if (++cbuf_static_store_epoch_ == 0u) cbuf_static_store_epoch_ = 1u;
    }
}

void Stage1FrontEnd::InvalidateCbufFrameCacheRange(uint64_t gva, uint64_t size, bool mark_inline_bits) {
    if (size == 0 || gva < 0x100000ull) return;
    const uint64_t end = gva + size;
    for (auto& rs : recent_cbuf_snap_) {
        if (rs.epoch == cbuf_frame_epoch_ && rs.gva < end && rs.gva + rs.sz > gva) {
            rs.epoch = 0u;
        }
    }
    if (mark_inline_bits) {
        const uint64_t base_aligned = gva & ~255ull;
        for (uint64_t p = base_aligned; p < end && p < base_aligned + 16384ull; p += 256ull) {
            RecordInlineCbufBit(p);
        }
    } else if (gva == last_cleared_static_va_ && size <= last_cleared_static_sz_ &&
               last_cleared_static_epoch_ == cbuf_static_store_epoch_) {
        return;
    }
    const uint64_t b_start = gva >> 12;
    const uint64_t b_end = (end - 1ull) >> 12;
    if (__builtin_expect(b_start == b_end, 1)) {
        const uint32_t b = static_cast<uint32_t>(b_start & (kCbufActiveBuckets - 1u));
        const uint32_t mw = b >> 6;
        const uint64_t bit = 1ull << (b & 63u);
        if (__builtin_expect(((cbuf_active_nonempty_mask_[mw] | cbuf_active_overflow_mask_[mw]) & bit) == 0ull, 1)) {
            if (!mark_inline_bits) {
                last_cleared_static_va_ = gva;
                last_cleared_static_sz_ = size;
                last_cleared_static_epoch_ = cbuf_static_store_epoch_;
            }
            return;
        }
    }
    if (((cbuf_active_nonempty_mask_[0] | cbuf_active_nonempty_mask_[1] |
          cbuf_active_nonempty_mask_[2] | cbuf_active_nonempty_mask_[3] |
          cbuf_active_nonempty_mask_[4] | cbuf_active_nonempty_mask_[5] |
          cbuf_active_nonempty_mask_[6] | cbuf_active_nonempty_mask_[7]) |
         (cbuf_active_overflow_mask_[0] | cbuf_active_overflow_mask_[1] |
          cbuf_active_overflow_mask_[2] | cbuf_active_overflow_mask_[3] |
          cbuf_active_overflow_mask_[4] | cbuf_active_overflow_mask_[5] |
          cbuf_active_overflow_mask_[6] | cbuf_active_overflow_mask_[7])) == 0ull) {
        if (!mark_inline_bits) {
            last_cleared_static_va_ = gva;
            last_cleared_static_sz_ = size;
            last_cleared_static_epoch_ = cbuf_static_store_epoch_;
        }
        return;
    }
    if (end <= cbuf_cache_min_gva_ || gva >= cbuf_cache_max_end_) {
        if (!mark_inline_bits) {
            last_cleared_static_va_ = gva;
            last_cleared_static_sz_ = size;
            last_cleared_static_epoch_ = cbuf_static_store_epoch_;
        }
        return;
    }
    if (b_end - b_start >= kCbufActiveBuckets) {
        BumpCbufFrameEpoch();
        return;
    }
    for (uint64_t bi = b_start; bi <= b_end; ++bi) {
        const uint32_t b = static_cast<uint32_t>(bi & (kCbufActiveBuckets - 1u));
        const uint32_t mw = b >> 6;
        const uint64_t bit = 1ull << (b & 63u);
        if (__builtin_expect((cbuf_active_overflow_mask_[mw] & bit) != 0ull, 0)) {
            BumpCbufFrameEpoch();
            return;
        }
        if ((cbuf_active_nonempty_mask_[mw] & bit) == 0ull) continue;
        uint8_t& cnt = cbuf_active_cnt_[b];
        uint8_t w = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t fslot = cbuf_active_bkt_[b][i];
            auto& slot = cbuf_frame_cache_[fslot];
            if (slot.epoch != cbuf_frame_epoch_) continue;
            if (slot.gva < end && slot.gva + slot.sz > gva) {
                slot.epoch = 0u;
            } else {
                cbuf_active_bkt_[b][w++] = fslot;
            }
        }
        cnt = w;
        if (w == 0u) cbuf_active_nonempty_mask_[mw] &= ~bit;
    }
    if (!mark_inline_bits) {
        last_cleared_static_va_ = gva;
        last_cleared_static_sz_ = size;
        last_cleared_static_epoch_ = cbuf_static_store_epoch_;
    }
}

void Stage1FrontEnd::OnSubmitBoundary() {
    if (++cbuf_submit_epoch_ == 0u) {
        BumpCbufFrameEpoch();
        cbuf_submit_epoch_ = 1u;
    }
    for (uint32_t st = 0u; st < 5u; ++st) {
        cbuf_dirty_mask_[st] |= (cbuf_bound_mask_[st] & cbuf_is_inline_mask_[st]);
    }
    last_snap_gva_ = 0ull;
    last_snap_ptr_ = nullptr;
    last_snap_contig_ = 0ull;
    const uint64_t cur_tlb = gpu_tlb_epoch_ptr_ ? gpu_tlb_epoch_ptr_->load(std::memory_order_acquire) : 0ull;
    if (gpu_tlb_epoch_ptr_ == nullptr || cur_tlb != last_seen_tlb_epoch_) {
        last_seen_tlb_epoch_ = cur_tlb;
        jit_ctx_.cb_fast_rem = 0u;
        for (auto& s : inline_cb_ptr_cache_) s = {};
        ClearGvaSpanCache();
        if (++vb_batch_epoch_ == 0u) {
            std::memset(vb_dedup_tab_, 0, sizeof(vb_dedup_tab_));
            std::memset(vb_dedup_rr_, 0, sizeof(vb_dedup_rr_));
            std::memset(vb_clean_cache_.get(), 0, 2048u * sizeof(VbCleanSlot));
            vb_batch_epoch_ = 1u;
        }
        ClearCbPageCache();
        ClearDmaReadCache();
    }
}

uint16_t Stage1FrontEnd::CapturePoolSnapshot(bool is_tsc, uint64_t pool_va, uint32_t limit_reg) {
    if (pool_va < 0x100000ull || gpu_va_fn_ == nullptr) return 0u;
    const uint64_t t_snap0 = prof_frame_ ? platform::NowNs() : 0ull;
    if (prof_frame_) ++prof_tic_snap_cnt_;
    auto finish_prof = [&]() {
        if (t_snap0 != 0ull) prof_tic_snap_ns_ += platform::NowNs() - t_snap0;
    };
    constexpr uint32_t kMaxSnapEntries = 2048u; // 64 KiB max per unique pool snapshot
    constexpr size_t kMaxSnapBytesPerFrame = 8u * 1024u * 1024u;
    const uint32_t want_entries = (limit_reg > 0u)
                                      ? std::min<uint32_t>(limit_reg + 1u, kMaxSnapEntries)
                                      : kMaxSnapEntries;
    const size_t want_bytes = static_cast<size_t>(want_entries) * 32u;

    auto& snaps = is_tsc ? tic_tsc_snaps_.tsc_snaps : tic_tsc_snaps_.tic_snaps;
    auto& bytes = is_tsc ? tic_tsc_snaps_.tsc_bytes : tic_tsc_snaps_.tic_bytes;
    uint16_t& last_id = is_tsc ? last_tsc_snap_id_ : last_tic_snap_id_;
    bool& dma_dirty = is_tsc ? tsc_pool_dma_dirty_ : tic_pool_dma_dirty_;

    // Fast path on live hardware with dirty-page tracking: if neither Guest CPU nor GPU DMA
    // modified any page of this TIC/TSC pool during this frame, avoid copying/comparing 64 KiB.
    if (HasDirtyPageTracking() && !dma_dirty && !IsGvaRangeDirty(pool_va, want_bytes, /*include_prev=*/false)) {
        if (last_id != 0u && last_id < snaps.size() && snaps[last_id].pool_va == pool_va) {
            finish_prof();
            return last_id;
        }
        if (snaps.size() <= 1u) {
            finish_prof();
            return 0u;
        }
    }
    dma_dirty = false;

    // Zero-copy fast path when the entire pool is contiguous in guest memory.
    const uint8_t* src_ptr = nullptr;
    size_t got = 0u;
    if (gpu_va_span_fn_ != nullptr) {
        uint64_t contig = 0ull;
        const uint8_t* p0 = gpu_va_span_fn_(pool_va, &contig, gpu_va_span_user_);
        if (p0 != nullptr && contig >= want_bytes) {
            src_ptr = p0;
            got = want_bytes;
        }
    }
    if (src_ptr == nullptr) {
        auto& scratch = is_tsc ? tsc_snap_scratch_ : tic_snap_scratch_;
        if (scratch.size() < want_bytes) scratch.resize(want_bytes);
        if (gpu_va_span_fn_ != nullptr) {
            while (got < want_bytes) {
                uint64_t contig = 0ull;
                const uint8_t* p = gpu_va_span_fn_(pool_va + got, &contig, gpu_va_span_user_);
                if (!p || contig == 0ull) break;
                const size_t take = (want_bytes - got < contig) ? (want_bytes - got) : static_cast<size_t>(contig);
                std::memcpy(scratch.data() + got, p, take);
                got += take;
            }
        } else {
            while (got < want_bytes) {
                const uint64_t cur = pool_va + got;
                const size_t rem = 0x1000u - static_cast<size_t>(cur & 0xFFFu);
                const size_t take = (want_bytes - got < rem) ? (want_bytes - got) : rem;
                const uint8_t* p = gpu_va_fn_(cur, gpu_va_user_);
                if (!p) break;
                std::memcpy(scratch.data() + got, p, take);
                got += take;
            }
        }
        src_ptr = scratch.data();
    }
    const uint32_t got_entries = static_cast<uint32_t>(got / 32u);
    if (got_entries == 0u) { finish_prof(); return 0u; }
    const size_t cmp_bytes = static_cast<size_t>(got_entries) * 32u;

    if (last_id != 0u && last_id < snaps.size()) {
        const PoolSnapDesc& s = snaps[last_id];
        if (s.pool_va == pool_va && s.entry_count == got_entries &&
            static_cast<size_t>(s.offset) + cmp_bytes <= bytes.size() &&
            std::memcmp(bytes.data() + s.offset, src_ptr, cmp_bytes) == 0) {
            finish_prof();
            return last_id;
        }
    }
    if (snaps.size() > 1u) {
        const size_t floor_id = (snaps.size() > 4u) ? (snaps.size() - 4u) : 1u;
        for (size_t id = snaps.size() - 1u; id >= floor_id; --id) {
            if (id == last_id) continue;
            const PoolSnapDesc& s = snaps[id];
            if (s.pool_va == pool_va && s.entry_count == got_entries &&
                static_cast<size_t>(s.offset) + cmp_bytes <= bytes.size() &&
                std::memcmp(bytes.data() + s.offset, src_ptr, cmp_bytes) == 0) {
                last_id = static_cast<uint16_t>(id);
                finish_prof();
                return last_id;
            }
        }
    }
    if (snaps.empty()) snaps.push_back(PoolSnapDesc{});
    if (snaps.size() >= 65535u || bytes.size() + cmp_bytes > kMaxSnapBytesPerFrame) { finish_prof(); return 0u; }
    const uint32_t off = static_cast<uint32_t>(bytes.size());
    bytes.insert(bytes.end(), src_ptr, src_ptr + cmp_bytes);
    const uint16_t new_id = static_cast<uint16_t>(snaps.size());
    snaps.push_back(PoolSnapDesc{pool_va, off, got_entries});
    last_id = new_id;
    finish_prof();
    return new_id;
}

void Stage1FrontEnd::SnapshotActiveTicTscPools(bool snap_tic, bool snap_tsc) {
    if (gpu_va_fn_ == nullptr) return;
    const uint32_t n_draws = static_cast<uint32_t>(draw_resources_.size());
    const uint32_t n_comps = static_cast<uint32_t>(computes_.size());

    if (snap_tic && (n_draws > tic_snap_patched_draws_ || n_comps > tic_snap_patched_comps_)) {
        uint64_t cached_va = 0ull;
        uint16_t cached_sid = 0u;
        if (n_draws > tic_snap_patched_draws_) {
            auto& map = tic_tsc_snaps_.draw_tic_snap;
            for (uint32_t di = tic_snap_patched_draws_; di < n_draws; ++di) {
                const uint64_t pva = draw_resources_[di].tic_pool_va;
                if (pva < 0x100000ull) continue;
                uint16_t sid = 0u;
                if (pva == cached_va) {
                    sid = cached_sid;
                } else {
                    const uint32_t lim = (pva == tic_pool_va_) ? regs_[kM3dTicPoolLimit] : 0u;
                    sid = CapturePoolSnapshot(false, pva, lim);
                    cached_va = pva;
                    cached_sid = sid;
                }
                if (sid != 0u) {
                    if (map.size() < n_draws) map.resize(n_draws, 0u);
                    map[di] = sid;
                }
            }
            tic_snap_patched_draws_ = n_draws;
        }
        if (n_comps > tic_snap_patched_comps_) {
            auto& cmap = tic_tsc_snaps_.comp_tic_snap;
            for (uint32_t ci = tic_snap_patched_comps_; ci < n_comps; ++ci) {
                const uint64_t pva = computes_[ci].tic_pool_va;
                if (pva < 0x100000ull) continue;
                uint16_t sid = 0u;
                if (pva == cached_va) {
                    sid = cached_sid;
                } else {
                    const uint32_t lim = (pva == tic_pool_va_) ? regs_[kM3dTicPoolLimit] : 0u;
                    sid = CapturePoolSnapshot(false, pva, lim);
                    cached_va = pva;
                    cached_sid = sid;
                }
                if (sid != 0u) {
                    if (cmap.size() < n_comps) cmap.resize(n_comps, 0u);
                    cmap[ci] = sid;
                }
            }
            tic_snap_patched_comps_ = n_comps;
        }
    }

    if (snap_tsc && (n_draws > tsc_snap_patched_draws_ || n_comps > tsc_snap_patched_comps_)) {
        uint64_t cached_va = 0ull;
        uint16_t cached_sid = 0u;
        if (n_draws > tsc_snap_patched_draws_) {
            auto& map = tic_tsc_snaps_.draw_tsc_snap;
            for (uint32_t di = tsc_snap_patched_draws_; di < n_draws; ++di) {
                const uint64_t pva = draw_resources_[di].tsc_pool_va;
                if (pva < 0x100000ull) continue;
                uint16_t sid = 0u;
                if (pva == cached_va) {
                    sid = cached_sid;
                } else {
                    const uint32_t lim = (pva == tsc_pool_va_) ? regs_[kM3dTscPoolLimit] : 0u;
                    sid = CapturePoolSnapshot(true, pva, lim);
                    cached_va = pva;
                    cached_sid = sid;
                }
                if (sid != 0u) {
                    if (map.size() < n_draws) map.resize(n_draws, 0u);
                    map[di] = sid;
                }
            }
            tsc_snap_patched_draws_ = n_draws;
        }
        if (n_comps > tsc_snap_patched_comps_) {
            auto& cmap = tic_tsc_snaps_.comp_tsc_snap;
            for (uint32_t ci = tsc_snap_patched_comps_; ci < n_comps; ++ci) {
                const uint64_t pva = computes_[ci].tsc_pool_va;
                if (pva < 0x100000ull) continue;
                uint16_t sid = 0u;
                if (pva == cached_va) {
                    sid = cached_sid;
                } else {
                    const uint32_t lim = (pva == tsc_pool_va_) ? regs_[kM3dTscPoolLimit] : 0u;
                    sid = CapturePoolSnapshot(true, pva, lim);
                    cached_va = pva;
                    cached_sid = sid;
                }
                if (sid != 0u) {
                    if (cmap.size() < n_comps) cmap.resize(n_comps, 0u);
                    cmap[ci] = sid;
                }
            }
            tsc_snap_patched_comps_ = n_comps;
        }
    }
}

void Stage1FrontEnd::NoteGuestWriteForTicTsc(uint64_t gva, uint64_t span) {
    if (span == 0ull || gva < 0x100000ull) return;
    const uint64_t end = (gva + span > gva) ? (gva + span) : ~0ull;
    const bool hit_tic = (tic_pool_va_ >= 0x100000ull && gva < tic_pool_va_ + 0x10000ull && end > tic_pool_va_);
    const bool hit_tsc = (tsc_pool_va_ >= 0x100000ull && gva < tsc_pool_va_ + 0x10000ull && end > tsc_pool_va_);
    if (hit_tic || hit_tsc) {
        if (hit_tic) { tic_pool_snap_needed_ = true; tic_pool_dma_dirty_ = true; }
        if (hit_tsc) { tsc_pool_snap_needed_ = true; tsc_pool_dma_dirty_ = true; }
        SnapshotActiveTicTscPools(hit_tic, hit_tsc);
    }
}

void Stage1FrontEnd::FlushDeferredCbufsNow() {
    if (tic_pool_snap_needed_ || tsc_pool_snap_needed_) {
        SnapshotActiveTicTscPools(tic_pool_snap_needed_, tsc_pool_snap_needed_);
    }
    if (def_cb_pending_ == 0u || draw_resources_.empty()) return;
    uint64_t last_bva = 0, last_hva = 0;
    uint32_t last_bsz = 0;
    const DrawCbufBlock* prev_blk = nullptr;
    for (size_t i = 0; i < draw_resources_.size(); ++i) {
        DrawCbufBlock* blk = draw_resources_[i].cbufs;
        if (blk == nullptr || blk == prev_blk) continue;
        prev_blk = blk;
        for (uint32_t st = 0u; st < 3u; ++st) {
            uint32_t def = blk->guest_mask[st] & ~blk->valid_mask[st];
            while (def != 0u) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(def));
                def &= def - 1u;
                auto& entry = blk->Entry(st, sl);
                const uint64_t bva = entry.guest_va;
                const uint32_t bsz = entry.size ? entry.size : 256u;
                uint64_t hva = 0;
                if (bva == last_bva && bsz <= last_bsz && last_hva != 0) {
                    hva = last_hva;
                } else if (LookupCbufFrameCache(bva, bsz, &hva)) {
                    last_bva = bva;
                    last_bsz = bsz;
                    last_hva = hva;
                } else if (SnapshotGuestCbuf(bva, bsz, &hva)) {
                    StoreCbufFrameCache(bva, hva, bsz);
                    last_bva = bva;
                    last_bsz = bsz;
                    last_hva = hva;
                }
                if (hva != 0) {
                    entry.host_va = hva;
                    __atomic_store_n(&blk->valid_mask[st], blk->valid_mask[st] | (1u << sl), __ATOMIC_RELEASE);
                    if (blk == last_cbuf_block_) last_cbuf_block_ = nullptr;
                    if (def_cb_pending_ > 0u) --def_cb_pending_;
                    ++cbuf_ver_;
                }
            }
        }
    }
    if (++def_page_epoch_ == 0u) {
        std::memset(deferred_pages_.get(), 0, 4096u * sizeof(DeferredPage));
        def_page_epoch_ = 1u;
    }
    last_cbuf_block_ = nullptr;
    last_cbuf_ver_ = 0u;
    std::memset(cbuf_tracked_size_, 0, sizeof(cbuf_tracked_size_));
    std::memset(inline_scanned_, 0, sizeof(inline_scanned_));
}




[[gnu::noinline]] void Stage1FrontEnd::BindConstBufferFast(uint32_t st_idx, uint32_t v) {
    BindConstBufferInline(st_idx, v);
}

// Preserve the version visible to earlier deferred draws before modifying guest bytes.
[[gnu::noinline]] void Stage1FrontEnd::PrepareInlineCbuf(uint64_t cb_va, uint32_t cb_sz) {
    const uint32_t size = cb_sz ? cb_sz : 65536u;
    if (last_inline_cb_va_ == cb_va && last_inline_cb_epoch_ == cb_inline_epoch_ &&
        last_inline_cb_size_ >= size) return;
    const uint64_t end = cb_va + size;
    if (__builtin_expect(prep_valid_mask_ != 0u, 0)) {
    for (uint32_t pi = 0u; pi < 4u; ++pi) {
        if ((prep_valid_mask_ & (1u << pi)) == 0u) continue;
        const auto& pc = prep_cache_[pi];
        if (pc.va == cb_va && end <= pc.end && !pc.other_overlap) {
            InvalidateCbufFrameCacheRange(cb_va, size, /*mark_inline_bits=*/false);
            cbuf_dirty_mask_[0] |= pc.mask[0];
            cbuf_dirty_mask_[1] |= pc.mask[1];
            cbuf_dirty_mask_[2] |= pc.mask[2];
            cbuf_dirty_mask_[3] |= pc.mask[3];
            cbuf_dirty_mask_[4] |= pc.mask[4];
            last_prep_va_ = pc.va;
            last_prep_end_ = pc.end;
            std::memcpy(last_prep_mask_, pc.mask, sizeof(last_prep_mask_));
            last_prep_ok_ = true;
            last_inline_cb_va_ = cb_va;
            last_inline_cb_epoch_ = cb_inline_epoch_;
            last_inline_cb_size_ = size;
            return;
        }
    }
    }
    bool mark_ok = true;
    if (__builtin_expect(def_cb_pending_ != 0u, 0)) {
        const uint64_t b0 = cb_va >> 16;
        const uint64_t b1 = (cb_va + size - 1ull) >> 16;
        if (b0 == b1) {
            const auto& page = deferred_pages_[((b0 ^ (b0 >> 12)) & 4095u)];
            const uint16_t btag = static_cast<uint16_t>((b0 >> 12) & 0x7FFFu);
            const auto& checked = inline_scanned_[((cb_va >> 8) ^ (cb_va >> 20)) & 127u];
            const size_t start = (checked.gva == cb_va && checked.size >= size) ? checked.end : 0;
            const uint64_t wmask = CbufKbMask(static_cast<uint32_t>(cb_va & 0xFFFFu),
                                              static_cast<uint32_t>((cb_va + size - 1ull) & 0xFFFFu));
            if (page.epoch == def_page_epoch_ && page.version > start &&
                (page.tag == btag || page.tag == 0xFFFFu) &&
                (page.kb_mask & wmask) != 0ull) {
                mark_ok = MarkInlineCbufInternal(cb_va, size);
            }
        } else {
            mark_ok = MarkInlineCbufInternal(cb_va, size);
        }
    }

    RecordInlineCbufBit(cb_va);
    InvalidateCbufFrameCacheRange(cb_va, size, /*mark_inline_bits=*/true);
    const auto& first = cbuf_candidates_[CbufBindingBucket(cb_va)];
    const auto& last = cbuf_candidates_[CbufBindingBucket(end - 1u)];
    uint32_t hit_mask[5]{};
    bool other_overlap = false;
    const uint32_t st_max = ((cbuf_bound_mask_[2] | cbuf_bound_mask_[3] | cbuf_bound_mask_[4]) != 0u) ? 5u : 2u;
    for (uint32_t st = 0; st < st_max; ++st) {
        uint32_t bm = cbuf_bound_mask_[st];
        if (size <= 65536u) bm &= first[st] | last[st];
        while (bm != 0) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            const uint64_t bound = bound_cbuf_va_[st][sl];
            if (bound != cb_va) {
                if (bound >= end || bound + CbufSpanSize(bound_cbuf_size_[st][sl]) <= cb_va) continue;
                other_overlap = true;
                const uint32_t hb = static_cast<uint32_t>((((bound >> 8) ^ (bound >> 20)) & (kCbufCacheSets - 1u)) << 1);
                if (cbuf_frame_cache_[hb].gva == bound) cbuf_frame_cache_[hb].epoch = 0;
                if (cbuf_frame_cache_[hb + 1u].gva == bound) cbuf_frame_cache_[hb + 1u].epoch = 0;
            }
            const uint32_t bit = 1u << sl;
            hit_mask[st] |= bit;
            cbuf_dirty_mask_[st] |= bit;
            if ((cbuf_is_inline_mask_[st] & bit) == 0u) {
                cbuf_is_inline_mask_[st] |= bit;
                ++cbuf_ver_;
            }
        }
    }
    if (mark_ok) {
        const uint32_t pslot = prep_cache_next_++ & 3u;
        auto& pc = prep_cache_[pslot];
        prep_valid_mask_ |= static_cast<uint8_t>(1u << pslot);
        pc.va = cb_va;
        pc.end = end;
        pc.mask[0] = hit_mask[0];
        pc.mask[1] = hit_mask[1];
        pc.mask[2] = hit_mask[2];
        pc.mask[3] = hit_mask[3];
        pc.mask[4] = hit_mask[4];
        pc.other_overlap = other_overlap;
        RecomputePrepSummary();
        if (!other_overlap) {
            last_prep_va_ = cb_va;
            last_prep_end_ = end;
            std::memcpy(last_prep_mask_, hit_mask, sizeof(last_prep_mask_));
            last_prep_ok_ = true;
        }
    }
    last_inline_cb_va_ = cb_va;
    last_inline_cb_epoch_ = cb_inline_epoch_;
    last_inline_cb_size_ = size;
}



void Stage1FrontEnd::MarkInlineCbuf(uint64_t gva, uint64_t size) {
    (void)MarkInlineCbufInternal(gva, size);
}

bool Stage1FrontEnd::MarkInlineCbufInternal(uint64_t gva, uint64_t size) {
    if (gva < 0x100000ull || size == 0 || def_cb_pending_ == 0u) return true;
    const uint64_t end = gva + size;
    const uint64_t b0 = gva >> 16;
    const uint64_t b1 = (end - 1ull) >> 16;
    auto& checked = inline_scanned_[((gva >> 8) ^ (gva >> 20)) & 127u];
    size_t start = (checked.gva == gva && checked.size >= size) ? checked.end : 0;
    // Exact 64 KiB block tag + 1 KiB bitmask rejects non-overlapping writes (e.g. QMDs
    // or other buffers sharing a 64 KiB pool with deferred CBUFs, or hash collisions) in O(1),
    // and narrows any real scan to [min_first_draw, cur_n).
    if (__builtin_expect(b1 - b0 < 64ull, 1)) {
        size_t min_first = draw_resources_.size();
        for (uint64_t block = b0; ; ++block) {
            const auto& page = deferred_pages_[CbufPageBucket(block)];
            if (page.epoch == def_page_epoch_ && page.version > start) {
                const uint16_t btag = static_cast<uint16_t>((block >> 12) & 0x7FFFu);
                if (page.tag == btag || page.tag == 0xFFFFu) {
                    const uint32_t lo = (block == b0) ? static_cast<uint32_t>(gva & 0xFFFFu) : 0u;
                    const uint32_t hi = (block == b1) ? static_cast<uint32_t>((end - 1ull) & 0xFFFFu) : 65535u;
                    if ((page.kb_mask & CbufKbMask(lo, hi)) != 0ull) {
                        if (page.first_draw < min_first) min_first = page.first_draw;
                    }
                }
            }
            if (block == b1) break;
        }
        if (min_first >= draw_resources_.size()) return true;
        if (min_first > start) start = min_first;
    }
    uint64_t last_bva = 0, last_hva = 0;
    uint32_t last_bsz = 0;
    bool complete = true;
    const DrawCbufBlock* prev_blk = nullptr;
    for (size_t i = start; i < draw_resources_.size(); ++i) {
        DrawCbufBlock* blk = draw_resources_[i].cbufs;
        if (blk == nullptr || blk == prev_blk) continue;
        prev_blk = blk;
        for (uint32_t st = 0; st < 3u; ++st) {
            uint32_t def = blk->guest_mask[st] & ~blk->valid_mask[st];
            while (def != 0) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(def));
                def &= def - 1u;
                auto& entry = blk->Entry(st, sl);
                const uint64_t bva = entry.guest_va;
                const uint32_t bsz = entry.size ? entry.size : 256u;
                if (bva < end && (bva + bsz) > gva) {
                    RecordInlineCbufBit(bva);
                    uint64_t hva = 0;
                    if (bva == last_bva && bsz <= last_bsz && last_hva != 0) {
                        hva = last_hva;
                    } else if (SnapshotGuestCbuf(bva, bsz, &hva)) {
                        last_bva = bva;
                        last_bsz = bsz;
                        last_hva = hva;
                    }
                    if (hva != 0) {
                        entry.host_va = hva;
                        // Sole writer (Stage1FrontEnd); release store publishes entry.host_va to prefix planner.
                        __atomic_store_n(&blk->valid_mask[st], blk->valid_mask[st] | (1u << sl), __ATOMIC_RELEASE);
                        if (blk == last_cbuf_block_) last_cbuf_block_ = nullptr;
                        if (def_cb_pending_ > 0) --def_cb_pending_;
                        ++cbuf_ver_;
                    } else {
                        complete = false;
                    }
                }
            }
        }
    }
    if (complete) checked = {gva, size, draw_resources_.size()};
    return complete;
}

void Stage1FrontEnd::RecordShaderVa(uint32_t stage, uint64_t va) {
    if (va == 0 || stage >= 6 || discovered_shaders_.size() >= 256) return;
    if (__builtin_expect(last_rec_shader_va_[stage] == va, 1)) return;
    for (const auto& s : discovered_shaders_) {
        if (s.gpu_va == va && s.stage == stage) {
            last_rec_shader_va_[stage] = va;
            return;
        }
    }
    last_rec_shader_va_[stage] = va;
    discovered_shaders_.push_back({stage, va});
}

void Stage1FrontEnd::BindChannel() {
    RefreshSubchFlags();
    ChannelState& c = channels_[cur_channel_];
    compute_regs_ = c.compute_regs;
    compute_jit_ctx_.fast_regs = c.compute_regs;
    compute_jit_ctx_.data_ram = c.dram;
    jit_ctx_.data_ram = c.dram;
    mme64_.ShareDataRam(c.dram);
    compute_mme64_.ShareDataRam(c.dram);
    compute_on3d_mme64_.ShareDataRam(c.dram);
    UpdateFast3dFlags();
}

void Stage1FrontEnd::SelectChannel(int32_t id) {
    if (channels_[cur_channel_].id == id) return;
    uint32_t slot = 0;
    while (slot < channel_count_ && channels_[slot].id != id) ++slot;
    if (slot == channel_count_) {
        if (channel_count_ == kMaxChannels) return; // table full: keeps sharing the current channel's state
        channels_[channel_count_++].id = id;
    }
    SwitchChannel(slot);
}

void Stage1FrontEnd::Swap3dOwner(uint32_t target) {
    if (target == active_3d_channel_) return;
    if (zpass_seg_start_ != UINT32_MAX) FlushOpenOccSpan();
    ChannelState& o = channels_[active_3d_channel_];
    InvalidateSubseqFold();
    jit_ctx_.cb_fast_rem = 0u;
    o.rt_dirty = (jit_ctx_.state_dirty_mask & kDirtyRt) != 0u;
    std::memcpy(o.regs, regs_, kNumRegs * sizeof(uint32_t));
    if (shadow_dirty_cnt_ != 0u || o.shadow_dirty_cnt != 0u) {
        std::memcpy(o.shadow_regs, shadow_regs_, kNumRegs * sizeof(uint32_t));
        std::memcpy(o.shadow_saved, shadow_saved_, kNumRegs * sizeof(uint8_t));
    }
    o.shadow_dirty_cnt = shadow_dirty_cnt_;
    o.shadow_ram_mode = shadow_ram_mode_;
    if (shadow_dirty_cnt_ != 0u) {
        for (size_t m = 0x80u; m < kNumRegs; ++m) {
            if (shadow_saved_[m]) method_needs_action_[m] &= ~static_cast<uint8_t>(2u);
        }
    }
    o.zeta_va = current_zeta_va_;
    o.tic_pool_va = tic_pool_va_;
    o.tsc_pool_va = tsc_pool_va_;
    o.program_region_va = program_region_va_;
    std::memcpy(o.bound_cbuf_va, bound_cbuf_va_, sizeof(bound_cbuf_va_));
    std::memcpy(o.bound_cbuf_size, bound_cbuf_size_, sizeof(bound_cbuf_size_));
    std::memcpy(o.cbuf_bound_mask, cbuf_bound_mask_, sizeof(cbuf_bound_mask_));
    if (root_tables_loaded_ || o.root_tables_loaded) {
        std::memcpy(o.root_tables, root_tables_, sizeof(root_tables_));
    }
    o.root_table_sel = root_table_sel_;
    o.root_table_off = root_table_off_;
    o.root_tables_loaded = root_tables_loaded_;
    o.mme_write_offset = mme_write_offset_;
    o.mme_bind_ptr = mme_bind_ptr_;

    active_3d_channel_ = target;
    const ChannelState& n = channels_[target];
    const bool prev_had_shadow = (shadow_dirty_cnt_ != 0u);
    std::memcpy(regs_, n.regs, kNumRegs * sizeof(uint32_t));
    if (n.shadow_dirty_cnt != 0u) {
        std::memcpy(shadow_regs_, n.shadow_regs, kNumRegs * sizeof(uint32_t));
        std::memcpy(shadow_saved_, n.shadow_saved, kNumRegs * sizeof(uint8_t));
    } else if (prev_had_shadow) {
        std::memset(shadow_saved_, 0, kNumRegs * sizeof(uint8_t));
    }
    shadow_dirty_cnt_ = n.shadow_dirty_cnt;
    if (shadow_dirty_cnt_ != 0u) {
        for (size_t m = 0x80u; m < kNumRegs; ++m) {
            if (shadow_saved_[m]) method_needs_action_[m] |= 2u;
        }
    }
    RebuildShadowBlkMask();
    SetShadowRamMode(n.shadow_ram_mode);
    cached_prog_simple_ = false;
    jit_ctx_.state_dirty_mask |= kDirtyProg;
    UpdateFast3dFlags();
    regs_[kM3dMmeShadowRamControl] = (regs_[kM3dMmeShadowRamControl] & ~3u) | shadow_ram_mode_;
    current_zeta_va_ = n.zeta_va;
    tic_pool_va_ = n.tic_pool_va;
    tsc_pool_va_ = n.tsc_pool_va;
    program_region_va_ = n.program_region_va;
    std::memcpy(bound_cbuf_va_, n.bound_cbuf_va, sizeof(bound_cbuf_va_));
    std::memcpy(bound_cbuf_size_, n.bound_cbuf_size, sizeof(bound_cbuf_size_));
    std::memcpy(cbuf_bound_mask_, n.cbuf_bound_mask, sizeof(cbuf_bound_mask_));
    if (n.root_tables_loaded) {
        std::memcpy(root_tables_, n.root_tables, sizeof(root_tables_));
    }
    root_table_sel_ = n.root_table_sel;
    root_table_off_ = n.root_table_off;
    root_tables_loaded_ = n.root_tables_loaded;
    root_tables_dirty_ = root_tables_loaded_;
    root_tables_host_va_ = 0;
    mme_write_offset_ = n.mme_write_offset;
    mme_bind_ptr_ = n.mme_bind_ptr;
    std::memset(cbuf_host_va_, 0, sizeof(cbuf_host_va_));
    std::memset(cbuf_host_sz_, 0, sizeof(cbuf_host_sz_));
    std::memset(cbuf_tracked_size_, 0, sizeof(cbuf_tracked_size_));
    std::memset(cbuf_candidates_, 0, sizeof(cbuf_candidates_));
    for (uint32_t st = 0; st < 5u; ++st) {
        cbuf_dirty_mask_[st] = cbuf_bound_mask_[st];
        uint32_t im = 0u;
        uint32_t bm = cbuf_bound_mask_[st];
        while (bm != 0u) {
            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            const uint64_t va = bound_cbuf_va_[st][sl];
            IndexCbuf(st, sl, va, bound_cbuf_size_[st][sl]);
            if (IsInlineCbuf(va)) im |= (1u << sl);
        }
        cbuf_is_inline_mask_[st] = im;
    }
    ++cbuf_ver_;
    last_cbuf_ver_ = 0;
    last_cbuf_stages_ = 0;
    last_cbuf_block_ = nullptr;
    last_inline_cb_va_ = 0;
    last_inline_cb_epoch_ = 0;
    InvalidateAllPrepCache();
    prep_cache_next_ = 0u;
    current_cb_page_va_ = 0;
    current_cb_page_ptr_ = nullptr;
    jit_ctx_.state_dirty_mask = kDirtyAll | (n.rt_dirty ? kDirtyRt : 0u);
    channel_rt_stale_ = true;
    st_cache_raw_valid_ = false;
}

void Stage1FrontEnd::Swap2dOwner(uint32_t target) {
    if (target == active_2d_channel_) return;
    std::memcpy(channels_[active_2d_channel_].fermi2d_regs, fermi2d_regs_, sizeof(fermi2d_regs_));
    active_2d_channel_ = target;
    std::memcpy(fermi2d_regs_, channels_[target].fermi2d_regs, sizeof(fermi2d_regs_));
}

void Stage1FrontEnd::SwitchChannel(uint32_t slot) {
    if (slot == cur_channel_) return;
    if (zpass_seg_start_ != UINT32_MAX) FlushOpenOccSpan();
    MarkComputeBarrier(0u);
    ChannelState& o = channels_[cur_channel_];
    o.rem_words = rem_words_;
    o.rem_mode = rem_mode_;
    o.rem_method = rem_method_;
    o.rem_subch = rem_subch_;
    o.split_method_end = split_method_end_;
    o.parked_split_count = parked_split_count_;
    if (parked_split_count_ != 0u || o.parked_split_count != 0u) {
        std::memcpy(o.parked_splits, parked_splits_, sizeof(parked_splits_));
    }
    o.pend_method = pending_macro_method_;
    o.pend_subch = pending_macro_subch_;
    o.pend_p0_gva = pending_macro_p0_gva_;
    o.pend_p0_indirect = pending_macro_p0_indirect_;
    o.pend_p1_gva = pending_macro_p1_gva_;
    o.pend_p1_indirect = pending_macro_p1_indirect_;
    if (pending_macro_count_ != 0u || !o.pend_words.empty()) {
        o.pend_words.assign(pending_macro_buf_, pending_macro_buf_ + pending_macro_count_);
    }
    o.sem_addr = pull_sem_addr_;
    o.sem_payload = pull_sem_payload_;
    o.amp_sem_addr = amp_sem_addr_;
    o.amp_sem_payload = amp_sem_payload_;
    o.wfi_pending = wfi_pending_;
    std::memcpy(o.subch_class, subch_class_, sizeof(subch_class_));
    o.dma_sem_addr = dma_sem_addr_;
    o.dma_sem_payload = dma_sem_payload_;
    o.dma_src_addr = dma_src_addr_;
    o.dma_dst_addr = dma_dst_addr_;
    o.dma_pitch_in = dma_pitch_in_;
    o.dma_pitch_out = dma_pitch_out_;
    o.dma_line_len = dma_line_len_;
    o.dma_line_count = dma_line_count_;
    std::memcpy(o.dma_remap, dma_remap_, sizeof(dma_remap_));
    std::memcpy(o.dma_dst_params, dma_dst_params_, sizeof(dma_dst_params_));
    std::memcpy(o.dma_src_params, dma_src_params_, sizeof(dma_src_params_));
    o.dma_src_origin_x = dma_src_origin_x_;
    o.dma_src_origin_y = dma_src_origin_y_;
    o.dma_dst_origin_x = dma_dst_origin_x_;
    o.dma_dst_origin_y = dma_dst_origin_y_;
    std::memcpy(o.upload, upload_, sizeof(upload_));
    o.compute_mme_write_offset = compute_mme_write_offset_;
    o.compute_mme_bind_ptr = compute_mme_bind_ptr_;
    o.compute_tex_cb_index = compute_tex_cb_index_;

    cur_channel_ = slot;
    const ChannelState& n = channels_[slot];
    rem_words_ = n.rem_words;
    rem_mode_ = n.rem_mode;
    rem_method_ = n.rem_method;
    rem_subch_ = n.rem_subch;
    split_method_end_ = n.split_method_end;
    parked_split_count_ = n.parked_split_count;
    if (parked_split_count_ != 0u) {
        std::memcpy(parked_splits_, n.parked_splits, sizeof(parked_splits_));
    }
    pending_macro_method_ = n.pend_method;
    pending_macro_subch_ = n.pend_subch;
    pending_macro_p0_gva_ = n.pend_p0_gva;
    pending_macro_p0_indirect_ = n.pend_p0_indirect;
    pending_macro_p1_gva_ = n.pend_p1_gva;
    pending_macro_p1_indirect_ = n.pend_p1_indirect;
    pending_macro_count_ = static_cast<uint32_t>(n.pend_words.size());
    if (pending_macro_count_ != 0u) {
        std::memcpy(pending_macro_buf_, n.pend_words.data(), pending_macro_count_ * sizeof(uint32_t));
    }
    pull_sem_addr_ = n.sem_addr;
    pull_sem_payload_ = n.sem_payload;
    amp_sem_addr_ = n.amp_sem_addr;
    amp_sem_payload_ = n.amp_sem_payload;
    wfi_pending_ = n.wfi_pending;
    std::memcpy(subch_class_, n.subch_class, sizeof(subch_class_));
    dma_sem_addr_ = n.dma_sem_addr;
    dma_sem_payload_ = n.dma_sem_payload;
    dma_src_addr_ = n.dma_src_addr;
    dma_dst_addr_ = n.dma_dst_addr;
    dma_pitch_in_ = n.dma_pitch_in;
    dma_pitch_out_ = n.dma_pitch_out;
    dma_line_len_ = n.dma_line_len;
    dma_line_count_ = n.dma_line_count;
    std::memcpy(dma_remap_, n.dma_remap, sizeof(dma_remap_));
    std::memcpy(dma_dst_params_, n.dma_dst_params, sizeof(dma_dst_params_));
    std::memcpy(dma_src_params_, n.dma_src_params, sizeof(dma_src_params_));
    dma_src_origin_x_ = n.dma_src_origin_x;
    dma_src_origin_y_ = n.dma_src_origin_y;
    dma_dst_origin_x_ = n.dma_dst_origin_x;
    dma_dst_origin_y_ = n.dma_dst_origin_y;
    std::memcpy(upload_, n.upload, sizeof(upload_));
    compute_mme_write_offset_ = n.compute_mme_write_offset;
    compute_mme_bind_ptr_ = n.compute_mme_bind_ptr;
    compute_tex_cb_index_ = n.compute_tex_cb_index;
    suspend_now_ = n.suspended;
    BindChannel();
}

void Stage1FrontEnd::ClearSemTable(uint32_t min_cap) {
    uint32_t cap = kInitialSemSlots;
    while (cap < min_cap) cap *= 2u;
    if (sem_table_.size() != cap) {
        sem_table_.assign(cap, SemEntry{});
    } else {
        std::fill(sem_table_.begin(), sem_table_.end(), SemEntry{});
    }
    sem_table_mask_ = cap - 1u;
    sem_table_shift_ = 64u - static_cast<uint32_t>(__builtin_ctz(cap));
    sem_table_used_ = 0u;
    sem_producer_epoch_ = 1;
    sem_words_.Clear();
}

void Stage1FrontEnd::GrowSemTable() {
    const uint32_t old_cap = sem_table_mask_ + 1u;
    // A parser-owned release may still be waiting for the guest snapshot or
    // fence. Growing past the wire limit must never discard a pending value.
    if (old_cap > UINT32_MAX / 2u) return;
    const uint32_t new_cap = old_cap * 2u;
    const uint32_t new_mask = new_cap - 1u;
    const uint32_t new_shift = 64u - static_cast<uint32_t>(__builtin_ctz(new_cap));
    std::vector<SemEntry> next(new_cap);
    uint32_t used = 0u;
    for (const auto& e : sem_table_) {
        if (e.addr == 0ull) continue;
        const uint32_t h = static_cast<uint32_t>(((e.addr >> 2) * 11400714819323198485ull) >> new_shift);
        for (uint32_t p = 0u; p < new_cap; ++p) {
            SemEntry& dst = next[(h + p) & new_mask];
            if (dst.addr == 0ull) {
                dst = e;
                ++used;
                break;
            }
        }
    }
    sem_table_.swap(next);
    sem_table_mask_ = new_mask;
    sem_table_shift_ = new_shift;
    sem_table_used_ = used;
}

bool Stage1FrontEnd::SemaphoreWord(uint64_t addr, uint32_t* out) const {
    for (uint32_t h = SemSlotHash(addr), p = 0u; p <= sem_table_mask_; ++p) {
        const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
        if (e.addr == addr) {
            *out = e.value;
            return true;
        }
        if (e.addr == 0) break;
    }
    if (gpu_va_fn_ != nullptr) {
        if (const uint8_t* p8 = gpu_va_fn_(addr, gpu_va_user_)) {
            if (__builtin_expect(raw_capture_active_, 0)) NoteRawCaptureReadRange(addr, 4u);
            std::memcpy(out, p8, 4);
            return true;
        }
    }
    return false;
}

bool Stage1FrontEnd::IsGpuReleasedSemaphore(uint64_t addr) const {
    if (addr == 0) return false;
    for (uint32_t h = SemSlotHash(addr), p = 0u; p <= sem_table_mask_; ++p) {
        const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
        if (e.addr == 0) return false;
        if (e.addr == addr) return (e.flags & 1u) != 0u;
    }
    return false;
}

void Stage1FrontEnd::MarkExternalUnmetSemaphore(uint64_t addr) {
    ++report_generation_;
    ++parked_match_gen_;
    if (addr == 0) return;
    if (sem_table_used_ * 2u >= (sem_table_mask_ + 1u)) {
        GrowSemTable();
    }
    for (uint32_t h = SemSlotHash(addr), p = 0u; p <= sem_table_mask_; ++p) {
        SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
        if (e.addr == addr) {
            if ((e.flags & 1u) == 0u) e.flags |= 2u;
            return;
        }
        if (e.addr == 0) {
            ++sem_table_used_;
            sem_words_.Add(addr);
            e.addr = addr;
            e.value = 0;
            e.flags = 2u;
            return;
        }
    }
}

uint32_t Stage1FrontEnd::ReduceSemaphoreValue(uint32_t op, bool is_signed, uint32_t cur, uint32_t payload) {
    switch (op & 7u) {
    case 0u: return cur + payload;
    case 1u: return is_signed
                        ? static_cast<uint32_t>(std::min(static_cast<int32_t>(cur), static_cast<int32_t>(payload)))
                        : std::min(cur, payload);
    case 2u: return is_signed
                        ? static_cast<uint32_t>(std::max(static_cast<int32_t>(cur), static_cast<int32_t>(payload)))
                        : std::max(cur, payload);
    case 3u: return (cur >= payload) ? 0u : (cur + 1u);
    case 4u: return (cur == 0u || cur > payload) ? payload : (cur - 1u);
    case 5u: return cur & payload;
    case 6u: return cur | payload;
    default: return cur ^ payload;
    }
}

uint64_t Stage1FrontEnd::ReduceSemaphoreValue64(uint32_t op, bool is_signed, uint64_t cur, uint64_t payload) {
    switch (op & 7u) {
    case 0u: return cur + payload;
    case 1u: return is_signed
                        ? static_cast<uint64_t>(std::min(static_cast<int64_t>(cur), static_cast<int64_t>(payload)))
                        : std::min(cur, payload);
    case 2u: return is_signed
                        ? static_cast<uint64_t>(std::max(static_cast<int64_t>(cur), static_cast<int64_t>(payload)))
                        : std::max(cur, payload);
    case 3u: return (cur >= payload) ? 0ull : (cur + 1ull);
    case 4u: return (cur == 0ull || cur > payload) ? payload : (cur - 1ull);
    case 5u: return cur & payload;
    case 6u: return cur | payload;
    default: return cur ^ payload;
    }
}

uint32_t Stage1FrontEnd::MapHostDmaReductionOp(uint32_t host_op) {
    // Host channel (SEMAPHORED/SEM_EXECUTE bits 30:27) and Copy Engine (LAUNCH_DMA bits 17:14)
    // encode: 0=IMIN, 1=IMAX, 2=IXOR, 3=IAND, 4=IOR, 5=IADD, 6=INC, 7=DEC.
    // Map to 3D/Compute/QMD reduction enum (0=ADD, 1=MIN, 2=MAX, 3=INC, 4=DEC, 5=AND, 6=OR, 7=XOR).
    static constexpr uint8_t kMap[8] = {1u, 2u, 7u, 5u, 6u, 0u, 3u, 4u};
    return kMap[host_op & 7u];
}

bool Stage1FrontEnd::AcquireMet(uint64_t addr, uint32_t op, uint64_t value, uint8_t* out_prod_mask,
                               uint64_t* cpu_poll_generation, bool is_64b,
                               bool* out_need_cs_bar) const {
    if (out_prod_mask) *out_prod_mask = kProdNone;
    if (out_need_cs_bar) *out_need_cs_bar = false;
    const int32_t cur_ch_id = channels_[cur_channel_].id;
    const uint32_t v32 = static_cast<uint32_t>(value);
    auto match32 = [&](uint32_t cur) -> bool {
        switch (op) {
        case 1u: return cur == v32;
        case 4u:
        case 6u: return cur >= v32;
        case 5u: return static_cast<int32_t>(cur - v32) >= 0;
        case 8u: return (cur & v32) != 0u;
        case 9u: return (cur & v32) == 0u;
        default: return true;
        }
    };
    auto match64 = [&](uint64_t cur) -> bool {
        switch (op) {
        case 1u: return cur == value;
        case 4u:
        case 6u: return cur >= value;
        case 5u: return static_cast<int64_t>(cur - value) >= 0;
        case 8u: return (cur & value) != 0ull;
        case 9u: return (cur & value) == 0ull;
        default: return true;
        }
    };
    if (is_64b) {
        auto read_sem_entry = [&](uint64_t a, uint32_t* out_val, uint8_t* out_flags, uint8_t* out_pm,
                                  uint32_t* out_cseq = nullptr, int32_t* out_rch = nullptr) -> bool {
            for (uint32_t h = SemSlotHash(a), p = 0u; p <= sem_table_mask_; ++p) {
                const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
                if (e.addr == 0) break;
                if (e.addr == a) {
                    if (out_val) *out_val = e.value;
                    if (out_flags) *out_flags = e.flags;
                    if (out_pm) *out_pm = e.ProducerMask(sem_producer_epoch_);
                    if (out_cseq) *out_cseq = e.release_cs_seq;
                    if (out_rch) *out_rch = e.release_ch;
                    return true;
                }
            }
            return false;
        };
        uint32_t lo = 0u, hi = 0u, rel_cs = 0u;
        int32_t rel_ch = -1;
        uint8_t fl = 0u, pm = kProdNone;
        const bool has_lo = read_sem_entry(addr, &lo, &fl, &pm, &rel_cs, &rel_ch);
        if (has_lo) {
            if ((fl & 1u) == 0u && (fl & 2u) != 0u) return true;
            if (!read_sem_entry(addr + 4ull, &hi, nullptr, nullptr)) {
                if (gpu_va_fn_ != nullptr) {
                    if (const uint8_t* p8 = gpu_va_fn_(addr + 4ull, gpu_va_user_)) std::memcpy(&hi, p8, 4);
                }
            }
            if (match64((static_cast<uint64_t>(hi) << 32) | lo)) {
                if ((fl & 1u) != 0u) {
                    if (out_prod_mask) *out_prod_mask = pm;
                    if (out_need_cs_bar) *out_need_cs_bar = (rel_ch != cur_ch_id || rel_cs > last_cs_bar_seq_);
                }
                return true;
            }
        }
        uint32_t mlo = 0u, mhi = 0u, mrel_cs = 0u;
        int32_t mrel_ch = -1;
        uint8_t mfl = 0u, mpm = kProdNone;
        if (read_sem_entry(addr + 0x1000ull, &mlo, &mfl, &mpm, &mrel_cs, &mrel_ch) && (mfl & 1u) != 0u) {
            if (!read_sem_entry(addr + 0x1004ull, &mhi, nullptr, nullptr)) mhi = 0u;
            if (match64((static_cast<uint64_t>(mhi) << 32) | mlo) &&
                sem_first_page_fn_ != nullptr && sem_first_page_fn_(addr, sem_first_page_user_)) {
                if (out_prod_mask) *out_prod_mask = mpm;
                if (out_need_cs_bar) *out_need_cs_bar = (mrel_ch != cur_ch_id || mrel_cs > last_cs_bar_seq_);
                return true;
            }
        }
        if (gpu_va_fn_ != nullptr && addr >= 0x100000ull) {
            const uint8_t* p0 = gpu_va_fn_(addr, gpu_va_user_);
            const uint8_t* p1 = gpu_va_fn_(addr + 4ull, gpu_va_user_);
            if (p0 != nullptr && p1 != nullptr) {
                if (cpu_poll_generation) *cpu_poll_generation = report_generation_;
                uint32_t glo = 0u, ghi = 0u;
                std::memcpy(&glo, p0, 4);
                std::memcpy(&ghi, p1, 4);
                return match64((static_cast<uint64_t>(ghi) << 32) | glo);
            }
        }
        return !has_lo;
    }
    // A parked channel may be tested thousands of times per submission.
    // Cache only a negative probe of the parser-owned report table. Guest
    // memory, address translation and mirror eligibility remain live.
    if (cpu_poll_generation && *cpu_poll_generation == report_generation_ && gpu_va_fn_ != nullptr) {
        if (const uint8_t* p8 = gpu_va_fn_(addr, gpu_va_user_)) {
            if (__builtin_expect(raw_capture_active_, 0)) NoteRawCaptureReadRange(addr, 4u);
            uint32_t stored;
            std::memcpy(&stored, p8, 4);
            return match32(stored);
        }
    }
    bool mirror_candidate = false;
    auto check_mirrored_second_page = [&]() -> bool {
        const uint64_t mirror_src = addr + 0x1000ull;
        for (uint32_t h = SemSlotHash(mirror_src), p = 0u; p <= sem_table_mask_; ++p) {
            const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
            if (e.addr == 0) break;
            if (e.addr == mirror_src && (e.flags & 1u) != 0u && match32(e.value)) {
                mirror_candidate = true;
                if (sem_first_page_fn_ == nullptr || !sem_first_page_fn_(addr, sem_first_page_user_)) return false;
                if (out_prod_mask) *out_prod_mask = e.ProducerMask(sem_producer_epoch_);
                if (out_need_cs_bar) *out_need_cs_bar = (e.release_ch != cur_ch_id || e.release_cs_seq > last_cs_bar_seq_);
                return true;
            }
        }
        return false;
    };
    for (uint32_t h = SemSlotHash(addr), p = 0u; p <= sem_table_mask_; ++p) {
        const SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
        if (e.addr == 0) break;
        if (e.addr != addr) continue;
        // An acquire address that was never GPU-released and already had to be forced at EndFrame
        // is a CPU/display-signaled external fence (e.g. swapchain acquire); don't stall graphics on it.
        if ((e.flags & 1u) == 0u && (e.flags & 2u) != 0u) return true;
        if (match32(e.value)) {
            if ((e.flags & 1u) != 0u) {
                if (out_prod_mask) *out_prod_mask = e.ProducerMask(sem_producer_epoch_);
                if (out_need_cs_bar) *out_need_cs_bar = (e.release_ch != cur_ch_id || e.release_cs_seq > last_cs_bar_seq_);
            }
            return true;
        }
        if (check_mirrored_second_page()) return true;
        uint32_t stored = 0; // the CPU may advance a released word too
        if (cpu_poll_generation && !mirror_candidate) *cpu_poll_generation = report_generation_;
        const uint8_t* p8 = gpu_va_fn_ != nullptr ? gpu_va_fn_(addr, gpu_va_user_) : nullptr;
        if (p8 != nullptr) std::memcpy(&stored, p8, 4);
        return p8 != nullptr && match32(stored);
    }
    if (check_mirrored_second_page()) return true;
    // Cross-channel GPU-to-GPU sync uses EQ/AND/NOR/Ampere GEQ; if the producing channel has
    // not released this address yet (e.g. first frame or async compute submitted ahead of graphics),
    // verify against guest memory so the consumer parks until the matching release arrives.
    // Legacy SEMAPHORED op==4 (GEQ) paces a channel against the guest CPU, which is already ahead of Stage 1.
    if ((op == 1u || op == 5u || op == 6u || op == 8u || op == 9u) &&
        gpu_va_fn_ != nullptr && addr >= 0x100000ull) {
        if (const uint8_t* p8 = gpu_va_fn_(addr, gpu_va_user_)) {
            if (__builtin_expect(raw_capture_active_, 0)) NoteRawCaptureReadRange(addr, 4u);
            if (cpu_poll_generation && !mirror_candidate) *cpu_poll_generation = report_generation_;
            uint32_t stored = 0;
            std::memcpy(&stored, p8, 4);
            return match32(stored);
        }
    }
    return true;
}

uint64_t Stage1FrontEnd::NextInlineSemTsNs() {
    uint64_t t = (guest_clock_fn_ != nullptr) ? guest_clock_fn_(guest_clock_user_) : platform::NowNs();
    if (t <= inline_sem_ts_seq_) t = inline_sem_ts_seq_ + 1024ull;
    inline_sem_ts_seq_ = t;
    return t;
}

void Stage1FrontEnd::ReleaseSemaphore(uint64_t addr, uint32_t payload, bool long_report, ReleasePoint point) {
    ++report_generation_;
    const uint8_t prod_mask = channels_[cur_channel_].producer_mask;
    const int32_t ch_id = channels_[cur_channel_].id;
    if (sem_table_used_ * 2u >= (sem_table_mask_ + 1u)) {
        GrowSemTable();
    }
    if (addr != 0) {
        for (uint32_t h = SemSlotHash(addr), p = 0u; p <= sem_table_mask_; ++p) {
            SemEntry& e = sem_table_[(h + p) & sem_table_mask_];
            if (e.addr == addr || e.addr == 0) {
                sem_table_used_ += e.addr == 0 ? 1u : 0u;
                sem_words_.Add(addr);
                e.addr = addr;
                e.value = payload;
                e.flags = 1u; // GPU-released (clears any external_unmet mark)
                e.producer_mask = prod_mask;
                e.producer_epoch = sem_producer_epoch_;
                e.release_cs_seq = cs_launch_seq_;
                e.release_ch = ch_id;
                break;
            }
        }
        InvalidateGuestCbuf(addr, long_report ? 16u : 4u);
    }
    if (addr >= 0x100000ull) {
        last_inline_sem_ts_ns_ = 0ull;
        bool sem_rec = false;
        uint64_t local_ts_ns = 0ull;
        const size_t sem_bytes = long_report ? 16u : 4u;
        const bool sem_split_pass = MayTouchGpuWrittenSsbo(addr, sem_bytes);
        if (long_report) {
            local_ts_ns = NextInlineSemTsNs();
            // Only lock CPU-visible timestamp to inline_ts_ns when aliasing a GW SSBO or carrying a
            // non-zero semaphore payload; ordinary zero-payload frame pacing reports leave
            // last_inline_sem_ts_ns_=0 so IpcHle::AnchorSlotGpuTimestamps() keeps pacing accurate.
            if (sem_split_pass || payload != 0u) {
                last_inline_sem_ts_ns_ = local_ts_ns;
            }
            const uint32_t rep[4] = {
                payload, 0u, static_cast<uint32_t>(local_ts_ns), static_cast<uint32_t>(local_ts_ns >> 32)
            };
            sem_rec = RecordInlineSsboWrite(addr, rep, sizeof(rep), /*defer_guest=*/false, sem_split_pass);
        } else {
            sem_rec = RecordInlineSsboWrite(addr, &payload, 4u, /*defer_guest=*/false, sem_split_pass);
        }
        if (sem_rec && (sem_ex_cb_ != nullptr || sem_cb_ != nullptr) && !gpu_copies_.empty()) {
            NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), addr, sem_bytes);
        }
        if (sem_ex_cb_ != nullptr) {
            sem_ex_cb_(addr, payload, long_report, point, prod_mask, ch_id, sem_ex_cb_user_);
        } else if (sem_cb_ != nullptr) {
            sem_cb_(addr, payload, long_report, point, sem_cb_user_);
        } else if (gpu_va_fn_ != nullptr) {
            if (long_report) {
                const uint64_t rep[2] = {static_cast<uint64_t>(payload), local_ts_ns};
                WriteGuestBytes(addr, rep, sizeof(rep));
            } else {
                WriteGuestBytes(addr, &payload, sizeof(payload));
            }
        }
    }
    if (parked_channels_ != 0 && !resume_pending_) {
        for (uint32_t s = 0; s < channel_count_; ++s) {
            if (channels_[s].suspended &&
                (channels_[s].acq_addr == addr || channels_[s].acq_addr + 4ull == addr ||
                 channels_[s].acq_addr + 0x1000ull == addr || channels_[s].acq_addr + 0x1004ull == addr)) {
                resume_pending_ = true;
                ++parked_match_gen_;
                break;
            }
        }
    }
}

void Stage1FrontEnd::ReleaseSemaphore64(uint64_t addr, uint64_t payload, bool long_report, ReleasePoint point) {
    const uint32_t lo = static_cast<uint32_t>(payload & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(payload >> 32);
    if (long_report) {
        ReleaseSemaphore(addr, lo, /*long_report=*/true, point);
        ReleaseSemaphore(addr + 4ull, hi, /*long_report=*/false, point);
    } else {
        // Commit upper word before lower word so polling readers see consistent 64-bit transitions.
        ReleaseSemaphore(addr + 4ull, hi, /*long_report=*/false, point);
        ReleaseSemaphore(addr, lo, /*long_report=*/false, point);
    }
}

void Stage1FrontEnd::ExecuteAmpereSemExecute(uint32_t value) {
    const uint32_t op = value & 7u;
    const bool is_64b = ((value >> 24) & 1u) != 0u;
    const bool long_rep = ((value >> 25) & 1u) != 0u;
    if (op == 1u) { // NVC56F/NVC76F_SEM_EXECUTE_OPERATION_RELEASE
        // Official NVC56F/NVC76F_SEM_EXECUTE_RELEASE_WFI (bit 20): 0 = DIS (InputsConsumed),
        // 1 = EN (Completion). Also honor an explicit preceding host WFI (0x1E) as Completion.
        const bool wfi_en = ((value >> 20) & 1u) != 0u || wfi_pending_;
        wfi_pending_ = false;
        const ReleasePoint point = wfi_en ? ReleasePoint::Completion : ReleasePoint::InputsConsumed;
        if (is_64b) {
            ReleaseSemaphore64(amp_sem_addr_, amp_sem_payload_, long_rep, point);
        } else {
            ReleaseSemaphore(amp_sem_addr_, static_cast<uint32_t>(amp_sem_payload_), long_rep, point);
        }
        return;
    }
    if (op == 6u) { // NVC56F/NVC76F_SEM_EXECUTE_OPERATION_REDUCTION
        const bool wfi_en = ((value >> 20) & 1u) != 0u || wfi_pending_;
        wfi_pending_ = false;
        const ReleasePoint point = wfi_en ? ReleasePoint::Completion : ReleasePoint::InputsConsumed;
        const uint32_t red_op = MapHostDmaReductionOp((value >> 27) & 0xFu);
        // NVC56F/NVC76F_SEM_EXECUTE_REDUCTION_FORMAT (bit 31): 0 = SIGNED, 1 = UNSIGNED.
        const bool is_signed = ((value >> 31) & 1u) == 0u;
        if (is_64b) {
            uint32_t cur_lo = 0u, cur_hi = 0u;
            SemaphoreWord(amp_sem_addr_, &cur_lo);
            SemaphoreWord(amp_sem_addr_ + 4ull, &cur_hi);
            const uint64_t cur64 = (static_cast<uint64_t>(cur_hi) << 32) | cur_lo;
            const uint64_t res64 = ReduceSemaphoreValue64(red_op, is_signed, cur64, amp_sem_payload_);
            ReleaseSemaphore64(amp_sem_addr_, res64, long_rep, point);
        } else {
            uint32_t cur32 = 0u;
            SemaphoreWord(amp_sem_addr_, &cur32);
            const uint32_t res32 =
                ReduceSemaphoreValue(red_op, is_signed, cur32, static_cast<uint32_t>(amp_sem_payload_));
            ReleaseSemaphore(amp_sem_addr_, res32, long_rep, point);
        }
        return;
    }
    if (op == 0u || op == 2u || op == 3u || op == 4u || op == 5u) {
        // 0=ACQ_EQ, 2=ACQ_STRICT_GEQ, 3=ACQ_CIRC_GEQ, 4=ACQ_AND, 5=ACQ_NOR
        const uint32_t acq_op = (op == 0u) ? 1u
                              : (op == 2u) ? 6u
                              : (op == 3u) ? 5u
                              : (op == 4u) ? 8u
                                           : 9u;
        const uint64_t acq_val = is_64b ? amp_sem_payload_ : static_cast<uint32_t>(amp_sem_payload_);
        uint8_t acq_prod = kProdNone;
        bool acq_need_cs_bar = false;
        if (!AcquireMet(amp_sem_addr_, acq_op, acq_val, &acq_prod, nullptr, is_64b, &acq_need_cs_bar)) {
            MarkComputeBarrier(4u);
            ChannelState& ch = channels_[cur_channel_];
            ch.suspended = true;
            ch.acq_addr = amp_sem_addr_;
            ch.acq_op = acq_op;
            ch.acq_value = acq_val;
            ch.acq_is_64b = is_64b;
            ch.cpu_poll_generation = 0;
            suspend_now_ = true;
        } else if (acq_prod != kProdNone) {
            if (acq_need_cs_bar) MarkComputeBarrier(4u);
            channels_[cur_channel_].producer_mask |= static_cast<uint8_t>(acq_prod | kProdCrossChannelAcq);
        }
    }
}

void Stage1FrontEnd::ExecuteReportSemaphore(uint32_t addr_hi, uint32_t addr_lo, uint32_t payload,
                                            uint32_t report_d, bool is_3d) {
    const uint32_t op = report_d & 3u;
    if (op == 1u) {
        MarkComputeBarrier(4u);
        return;
    }
    const uint64_t sem_va = (static_cast<uint64_t>(addr_hi & 0x1FFFFFFu) << 32) | addr_lo;
    const uint32_t rpt = (report_d >> 23) & 0x1Fu;
    const bool long_rep = ((report_d >> 28) & 1u) == 0u;
    // Compute class (0xC7C0) handles both op==0 and op==2 (REPORT_ONLY) as payload releases
    // without gating on 3D query report selector bits [27:23].
    if (op == 0u || (op == 2u && (!is_3d || rpt == 0u))) {
        uint32_t out_payload = payload;
        if ((report_d & (1u << 3)) != 0u) { // SET_REPORT_SEMAPHORE_D_REDUCTION_ENABLE
            const uint32_t red_op = (report_d >> 9) & 7u;
            const bool is_signed = ((report_d >> 17) & 3u) == 1u;
            uint32_t cur = 0u;
            SemaphoreWord(sem_va, &cur);
            out_payload = ReduceSemaphoreValue(red_op, is_signed, cur, payload);
        }
        wfi_pending_ = false;
        ReleaseSemaphore(sem_va, out_payload, long_rep);
        return;
    }
    if (!is_3d) return;
    if (op == 2u && (rpt == 21u || rpt == 2u)) {
        // ZPASS_PIXEL_CNT64 (rpt=21) / ZPASS_PIXEL_CNT (rpt=2): queue real Vulkan VK_QUERY_TYPE_OCCLUSION!
        FlushOpenOccSpan();
        const uint32_t fsp = zpass_acc_first_span_;
        const uint32_t spc = (occ_spans_.size() >= fsp) ? (static_cast<uint32_t>(occ_spans_.size()) - fsp) : 0u;
        if (sem_va >= 0x100000ull && occ_queries_.size() < 4096u) {
            occ_queries_.push_back({fsp, spc, sem_va, long_rep});
            channels_[cur_channel_].producer_mask |= kProdOccQuery;
            RecordOccFrameAddr(sem_va, spc, long_rep);
        } else if (sem_va >= 0x100000ull && sem_ex_cb_ != nullptr) {
            sem_ex_cb_(sem_va, spc, long_rep, ReleasePoint::Completion,
                       static_cast<uint8_t>(channels_[cur_channel_].producer_mask | kProdOccQuery),
                       channels_[cur_channel_].id, sem_ex_cb_user_);
        } else if (sem_va >= 0x100000ull && sem_cb_ != nullptr) {
            sem_cb_(sem_va, spc, long_rep, ReleasePoint::Completion, sem_cb_user_);
        } else if (gpu_va_fn_ != nullptr && sem_va >= 0x100000ull) {
            const uint32_t v = spc;
            if (long_rep) {
                const uint64_t rep[2] = {static_cast<uint64_t>(v), 0ull};
                WriteGuestBytes(sem_va, rep, sizeof(rep));
            } else {
                WriteGuestBytes(sem_va, &v, sizeof(v));
            }
        }
    } else if (op == 2u && rpt != 0u) {
        // Other hardware counter / timestamp query (e.g. rpt=20 TIMESTAMP).
        constexpr uint32_t kQueryPassCount = 1u;
        last_inline_sem_ts_ns_ = 0ull;
        if (sem_va >= 0x100000ull && long_rep) {
            const uint64_t ts_ns = NextInlineSemTsNs();
            last_inline_sem_ts_ns_ = ts_ns;
            const uint32_t rep[4] = {
                kQueryPassCount, 0u, static_cast<uint32_t>(ts_ns), static_cast<uint32_t>(ts_ns >> 32)
            };
            const bool rq_rec = RecordInlineSsboWrite(sem_va, rep, sizeof(rep), /*defer_guest=*/false,
                                                      MayTouchGpuWrittenSsbo(sem_va, sizeof(rep)));
            if (rq_rec && (sem_ex_cb_ != nullptr || sem_cb_ != nullptr) && !gpu_copies_.empty()) {
                NoteDeferredInlineWrite(static_cast<uint32_t>(gpu_copies_.size() - 1u), sem_va, sizeof(rep));
            }
        }
        if (sem_va >= 0x100000ull && sem_ex_cb_ != nullptr) {
            sem_ex_cb_(sem_va, kQueryPassCount, long_rep, ReleasePoint::Completion,
                       channels_[cur_channel_].producer_mask, channels_[cur_channel_].id, sem_ex_cb_user_);
        } else if (sem_va >= 0x100000ull && sem_cb_ != nullptr) {
            sem_cb_(sem_va, kQueryPassCount, long_rep, ReleasePoint::Completion, sem_cb_user_);
        } else if (gpu_va_fn_ != nullptr && sem_va >= 0x100000ull) {
            if (long_rep) {
                const uint64_t rep[2] = {static_cast<uint64_t>(kQueryPassCount), last_inline_sem_ts_ns_};
                WriteGuestBytes(sem_va, rep, sizeof(rep));
            } else {
                WriteGuestBytes(sem_va, &kQueryPassCount, sizeof(kQueryPassCount));
            }
        }
    }
}

void Stage1FrontEnd::ParkWords(ChannelState& ch, const uint32_t* words, size_t count, uint64_t base_gpu_va) {
    if (count == 0) return;
    static constexpr size_t kMaxParkedWordsPerChannel = 16u * 1024u * 1024u; // 64 MiB hard cap
    if (ch.parked_next >= ch.parked_runs.size()) {
        ch.parked.clear();
        ch.parked_runs.clear();
        ch.parked_next = 0;
        parked_channels_ |= 1u << static_cast<uint32_t>(&ch - channels_.data());
    } else if (ch.parked_next > 0u || ch.parked_runs[0].first > 0u) {
        // Compact consumed prefix before appending so repeated partial resumes never grow
        // ch.parked monotonically until std::bad_alloc during cold shader bursts.
        const size_t first_live = ch.parked_runs[ch.parked_next].first;
        const bool need_compact = (first_live >= 4096u) ||
                                  (first_live > 0u && ch.parked.size() + count > ch.parked.capacity());
        if (need_compact) {
            const size_t live_words = ch.parked.size() - first_live;
            if (live_words > 0u) {
                std::memmove(ch.parked.data(), ch.parked.data() + first_live, live_words * sizeof(uint32_t));
            }
            ch.parked.resize(live_words);
            const size_t live_runs = ch.parked_runs.size() - ch.parked_next;
            for (size_t ri = 0; ri < live_runs; ++ri) {
                ChannelState::Run r = ch.parked_runs[ch.parked_next + ri];
                r.first -= first_live;
                ch.parked_runs[ri] = r;
            }
            ch.parked_runs.resize(live_runs);
            ch.parked_next = 0u;
        }
    }
    if (ch.parked.size() + count > kMaxParkedWordsPerChannel) {
        static uint32_t s_park_cap_logs = 0;
        if (s_park_cap_logs++ < 8u) {
            platform::Log("stage1: WARN channel %d parked buffer hit %zu MiB cap (dropping %zu words to avoid OOM)",
                          ch.id, (ch.parked.size() * sizeof(uint32_t)) >> 20, count);
        }
        return;
    }
    ch.parked_runs.push_back({ch.parked.size(), count, base_gpu_va, submission_});
    ch.parked.insert(ch.parked.end(), words, words + count);
}

void Stage1FrontEnd::ResumeParkedChannels(ResumeMode mode) {
    resume_pending_ = false;
    if (parked_channels_ == 0) return;
    const uint32_t home = cur_channel_;
    const bool home_running = channels_[home].running;
    // Called from inside a channel's parse loop, that channel must not be re-entered; called from outside
    // (after a submit, at frame end) the current channel is an ordinary candidate.
    if (parse_depth_ != 0) channels_[home].running = true;
    // level 0: runs channels whose acquire is met.
    // level 1: external >= waits only. A known producer can arrive in a later submit.
    // level 2 (force): breaks external/display-fence waits (acq_addr never released by any GPU channel),
    //   lowest channel id first, and caches the address as external_unmet so future frames never stall.
    // level 3: bounded drain at the frame boundary or when the producer cannot progress.
    auto run_slot = [&](uint32_t s) {
        ChannelState& ch = channels_[s];
        const SubmissionStamp saved = submission_;
        ch.suspended = false;
        ch.running = true;
        SwitchChannel(s);
        suspend_now_ = false;
        while (ch.parked_next < ch.parked_runs.size() && !ch.suspended) {
            ChannelState::Run& r = ch.parked_runs[ch.parked_next];
            submission_ = r.submission;
            const size_t done = ParseWords(ch.parked.data() + r.first, r.count, r.base_gpu_va);
            if (submission_.syncpt < kTrackedSyncpoints)
                resumed_producers_[submission_.syncpt] |= ch.producer_mask;
            if (done < r.count) { // suspended again, mid-run
                r.first += done;
                r.count -= done;
                if (r.base_gpu_va != 0) r.base_gpu_va += done * 4ull;
            } else {
                ++ch.parked_next;
            }
        }
        submission_ = saved;
        ch.running = false;
        if (ch.parked_next >= ch.parked_runs.size()) {
            ch.parked.clear();
            ch.parked_runs.clear();
            ch.parked_next = 0u;
            if (ch.parked.capacity() > (256u * 1024u)) {
                std::vector<uint32_t>().swap(ch.parked);
                std::vector<ChannelState::Run>().swap(ch.parked_runs);
            }
            parked_channels_ &= ~(1u << s);
        }
    };
    auto sweep = [&](uint32_t level) {
        if (level >= 2u) {
            uint32_t best_s = UINT32_MAX;
            for (uint32_t s = 0; s < channel_count_; ++s) {
                const ChannelState& ch = channels_[s];
                if (ch.running || ch.parked_next >= ch.parked_runs.size() || !ch.suspended) continue;
                if (level == 2u && IsGpuReleasedSemaphore(ch.acq_addr)) continue;
                if (best_s == UINT32_MAX || ch.id < channels_[best_s].id) best_s = s;
            }
            if (best_s == UINT32_MAX) return false;
            ChannelState& ch = channels_[best_s];
            if (level == 2u) {
                ++stats_.external_resumes;
                MarkExternalUnmetSemaphore(ch.acq_addr);
            } else {
                if (mode == ResumeMode::Seal) ++stats_.seal_resumes;
                else ++stats_.watchdog_resumes;
                if (forced_acquires_++ < 8u)
                    platform::Log("stage1: channel %d ran past an unmet semaphore acquire (0x%llx op=%u value=0x%llx)",
                                  ch.id, static_cast<unsigned long long>(ch.acq_addr), ch.acq_op,
                                  static_cast<unsigned long long>(ch.acq_value));
            }
            run_slot(best_s);
            return true;
        }
        bool progress = false;
        for (uint32_t todo = parked_channels_; todo; todo &= todo - 1u) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(todo));
            ChannelState& ch = channels_[s];
            if (ch.running || ch.parked_next >= ch.parked_runs.size()) continue;
            uint8_t acq_prod = kProdNone;
            if (prof_frame_ && ch.suspended) {
                ++prof_polls_;
                prof_fast_polls_ += ch.cpu_poll_generation == report_generation_;
            }
            if (ch.suspended && !AcquireMet(ch.acq_addr, ch.acq_op, ch.acq_value, &acq_prod,
                                           &ch.cpu_poll_generation, ch.acq_is_64b)) {
                if (level == 0u || (ch.acq_op != 4u && ch.acq_op != 5u && ch.acq_op != 6u) ||
                    IsGpuReleasedSemaphore(ch.acq_addr)) continue;
                ++stats_.external_resumes;
            } else if (ch.suspended && acq_prod != kProdNone) {
                ch.producer_mask |= static_cast<uint8_t>(acq_prod | kProdCrossChannelAcq);
            }
            run_slot(s);
            progress = true;
        }
        return progress;
    };
    while (parked_channels_ != 0) {
        if (sweep(0u)) continue;
        if (mode == ResumeMode::Ready) {
            parked_poll_gen_ = parked_match_gen_;
            break;
        }
        if (sweep(1u) || sweep(2u)) continue;
        if (mode == ResumeMode::External || !sweep(3u)) break;
    }
    channels_[home].running = home_running;
    SwitchChannel(home);
    suspend_now_ = channels_[home].suspended;
}


} // namespace mariachii::gpu
