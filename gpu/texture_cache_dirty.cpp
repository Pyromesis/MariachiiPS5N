// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/texture_hash_internal.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"
#include "gpu/volume_upload.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace mariachii::gpu {

using texture_internal::StreamHash64;
using texture_internal::ComputeFastProbeHash64;

namespace {

uint64_t HashPitchR8Stripe(const uint8_t* src, uint32_t width, size_t stride, uint32_t y, uint32_t h) {
    StreamHash64 sh{};
    if (stride == width) {
        sh.Update(src + static_cast<size_t>(y) * width, static_cast<size_t>(h) * width);
    } else {
        for (uint32_t r = 0; r < h; ++r) {
            sh.Update(src + static_cast<size_t>(y + r) * stride, width);
        }
    }
    return sh.Final();
}

uint64_t HashPitchR8StripeSpan(uint64_t gpu_va, uint32_t row_bytes, size_t stride, uint32_t y, uint32_t h,
                               const uint8_t* fastmem,
                               TextureCache::TranslateSpanFn translate_span,
                               TextureCache::TranslateSpanWorkerFn translate_span_ts,
                               uint32_t wid, void* tr_user) {
    static const uint8_t kZeroPage[4096]{};
    StreamHash64 sh{};
    auto hash_range = [&](uint64_t off, size_t len) {
        size_t done = 0;
        while (done < len) {
            uint64_t contig = 0ull;
            const uint64_t gva = gpu_va + off + done;
            const uint64_t cpu = translate_span_ts ? translate_span_ts(gva, &contig, wid, tr_user)
                                                   : translate_span(gva, &contig, tr_user);
            const size_t rem = len - done;
            if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                sh.Update(fastmem + cpu, take);
                done += take;
            } else {
                size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                if (step > rem) step = rem;
                sh.Update(kZeroPage, step);
                done += step;
            }
        }
    };
    if (stride == row_bytes) {
        hash_range(static_cast<uint64_t>(y) * stride, static_cast<size_t>(h) * row_bytes);
    } else {
        for (uint32_t r = 0; r < h; ++r) {
            hash_range(static_cast<uint64_t>(y + r) * stride, row_bytes);
        }
    }
    return sh.Final();
}

void ReadPitchR8StripeSpan(uint8_t* dst_packed, uint64_t gpu_va, uint32_t row_bytes, size_t stride,
                           uint32_t y, uint32_t h, const uint8_t* fastmem,
                           TextureCache::TranslateSpanFn translate_span, void* tr_user,
                           platform::GuestParallelForFn pfor_fn, void* pfor_ctx) {
    auto read_range = [&](uint64_t off, size_t len, uint8_t* out_p) {
        size_t done = 0;
        while (done < len) {
            uint64_t contig = 0ull;
            const uint64_t gva = gpu_va + off + done;
            const uint64_t cpu = translate_span(gva, &contig, tr_user);
            const size_t rem = len - done;
            if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                    fastmem + cpu, take, out_p + done, take, pfor_fn, pfor_ctx);
                if (rp != out_p + done) std::memcpy(out_p + done, rp, take);
                done += take;
            } else {
                size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                if (step > rem) step = rem;
                std::memset(out_p + done, 0, step);
                done += step;
            }
        }
    };
    if (stride == row_bytes) {
        read_range(static_cast<uint64_t>(y) * stride, static_cast<size_t>(h) * row_bytes, dst_packed);
    } else {
        for (uint32_t r = 0; r < h; ++r) {
            read_range(static_cast<uint64_t>(y + r) * stride, row_bytes,
                       dst_packed + static_cast<size_t>(r) * row_bytes);
        }
    }
}

} // namespace

bool TextureCache::MarkCpuDirtyEntries(uint64_t tlb_epoch,
                                       uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                       void* trans_user,
                                       IsDirtyRangeFn is_dirty_range, void* dirty_user,
                                       const uint8_t* fastmem_base,
                                       uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                       TranslateSpanWorkerFn translate_span_ts,
                                       ParallelForFn parallel_for,
                                       void* parallel_user) {
    if (!is_dirty_range || (!translate_span && !translate_span_ts) || entries_.size() <= kReservedTextures) return false;
    last_cpu_dirty_scan_frame_ = cur_frame_;
    const uint32_t n_scan = static_cast<uint32_t>(entries_.size() - kReservedTextures);
    if (verify_list_.size() < n_scan) {
        verify_list_.resize(n_scan);
        verify_res_.resize(n_scan);
        verify_hashes_.resize(n_scan);
    }
    std::atomic<uint32_t> verify_cnt{0u};
    auto scan_entry = [&](size_t i, uint32_t wid, bool use_ts) {
        const auto& e = entries_[i];
        if (e.gpu_va == 0 || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0 || e.view == VK_NULL_HANDLE) return;
        if (e.last_dirty_check_frame == cur_frame_) return;
        if (e.cpu_dirty_pending != 0u) {
            if (fastmem_base != nullptr && !e.track_cpu_dirty && e.has_content_hash &&
                e.last_frame + 16u >= cur_frame_) {
                const uint32_t vs = verify_cnt.fetch_add(1u, std::memory_order_relaxed);
                if (vs < verify_list_.size()) verify_list_[vs] = static_cast<uint32_t>(i);
            }
            return;
        }
        if ((!e.track_cpu_dirty && !e.has_content_hash) || e.created_frame == cur_frame_) return;
        // Skip truly cold off-screen textures (>= 60 frames = 1s unused) so TLB epoch bumps don't
        // scan thousands of unused entries, while keeping recently-seen 360-spin textures checked in O(1)
        // via dirty bitmap instead of triggering expensive serial content rehashes.
        if (e.last_frame + 60u < cur_frame_) return;
        const bool entry_cur_only =
            (e.created_frame + 1u == cur_frame_) || (e.last_dirty_check_frame + 1u == cur_frame_);
        const uint64_t span_bytes = e.has_content_hash ? static_cast<uint64_t>(e.hash_bytes) : e.guest_bytes;
        const uint64_t max_dirty_span = e.shadow_is_stripe_hash ? (256ull << 20) : kMaxScratchBytes;
        if (span_bytes == 0ull || span_bytes > max_dirty_span) return;
        uint64_t cpu = e.cached_cpu_va;
        uint64_t contig = e.cached_contig;
        const bool tlb_changed = (tlb_epoch == 0ull || e.cached_tlb_epoch != tlb_epoch);
        if (tlb_changed || cpu == 0ull) {
            contig = 0ull;
            cpu = use_ts ? translate_span_ts(e.gpu_va, &contig, wid, trans_user)
                         : translate_span(e.gpu_va, &contig, trans_user);
            e.cached_cpu_va = cpu;
            e.cached_contig = contig;
            e.cached_tlb_epoch = tlb_epoch;
            if (tlb_changed) e.clean_dirty_streak = 0u;
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) return;
        bool dirty = false;
        if (contig >= span_bytes) {
            dirty = is_dirty_range(cpu, span_bytes, entry_cur_only, dirty_user);
        } else {
            uint64_t done = 0ull;
            uint64_t cur_cpu = cpu;
            uint64_t cur_contig = contig;
            while (done < span_bytes) {
                if (cur_cpu >= 0x100000ull && cur_cpu < 0x4000000000ull && cur_contig > 0ull) {
                    const uint64_t take = (span_bytes - done < cur_contig) ? (span_bytes - done) : cur_contig;
                    if (is_dirty_range(cur_cpu, take, entry_cur_only, dirty_user)) {
                        dirty = true;
                        break;
                    }
                    done += take;
                } else {
                    const uint64_t step = (span_bytes - done < 4096ull) ? (span_bytes - done) : 4096ull;
                    done += step;
                }
                if (done < span_bytes) {
                    cur_contig = 0ull;
                    cur_cpu = use_ts ? translate_span_ts(e.gpu_va + done, &cur_contig, wid, trans_user)
                                     : translate_span(e.gpu_va + done, &cur_contig, trans_user);
                }
            }
        }
        if (dirty) {
            if (!tlb_changed && CheckDemotedDirtyFast(&e, cur_frame_, fastmem_base, tlb_epoch)) {
                return;
            }
            e.cpu_dirty_pending = 1u;
            if (fastmem_base != nullptr && !e.track_cpu_dirty && e.has_content_hash &&
                e.last_frame + 16u >= cur_frame_) {
                const uint32_t vs = verify_cnt.fetch_add(1u, std::memory_order_relaxed);
                if (vs < verify_list_.size()) verify_list_[vs] = static_cast<uint32_t>(i);
            }
        } else {
            e.last_dirty_check_frame = cur_frame_;
        }
    };
    if (parallel_for != nullptr && translate_span_ts != nullptr && n_scan >= 32u) {
        struct ScanCtx {
            decltype(scan_entry)* fn;
        } sctx{&scan_entry};
        parallel_for(
            n_scan,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* fn = static_cast<ScanCtx*>(u)->fn;
                for (uint32_t off = begin; off < end; ++off) {
                    (*fn)(kReservedTextures + off, wid, true);
                }
            },
            &sctx, parallel_user);
    } else {
        for (uint32_t off = 0u; off < n_scan; ++off) {
            scan_entry(kReservedTextures + off, 0u, false);
        }
    }
    const uint32_t n_verify = std::min<uint32_t>(verify_cnt.load(std::memory_order_relaxed),
                                                 static_cast<uint32_t>(verify_list_.size()));
    bool any_invalidated = false;
    if (parallel_for != nullptr && translate_span_ts != nullptr && fastmem_base != nullptr && n_verify >= 2u) {
        // Compute read-only StreamHash64 checks across all 4 workers with dynamic work-stealing,
        // then apply clean/invalidate state updates serially on render_thread.
        // Result codes: 0 = skipped, 1 = hash matched (clean), 2 = mismatched (invalidate), 3 = no hash.
        std::memset(verify_res_.data(), 0, n_verify);
        std::atomic<uint32_t> next_v{0u};
        struct VerifyCtx {
            const TextureCache* self;
            const uint32_t* list;
            uint32_t count;
            const uint8_t* fastmem;
            TranslateSpanWorkerFn tspan_ts;
            void* trans_user;
            uint8_t* res;
            uint64_t* hashes;
            std::atomic<uint32_t>* next_v;
            uint64_t tlb_epoch;
        } vctx{this, verify_list_.data(), n_verify, fastmem_base, translate_span_ts, trans_user,
               verify_res_.data(), verify_hashes_.data(), &next_v, tlb_epoch};
        parallel_for(
            n_verify,
            [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                auto* c = static_cast<VerifyCtx*>(u);
                static const uint8_t kZeroPage[4096]{};
                for (;;) {
                    const uint32_t vi = c->next_v->fetch_add(1u, std::memory_order_relaxed);
                    if (vi >= c->count) break;
                    const auto& e = c->self->entries_[c->list[vi]];
                    if (e.gpu_va == 0 || e.cpu_dirty_pending == 0u) continue;
                    if (!e.has_content_hash || e.hash_bytes == 0u) {
                        c->res[vi] = 3u;
                        continue;
                    }
                    const size_t total = e.hash_bytes;
                    StreamHash64 sh{};
                    bool any_mapped = false;
                    // Entries that were already pending skipped the scan above, so their cached address can
                    // predate an unmap or remap. Reading it then faults or hashes someone else's memory.
                    if (c->tlb_epoch != 0ull && e.cached_tlb_epoch == c->tlb_epoch && e.cached_contig >= total &&
                        e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                        sh.Update(c->fastmem + e.cached_cpu_va, total);
                        any_mapped = true;
                    } else {
                        size_t done = 0u;
                        while (done < total) {
                            uint64_t contig = 0ull;
                            const uint64_t cur_gva = e.gpu_va + done;
                            const uint64_t cpu = c->tspan_ts(cur_gva, &contig, wid, c->trans_user);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                                const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
                                const size_t ztake = (total - done < page_rem) ? (total - done) : page_rem;
                                sh.Update(kZeroPage, ztake);
                                done += ztake;
                                continue;
                            }
                            any_mapped = true;
                            const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
                            sh.Update(c->fastmem + cpu, take);
                            done += take;
                        }
                    }
                    const uint64_t nh = sh.Final();
                    c->hashes[vi] = nh;
                    c->res[vi] = (!any_mapped || nh == e.content_hash) ? 1u : 2u;
                }
            },
            &vctx, parallel_user);
        for (uint32_t vi = 0u; vi < n_verify; ++vi) {
            const uint8_t rc = verify_res_[vi];
            if (rc == 0u) continue;
            const uint32_t idx = verify_list_[vi];
            if (idx < kReservedTextures || idx >= entries_.size()) continue;
            auto& e = entries_[idx];
            if (rc == 1u) {
                e.last_dirty_check_frame = cur_frame_;
                e.cpu_dirty_pending = 0u;
                if (e.is_static_compressed && e.clean_dirty_streak < 255u) {
                    ++e.clean_dirty_streak;
                }
            } else if (rc == 3u) {
                e.cpu_dirty_pending = 0u;
            } else if (rc == 2u) {
                if (e.in_place_linear && e.image != VK_NULL_HANDLE) {
                    e.content_hash = verify_hashes_[vi];
                    e.last_dirty_check_frame = cur_frame_;
                    e.cpu_dirty_pending = 0u;
                    if (!e.inplace_queued) {
                        e.inplace_queued = 1u;
                        pending_inplace_linear_.push_back(idx);
                    }
                } else {
                    RecordInvalidatedView(e.view, e.view_2d_array);
                    if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                        retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes,
                                            e.mem_type, cur_frame_, e.view_2d_array});
                        if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                        else vram_bytes_ = 0;
                    }
                    FreeCpuShadow(e);
                    e = {};
                    pending_free_slots_.push_back(idx);
                    if (active_count_ > 0) --active_count_;
                    ++generation_;
                    any_invalidated = true;
                }
            }
        }
    } else {
        for (uint32_t vi = 0u; vi < n_verify; ++vi) {
            const auto& e = entries_[verify_list_[vi]];
            if (e.gpu_va != 0 && e.cpu_dirty_pending != 0u) {
                if (!VerifyOrInvalidateCpuDirty(&e, fastmem_base, translate_span, translate_va, trans_user,
                                                /*defer_rehash=*/true)) {
                    any_invalidated = true;
                }
            }
        }
    }
    if (any_invalidated) {
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& en = entries_[i];
            if (en.gpu_va == 0) continue;
            size_t slot = HashKey(en.gpu_va, en.width, en.height, en.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return any_invalidated;
}

bool TextureCache::VerifyOrInvalidateCpuDirty(const CachedTexture* tex, const uint8_t* fastmem_base,
                                              uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                              uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user,
                                              bool defer_rehash) {
    if (!tex || !tex->cpu_dirty_pending) return true;
    if (!tex->has_content_hash || tex->hash_bytes == 0u || !fastmem_base || (!translate_span && !translate_va)) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    static const uint8_t kZeroPage[4096]{};
    const size_t total = tex->hash_bytes;
    StreamHash64 sh{};
    size_t done = 0u;
    bool any_mapped = false;
    while (done < total) {
        uint64_t contig = 0ull;
        uint64_t cpu = 0ull;
        const uint64_t cur_gva = tex->gpu_va + done;
        if (translate_span) {
            cpu = translate_span(cur_gva, &contig, user);
        } else {
            cpu = translate_va(cur_gva, user);
            contig = 0x1000u - static_cast<uint32_t>(cur_gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
            const size_t ztake = (total - done < page_rem) ? (total - done) : page_rem;
            sh.Update(kZeroPage, ztake);
            done += ztake;
            continue;
        }
        any_mapped = true;
        const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
        sh.Update(fastmem_base + cpu, take);
        done += take;
    }
    const uint64_t new_hash = sh.Final();
    if (!any_mapped || new_hash == tex->content_hash) {
        tex->last_dirty_check_frame = cur_frame_;
        tex->cpu_dirty_pending = 0u;
        if (any_mapped && tex->is_static_compressed && tex->clean_dirty_streak < 255u) {
            ++tex->clean_dirty_streak;
        }
        return true;
    }
    if (tex < entries_.data() || tex >= entries_.data() + entries_.size()) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    const size_t idx = static_cast<size_t>(tex - entries_.data());
    if (idx < kReservedTextures) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    auto& e = entries_[idx];
    if (e.in_place_linear && e.image != VK_NULL_HANDLE) {
        e.content_hash = new_hash;
        e.last_dirty_check_frame = cur_frame_;
        e.cpu_dirty_pending = 0u;
        if (!e.inplace_queued) {
            e.inplace_queued = 1u;
            pending_inplace_linear_.push_back(static_cast<uint32_t>(idx));
        }
        return true;
    }
    RecordInvalidatedView(e.view, e.view_2d_array);
    if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
        retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
        if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
        else vram_bytes_ = 0;
    }
    FreeCpuShadow(e);
    e = {};
    pending_free_slots_.push_back(static_cast<uint32_t>(idx));
    if (active_count_ > 0) --active_count_;
    ++generation_;
    if (!defer_rehash) {
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& en = entries_[i];
            if (en.gpu_va == 0) continue;
            size_t slot = HashKey(en.gpu_va, en.width, en.height, en.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return false;
}

uint32_t TextureCache::UploadDirtyLinearInPlace(VkCommandBuffer cb, const uint8_t* fastmem_base,
                                                TranslateSpanFn translate_span,
                                                uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                void* trans_user, bool* out_staging_full) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || !fastmem_base ||
        (!translate_span && !translate_va) || pending_inplace_linear_.empty()) {
        return 0u;
    }
    inplace_copies_.clear();
    inplace_barriers_.clear();
    size_t consumed = 0u;
    bool staging_full = false;
    for (size_t pi = 0u; pi < pending_inplace_linear_.size(); ++pi) {
        const uint32_t idx = pending_inplace_linear_[pi];
        if (idx < kReservedTextures || idx >= entries_.size()) {
            consumed = pi + 1u;
            continue;
        }
        auto& e = entries_[idx];
        if (e.gpu_va == 0ull || !e.in_place_linear || e.image == VK_NULL_HANDLE ||
            e.width == 0u || e.height == 0u || e.pitch_row_bytes == 0u) {
            e.inplace_queued = 0u;
            consumed = pi + 1u;
            continue;
        }
        const size_t row_bytes = e.pitch_row_bytes;
        const size_t stride = (e.pitch_bytes >= row_bytes) ? e.pitch_bytes : row_bytes;
        const size_t total_src = stride * static_cast<size_t>(e.height);
        const size_t total_dst = row_bytes * static_cast<size_t>(e.height);
        if (total_dst == 0u || total_src == 0u) {
            e.inplace_queued = 0u;
            consumed = pi + 1u;
            continue;
        }
        uint64_t contig = 0ull;
        uint64_t cpu = 0ull;
        if (translate_span) {
            cpu = translate_span(e.gpu_va, &contig, trans_user);
        } else {
            cpu = translate_va(e.gpu_va, trans_user);
            contig = 0x1000ull - (e.gpu_va & 0xFFFull);
        }
        const uint8_t* upload_ptr = nullptr;
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig >= total_src && stride == row_bytes) {
            if (!EnsureScratchLinear(total_dst)) {
                e.inplace_queued = 0u;
                consumed = pi + 1u;
                continue;
            }
            upload_ptr = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu, total_dst, scratch_linear_, scratch_linear_cap_, pfor_fn_, pfor_ctx_);
        } else {
            if (!EnsureScratchAstc(total_src) || !EnsureScratchLinear(total_dst)) {
                e.inplace_queued = 0u;
                consumed = pi + 1u;
                continue;
            }
            size_t done = 0u;
            while (done < total_src) {
                uint64_t c = 0ull;
                uint64_t cva = 0ull;
                const uint64_t gva = e.gpu_va + done;
                if (translate_span) {
                    cva = translate_span(gva, &c, trans_user);
                } else {
                    cva = translate_va(gva, trans_user);
                    c = 0x1000ull - (gva & 0xFFFull);
                }
                const size_t rem = total_src - done;
                if (cva >= 0x100000ull && cva < 0x4000000000ull && c > 0ull) {
                    const size_t take = (c < rem) ? static_cast<size_t>(c) : rem;
                    const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                        fastmem_base + cva, take, scratch_astc_ + done, take);
                    if (rp != scratch_astc_ + done) std::memcpy(scratch_astc_ + done, rp, take);
                    done += take;
                } else {
                    size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                    if (step > rem) step = rem;
                    std::memset(scratch_astc_ + done, 0, step);
                    done += step;
                }
            }
            if (stride == row_bytes) {
                upload_ptr = scratch_astc_;
            } else {
                for (uint32_t y = 0u; y < e.height; ++y) {
                    std::memcpy(scratch_linear_ + static_cast<size_t>(y) * row_bytes,
                                scratch_astc_ + static_cast<size_t>(y) * stride, row_bytes);
                }
                upload_ptr = scratch_linear_;
            }
        }
        uint64_t stage_va = 0ull;
        if (!staging_.PushCopy(upload_ptr, total_dst, 16, &stage_va)) {
            staging_full = true;
            break;
        }
        e.inplace_queued = 0u;
        consumed = pi + 1u;
        VkBufferImageCopy b2i{};
        b2i.bufferOffset = stage_va - staging_.GpuBase();
        b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        b2i.imageExtent = {e.width, e.height, 1u};
        inplace_copies_.push_back({e.image, b2i});
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.image = e.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        inplace_barriers_.push_back(b);
    }
    if (consumed >= pending_inplace_linear_.size()) {
        pending_inplace_linear_.clear();
    } else if (consumed > 0u) {
        pending_inplace_linear_.erase(pending_inplace_linear_.begin(),
                                      pending_inplace_linear_.begin() + static_cast<ptrdiff_t>(consumed));
    }
    if (!inplace_copies_.empty()) {
        staging_.FlushWritten();
        constexpr VkPipelineStageFlags kSampleStages =
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        ctx_->CmdPipelineBarrier(cb, kSampleStages, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr,
                                 static_cast<uint32_t>(inplace_barriers_.size()),
                                 inplace_barriers_.data());
        for (const auto& c : inplace_copies_) {
            ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), c.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c.region);
        }
        for (auto& b : inplace_barriers_) {
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, kSampleStages, 0,
                                 0, nullptr, 0, nullptr,
                                 static_cast<uint32_t>(inplace_barriers_.size()),
                                 inplace_barriers_.data());
    }
    if (staging_full && out_staging_full) *out_staging_full = true;
    return static_cast<uint32_t>(inplace_copies_.size());
}

bool TextureCache::CheckDemotedDirtyFast(const CachedTexture* tex, uint32_t frame_id,
                                         const uint8_t* fastmem_base, uint64_t tlb_epoch) const {
    if (!tex || !tex->is_static_compressed || tex->track_cpu_dirty || !tex->has_content_hash ||
        tex->fast_probe_hash == 0ull ||
        __atomic_load_n(&tex->clean_dirty_streak, __ATOMIC_RELAXED) < 2u || !fastmem_base) {
        return false;
    }
    if (tlb_epoch == 0ull || tex->cached_tlb_epoch != tlb_epoch ||
        tex->hash_bytes == 0u || tex->cached_contig < tex->hash_bytes ||
        tex->cached_cpu_va < 0x100000ull || tex->cached_cpu_va >= 0x4000000000ull) {
        return false;
    }
    if (__atomic_load_n(&tex->last_frame, __ATOMIC_RELAXED) + 4u < frame_id) {
        return false;
    }
    const uint32_t idx =
        (tex >= entries_.data() && tex < entries_.data() + entries_.size())
            ? static_cast<uint32_t>(tex - entries_.data())
            : 0u;
    // Staggered 16-frame periodic full StreamHash64 verification spreads cost evenly across frames.
    if (((frame_id + idx) & 15u) == 0u) {
        return false;
    }
    if (ComputeFastProbeHash64(fastmem_base + tex->cached_cpu_va, tex->hash_bytes) != tex->fast_probe_hash) {
        __atomic_store_n(&tex->clean_dirty_streak, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
        return false;
    }
    __atomic_store_n(&tex->last_dirty_check_frame, frame_id, __ATOMIC_RELAXED);
    return true;
}

bool TextureCache::CheckDirtyPitchR8(const CachedTexture& tex, const uint8_t* src,
                                     uint32_t* out_y0, uint32_t* out_y1,
                                     const uint8_t* fastmem_base,
                                     TranslateSpanFn translate_span, void* tr_user) const {
    if (!tex.track_cpu_dirty || (!tex.cpu_dirty_pending && tex.last_dirty_check_frame == cur_frame_) ||
        tex.image == VK_NULL_HANDLE || tex.cpu_shadow_ptr == nullptr) {
        return false;
    }
    const bool use_span = tex.pitch_non_contig;
    if (use_span) {
        if (!tex.shadow_is_stripe_hash || fastmem_base == nullptr || translate_span == nullptr) return false;
    } else if (src == nullptr) {
        return false;
    }
    const size_t row_bytes = (tex.pitch_row_bytes > 0u) ? tex.pitch_row_bytes : tex.width;
    const size_t stride = (tex.pitch_bytes >= row_bytes) ? tex.pitch_bytes : row_bytes;
    uint32_t min_y = UINT32_MAX;
    uint32_t max_y = 0;
    if (tex.shadow_is_stripe_hash) {
        constexpr uint32_t kStripe = 64u;
        const auto* hashes = reinterpret_cast<const uint64_t*>(tex.cpu_shadow_ptr);
        const uint32_t num_stripes = static_cast<uint32_t>(tex.cpu_shadow_bytes / sizeof(uint64_t));
        for (uint32_t s = 0; s < num_stripes; ++s) {
            const uint32_t y = s * kStripe;
            if (y >= tex.height) break;
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            const uint64_t nh = use_span
                ? HashPitchR8StripeSpan(tex.gpu_va, static_cast<uint32_t>(row_bytes), stride, y, h,
                                        fastmem_base, translate_span, nullptr, 0u, tr_user)
                : HashPitchR8Stripe(src, static_cast<uint32_t>(row_bytes), stride, y, h);
            if (nh != hashes[s]) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + h;
            }
        }
    } else if (stride == row_bytes) {
        constexpr uint32_t kStripe = 64u;
        for (uint32_t y = 0; y < tex.height; y += kStripe) {
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            const size_t off = static_cast<size_t>(y) * row_bytes;
            const size_t len = static_cast<size_t>(h) * row_bytes;
            if (std::memcmp(src + off, tex.cpu_shadow_ptr + off, len) != 0) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + h;
            }
        }
    } else {
        for (uint32_t y = 0; y < tex.height; ++y) {
            if (std::memcmp(src + static_cast<size_t>(y) * stride,
                            tex.cpu_shadow_ptr + static_cast<size_t>(y) * row_bytes, row_bytes) != 0) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + 1u;
            }
        }
    }
    if (min_y == UINT32_MAX) {
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return false;
    }
    if (out_y0) *out_y0 = min_y;
    if (out_y1) *out_y1 = max_y;
    return true;
}

bool TextureCache::UploadDirtyPitchR8(VkCommandBuffer cb, const CachedTexture& tex, const uint8_t* src,
                                      uint32_t y0, uint32_t y1, bool* out_staging_full,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span, void* tr_user) {
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || tex.image == VK_NULL_HANDLE ||
        tex.cpu_shadow_ptr == nullptr || y0 >= y1 || y1 > tex.height) {
        return false;
    }
    const bool use_span = tex.pitch_non_contig;
    if (use_span) {
        if (!tex.shadow_is_stripe_hash || fastmem_base == nullptr || translate_span == nullptr) return false;
    } else if (src == nullptr) {
        return false;
    }
    const uint32_t rows = y1 - y0;
    const size_t row_bytes = (tex.pitch_row_bytes > 0u) ? tex.pitch_row_bytes : tex.width;
    const size_t stride = (tex.pitch_bytes >= row_bytes) ? tex.pitch_bytes : row_bytes;
    if (tex.shadow_is_stripe_hash) {
        constexpr uint32_t kStripe = 64u;
        auto* hashes = reinterpret_cast<uint64_t*>(tex.cpu_shadow_ptr);
        const uint32_t num_stripes = static_cast<uint32_t>(tex.cpu_shadow_bytes / sizeof(uint64_t));
        const uint32_t s0 = y0 / kStripe;
        const uint32_t s1 = std::min(num_stripes, (y1 + kStripe - 1u) / kStripe);
        std::vector<VkBufferImageCopy> copies;
        bool full = false;
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t y = s * kStripe;
            if (y >= tex.height) break;
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            const uint64_t nh = use_span
                ? HashPitchR8StripeSpan(tex.gpu_va, static_cast<uint32_t>(row_bytes), stride, y, h,
                                        fastmem_base, translate_span, nullptr, 0u, tr_user)
                : HashPitchR8Stripe(src, static_cast<uint32_t>(row_bytes), stride, y, h);
            if (nh == hashes[s]) continue;
            const size_t stripe_bytes = static_cast<size_t>(h) * row_bytes;
            const uint8_t* upload_src = nullptr;
            if (use_span) {
                if (!EnsureScratchLinear(stripe_bytes)) continue;
                ReadPitchR8StripeSpan(scratch_linear_, tex.gpu_va, static_cast<uint32_t>(row_bytes), stride,
                                      y, h, fastmem_base, translate_span, tr_user, pfor_fn_, pfor_ctx_);
                upload_src = scratch_linear_;
            } else if (stride != row_bytes) {
                if (!EnsureScratchLinear(stripe_bytes)) continue;
                for (uint32_t r = 0; r < h; ++r) {
                    std::memcpy(scratch_linear_ + static_cast<size_t>(r) * row_bytes,
                                src + static_cast<size_t>(y + r) * stride, row_bytes);
                }
                upload_src = scratch_linear_;
            } else {
                upload_src = src + static_cast<size_t>(y) * stride;
            }
            uint64_t sva = 0;
            if (!staging_.PushCopy(upload_src, stripe_bytes, 16, &sva)) {
                full = true;
                break;
            }
            hashes[s] = nh;
            VkBufferImageCopy b2i{};
            b2i.bufferOffset = sva - staging_.GpuBase();
            b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            b2i.imageOffset = {0, static_cast<int32_t>(y), 0};
            b2i.imageExtent = {tex.width, h, 1u};
            copies.push_back(b2i);
        }
        if (!copies.empty()) {
            staging_.FlushWritten();
            VkImageMemoryBarrier b_dst{};
            b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_dst.image = tex.image;
            b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            constexpr VkPipelineStageFlags kSampleStages =
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            ctx_->CmdPipelineBarrier(cb, kSampleStages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_dst);
            ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());
            VkImageMemoryBarrier b_samp{};
            b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b_samp.image = tex.image;
            b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, kSampleStages,
                                     0, 0, nullptr, 0, nullptr, 1, &b_samp);
        }
        if (full) {
            if (out_staging_full) *out_staging_full = true;
            return false;
        }
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return !copies.empty();
    }
    const size_t copy_bytes = static_cast<size_t>(rows) * row_bytes;
    uint8_t* shadow_dst = tex.cpu_shadow_ptr + static_cast<size_t>(y0) * row_bytes;
    if (stride == row_bytes) {
        std::memcpy(shadow_dst, src + static_cast<size_t>(y0) * stride, copy_bytes);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(shadow_dst + static_cast<size_t>(r) * row_bytes,
                        src + static_cast<size_t>(y0 + r) * stride, row_bytes);
        }
    }
    uint64_t stage_va = 0;
    if (!staging_.PushCopy(shadow_dst, copy_bytes, 16, &stage_va)) {
        if (out_staging_full) *out_staging_full = true;
        return false;
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
    staging_.FlushWritten();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    constexpr VkPipelineStageFlags kSampleStages =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    ctx_->CmdPipelineBarrier(cb, kSampleStages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.bufferOffset = stage_off;
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageOffset = {0, static_cast<int32_t>(y0), 0};
    b2i.imageExtent = {tex.width, rows, 1u};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_samp{};
    b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_samp.image = tex.image;
    b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, kSampleStages,
                             0, 0, nullptr, 0, nullptr, 1, &b_samp);

    tex.last_dirty_check_frame = cur_frame_;
    tex.cpu_dirty_pending = 0u;
    return true;
}

bool TextureCache::UploadGuest2DToImage(VkCommandBuffer cb, VkImage dst_image, VkImageLayout* in_out_layout,
                                        VkImageLayout final_layout, VkPipelineStageFlags final_stage,
                                        VkAccessFlags final_access,
                                        uint64_t gpu_va, uint32_t width, uint32_t height, VkFormat vk_fmt,
                                        bool block_linear, uint32_t block_height_gobs, uint32_t pitch_bytes,
                                        uint32_t tile_width_spacing, bool maxwell_gob,
                                        const TextureMapping& mapping, bool* out_staging_full,
                                        uint64_t* out_src_bytes) {
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || dst_image == VK_NULL_HANDLE ||
        !in_out_layout || !scratch_linear_ || !scratch_astc_ ||
        mapping.fastmem == nullptr || mapping.translate == nullptr ||
        gpu_va < 0x100000ull || width == 0u || height == 0u) {
        return false;
    }
    uint32_t bpp = 0u;
    if (vk_fmt >= VK_FORMAT_R8_UNORM && vk_fmt <= VK_FORMAT_R8_SRGB) bpp = 1u;
    else if ((vk_fmt >= VK_FORMAT_R8G8_UNORM && vk_fmt <= VK_FORMAT_R8G8_SRGB) ||
             (vk_fmt >= VK_FORMAT_R16_UNORM && vk_fmt <= VK_FORMAT_R16_SFLOAT) ||
             vk_fmt == VK_FORMAT_R5G6B5_UNORM_PACK16 || vk_fmt == VK_FORMAT_A1R5G5B5_UNORM_PACK16) bpp = 2u;
    else if ((vk_fmt >= VK_FORMAT_R8G8B8A8_UNORM && vk_fmt <= VK_FORMAT_A2B10G10R10_SINT_PACK32) ||
             (vk_fmt >= VK_FORMAT_R16G16_UNORM && vk_fmt <= VK_FORMAT_R16G16_SFLOAT) ||
             (vk_fmt >= VK_FORMAT_R32_UINT && vk_fmt <= VK_FORMAT_R32_SFLOAT) ||
             vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) bpp = 4u;
    else if ((vk_fmt >= VK_FORMAT_R16G16B16A16_UNORM && vk_fmt <= VK_FORMAT_R16G16B16A16_SFLOAT) ||
             (vk_fmt >= VK_FORMAT_R32G32_UINT && vk_fmt <= VK_FORMAT_R32G32_SFLOAT)) bpp = 8u;
    else if (vk_fmt >= VK_FORMAT_R32G32B32A32_UINT && vk_fmt <= VK_FORMAT_R32G32B32A32_SFLOAT) bpp = 16u;
    if (bpp == 0u) return false;

    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    const size_t linear_bytes = row_bytes * static_cast<size_t>(height);
    if (linear_bytes == 0u || !EnsureScratchLinear(linear_bytes) || linear_bytes > staging_.Capacity()) return false;

    TegraMipLevelInfo mip0{};
    size_t layer_stride = 0u;
    size_t total_src_bytes = 0u;
    size_t pitch_stride = row_bytes;
    if (block_linear) {
        const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp, bh, 1u, tile_width_spacing, 1u, false, &mip0, &layer_stride);
        total_src_bytes = mip0.src_bytes;
    } else {
        pitch_stride = (pitch_bytes >= row_bytes) ? static_cast<size_t>(pitch_bytes) : row_bytes;
        total_src_bytes = pitch_stride * static_cast<size_t>(height);
    }
    if (total_src_bytes == 0u || !EnsureScratchAstc(total_src_bytes)) return false;
    if (out_src_bytes) *out_src_bytes = static_cast<uint64_t>(total_src_bytes);

    size_t done = 0u;
    bool any_mapped = false;
    while (done < total_src_bytes) {
        uint64_t contig = 0ull;
        const uint64_t cpu = mapping.translate(gpu_va + done, &contig, mapping.user);
        const size_t rem = total_src_bytes - done;
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
            any_mapped = true;
            const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                mapping.fastmem + cpu, take, scratch_astc_ + done, take, pfor_fn_, pfor_ctx_);
            if (rp != scratch_astc_ + done) std::memcpy(scratch_astc_ + done, rp, take);
            if (mapping.capture != nullptr) mapping.capture->Observe(cpu, static_cast<uint32_t>(take));
            done += take;
        } else {
            size_t step = 0x1000u - static_cast<size_t>((gpu_va + done) & 0xFFFu);
            if (step > rem) step = rem;
            std::memset(scratch_astc_ + done, 0, step);
            done += step;
        }
    }
    if (!any_mapped) return false;

    const uint8_t* upload_ptr = scratch_linear_;
    if (block_linear) {
        DeswizzleBlockLinearAligned(scratch_linear_, scratch_astc_, mip0.blocks_w, mip0.blocks_h, bpp,
                                    mip0.bh_gobs, mip0.gobs_x, maxwell_gob);
    } else if (pitch_stride == row_bytes) {
        upload_ptr = scratch_astc_;
    } else {
        for (uint32_t y = 0u; y < height; ++y) {
            std::memcpy(scratch_linear_ + static_cast<size_t>(y) * row_bytes,
                        scratch_astc_ + static_cast<size_t>(y) * pitch_stride, row_bytes);
        }
    }

    uint64_t stage_va = 0ull;
    if (!staging_.PushCopy(upload_ptr, linear_bytes, 16, &stage_va)) {
        if (out_staging_full) *out_staging_full = true;
        return false;
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
    staging_.FlushWritten();

    const VkImageLayout prev_layout = *in_out_layout;
    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_dst.srcAccessMask = (prev_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                              ? 0u
                              : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_dst.oldLayout = prev_layout;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = dst_image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb,
                             (prev_layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                                                        : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.bufferOffset = stage_off;
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageExtent = {width, height, 1u};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_fin{};
    b_fin.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_fin.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_fin.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_fin.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_fin.dstAccessMask = final_access;
    b_fin.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_fin.newLayout = final_layout;
    b_fin.image = dst_image;
    b_fin.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, final_stage,
                             0, 0, nullptr, 0, nullptr, 1, &b_fin);

    *in_out_layout = final_layout;
    return true;
}

uint32_t TextureCache::CollectActiveDirtyPitchR8(ActiveDirtyPitchJob* out_jobs, uint32_t max_jobs,
                                                 const uint8_t* fastmem_base,
                                                 uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                 void* user,
                                                 TranslateSpanFn translate_span,
                                                 bool (*is_dirty_range)(uint64_t cpu_va, uint64_t sz, void* user),
                                                 void* dirty_user,
                                                 TranslateSpanWorkerFn translate_span_ts) {
    if (!out_jobs || max_jobs == 0u || !fastmem_base || !translate_va || dirty_pitch_slots_.empty()) return 0u;
    uint32_t cnt = 0u;
    size_t w = 0u;
    for (size_t i = 0; i < dirty_pitch_slots_.size(); ++i) {
        const uint32_t idx = dirty_pitch_slots_[i];
        if (idx >= entries_.size() || entries_[idx].gpu_va == 0 || !entries_[idx].track_cpu_dirty) {
            continue;
        }
        dirty_pitch_slots_[w++] = idx;
        auto& tex = entries_[idx];
        if (tex.image == VK_NULL_HANDLE || tex.cpu_shadow_ptr == nullptr) continue;
        if (!tex.cpu_dirty_pending) {
            if (tex.last_frame + 4u < cur_frame_ || tex.last_dirty_check_frame == cur_frame_) continue;
        }
        const uint32_t row_bytes = (tex.pitch_row_bytes > 0u) ? tex.pitch_row_bytes : tex.width;
        const uint32_t stride = (tex.pitch_bytes >= row_bytes) ? tex.pitch_bytes : row_bytes;
        const bool dp_win_valid = (tex.last_dirty_check_frame != 0u &&
                                   tex.last_dirty_check_frame != UINT32_MAX &&
                                   cur_frame_ >= tex.last_dirty_check_frame &&
                                   (cur_frame_ - tex.last_dirty_check_frame) <= 2u);
        if (!tex.cpu_dirty_pending && is_dirty_range != nullptr && dp_win_valid) {
            const uint64_t span_bytes = static_cast<uint64_t>(stride) * static_cast<uint64_t>(tex.height);
            bool any_dirty = false;
            uint64_t done = 0ull;
            while (done < span_bytes) {
                uint64_t contig = 0ull;
                const uint64_t cva = translate_span ? translate_span(tex.gpu_va + done, &contig, user)
                                                    : translate_va(tex.gpu_va + done, user);
                if (cva < 0x100000ull || cva >= 0x4000000000ull) {
                    any_dirty = true;
                    break;
                }
                const uint64_t rem = span_bytes - done;
                const uint64_t step = (translate_span && contig > 0ull)
                                          ? ((rem < contig) ? rem : contig)
                                          : ((rem < (0x1000ull - ((tex.gpu_va + done) & 0xFFFull)))
                                                 ? rem
                                                 : (0x1000ull - ((tex.gpu_va + done) & 0xFFFull)));
                if (is_dirty_range(cva, step, dirty_user)) {
                    any_dirty = true;
                    break;
                }
                done += step;
            }
            if (!any_dirty) {
                tex.last_dirty_check_frame = cur_frame_;
                continue;
            }
        }
        const uint64_t fcpu = translate_va(tex.gpu_va, user);
        const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
        if (!tex.pitch_non_contig && !has_src) continue;
        if (tex.pitch_non_contig && translate_span == nullptr && translate_span_ts == nullptr) continue;
        if (cnt < max_jobs) {
            out_jobs[cnt++] = {idx, has_src ? (fastmem_base + fcpu) : nullptr, tex.width, tex.height,
                               stride, tex.cpu_shadow_ptr, tex.shadow_is_stripe_hash, row_bytes,
                               tex.gpu_va, tex.pitch_non_contig, fastmem_base,
                               translate_span, translate_span_ts, user};
        }
    }
    dirty_pitch_slots_.resize(w);
    return cnt;
}

void TextureCache::CheckDirtyPitchR8Slice(const ActiveDirtyPitchJob& job, uint32_t y_start, uint32_t y_end,
                                          uint32_t* out_min_y, uint32_t* out_max_y, uint32_t wid) {
    uint32_t min_y = UINT32_MAX;
    uint32_t max_y = 0u;
    const bool can_read = job.non_contig
        ? (job.shadow_is_stripe_hash && job.fastmem != nullptr &&
           (job.translate_span_ts != nullptr || job.translate_span != nullptr))
        : (job.src != nullptr);
    if (y_start < y_end && y_end <= job.height && can_read && job.shadow) {
        const size_t row_bytes = (job.row_bytes > 0u) ? job.row_bytes : job.width;
        const size_t stride = (job.pitch_bytes >= row_bytes) ? job.pitch_bytes : row_bytes;
        if (job.shadow_is_stripe_hash) {
            constexpr uint32_t kStripe = 64u;
            const auto* hashes = reinterpret_cast<const uint64_t*>(job.shadow);
            const uint32_t s0 = y_start / kStripe;
            const uint32_t s1 = (y_end + kStripe - 1u) / kStripe;
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t y = s * kStripe;
                if (y >= job.height) break;
                const uint32_t h = (y + kStripe <= job.height) ? kStripe : (job.height - y);
                const uint64_t nh = job.non_contig
                    ? HashPitchR8StripeSpan(job.gpu_va, static_cast<uint32_t>(row_bytes), stride, y, h,
                                            job.fastmem, job.translate_span, job.translate_span_ts,
                                            wid, job.tr_user)
                    : HashPitchR8Stripe(job.src, static_cast<uint32_t>(row_bytes), stride, y, h);
                if (nh != hashes[s]) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + h;
                }
            }
        } else if (stride == row_bytes) {
            constexpr uint32_t kStripe = 64u;
            for (uint32_t y = y_start; y < y_end; y += kStripe) {
                const uint32_t h = (y + kStripe <= y_end) ? kStripe : (y_end - y);
                const size_t off = static_cast<size_t>(y) * row_bytes;
                const size_t len = static_cast<size_t>(h) * row_bytes;
                if (std::memcmp(job.src + off, job.shadow + off, len) != 0) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + h;
                }
            }
        } else {
            for (uint32_t y = y_start; y < y_end; ++y) {
                if (std::memcmp(job.src + static_cast<size_t>(y) * stride,
                                job.shadow + static_cast<size_t>(y) * row_bytes, row_bytes) != 0) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + 1u;
                }
            }
        }
    }
    if (out_min_y) *out_min_y = min_y;
    if (out_max_y) *out_max_y = max_y;
}

bool TextureCache::FinishDirtyPitchR8(uint32_t entry_idx, const uint8_t* src, uint32_t min_y, uint32_t max_y,
                                      VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                      bool* out_staging_full,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span, void* tr_user) {
    if (entry_idx >= entries_.size()) return false;
    const auto& tex = entries_[entry_idx];
    if (min_y >= max_y || max_y > tex.height) {
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return false;
    }
    VkCommandBuffer cb = get_cb ? get_cb(cb_user) : VK_NULL_HANDLE;
    if (cb == VK_NULL_HANDLE) return false;
    return UploadDirtyPitchR8(cb, tex, src, min_y, max_y, out_staging_full,
                              fastmem_base, translate_span, tr_user);
}

uint32_t TextureCache::RefreshAllDirtyPitchR8(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                              const uint8_t* fastmem_base,
                                              uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                              void* user, bool* out_staging_full,
                                              TranslateSpanFn translate_span) {
    if (!fastmem_base || !translate_va || dirty_pitch_slots_.empty()) return 0u;
    uint32_t uploaded = 0u;
    size_t w = 0u;
    for (size_t i = 0; i < dirty_pitch_slots_.size(); ++i) {
        const uint32_t idx = dirty_pitch_slots_[i];
        if (idx >= entries_.size() || entries_[idx].gpu_va == 0 || !entries_[idx].track_cpu_dirty) {
            continue;
        }
        dirty_pitch_slots_[w++] = idx;
        const auto& tex = entries_[idx];
        // Skip inactive menu fonts not bound in the last 4 frames (if one reappears later,
        // RunWorkerResolveTextures checks last_dirty_check_frame != cur_frame and updates it on that 1 frame).
        if (tex.last_frame + 4u < cur_frame_) continue;
        const uint64_t fcpu = translate_va(tex.gpu_va, user);
        const bool has_src = (fcpu >= 0x100000ull && fcpu < 0x4000000000ull);
        if (!tex.pitch_non_contig && !has_src) continue;
        if (tex.pitch_non_contig && translate_span == nullptr) continue;
        const uint8_t* src_ptr = has_src ? (fastmem_base + fcpu) : nullptr;
        uint32_t dy0 = 0, dy1 = 0;
        if (CheckDirtyPitchR8(tex, src_ptr, &dy0, &dy1, fastmem_base, translate_span, user)) {
            VkCommandBuffer cb = get_cb ? get_cb(cb_user) : VK_NULL_HANDLE;
            if (cb != VK_NULL_HANDLE) {
                bool st_full = false;
                if (UploadDirtyPitchR8(cb, tex, src_ptr, dy0, dy1, &st_full, fastmem_base, translate_span, user)) {
                    ++uploaded;
                } else if (st_full && out_staging_full) {
                    *out_staging_full = true;
                }
            }
        }
    }
    dirty_pitch_slots_.resize(w);
    return uploaded;
}

} // namespace mariachii::gpu
