// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder.h"
#include "gpu/recorder_buffers_inl.h"
#include "gpu/recorder_jobs_inl.h"
#include "gpu/mframe.h"
#include "gpu/binding_source.h"
#include "gpu/storage_span.h"
#include "platform/ps5/log.h"
#include "gpu/storage_writes.h"

#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mariachii::gpu {

// The caller owns the recorder between the previous fence and the current submit.
// References are valid only until ResolveDrawTextures resumes.
void ParallelRecorder::CollectCaptureInputs(MframeCaptureInput& input) {
    input.open_source_driver = open_source_driver_;
    tex_cache_.CollectCaptureRanges(input.texture_ranges);
    const uint32_t frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    bool inv_gw_pool = false;
    for (const auto& entry : ssbo_entries_) {
        // Indirect and GPU-copy consumers can reference an earlier producer without
        // visiting ResolvePersistentSsbo again. Retain all live writers.
        if (!entry.gpu_written && entry.last_used_frame != frame) continue;
        const uint32_t slot = entry.gpu_written ? 0u : entry.active_slot;
        if (!entry.host_va[slot] || !entry.size || !entry.guest_va ||
            entry.host_off[slot] + entry.size > ssbo_pool_.Capacity()) continue;
        if (entry.gpu_written) {
            // PS5 Direct Memory is WB CPU-cached and non-snooped by GPU writes.
            // Evict stale CPU cache lines before SaveCore reads GPU-written SSBO bytes
            // (exposure, luminance, skinning, indirect-draw, and cpu_no_access buffers).
#ifndef MARIACHII_HOST_BUILD
            ssbo_pool_.FlushCpuRangeNoFence(entry.host_off[slot], entry.size);
            inv_gw_pool = true;
#else
            if (!ssbo_pool_.IsCoherent()) {
                ssbo_pool_.InvalidateCpuRange(entry.host_off[slot], entry.size);
            }
#endif
        }
        const uint32_t flags = (entry.gpu_written ? kStorageWritten : 0u) |
                               (entry.probed_compute_span ? kStorageProbed : 0u) |
                               ((entry.gpu_written && entry.cpu_no_access) ? kStorageCpuNoAccess : 0u);
        input.buffers.push_back({entry.guest_va, entry.size, ssbo_pool_.MappedBase() + entry.host_off[slot],
                                 entry.host_off[slot], flags});
    }
    if (inv_gw_pool) ssbo_pool_.FlushCpuFence();
    // Match the CPU delta commands at the beginning of the primary command buffer.
    pending_cpu_ssbo_patches_.ForEach([&](const StorageWrites::Word& p) {
        if (p.entry_idx >= ssbo_entries_.size()) return;
        const auto& e = ssbo_entries_[p.entry_idx];
        if (e.guest_va && p.word_idx < e.size / 4) {
            input.buffers.push_back({e.guest_va + 4ull * p.word_idx, 4,
                                     reinterpret_cast<const uint8_t*>(&p.value), p.host_off, kStorageCpuPatch});
        }
    });
}

void ParallelRecorder::CollectBindings(const std::vector<DrawPacket>& draws,
                                       const std::vector<ComputeDispatchPacket>& computes,
                                       std::vector<MframeBinding>& out,
                                       const std::vector<PassBatch>* passes) const {
    out.clear();
    const uint64_t pool = ssbo_pool_.GpuBase();
    constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
    constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
    auto logical_scratch_va = [&](uint32_t draw_idx, const CachedTexture* texture) -> uint64_t {
        if (!texture) return 0ull;
        if (!passes || draw_idx >= draws.size()) return texture->gpu_va;
        const uint32_t pi = draws[draw_idx].pass_index;
        if (pi >= passes->size()) return texture->gpu_va;
        const auto& pb = (*passes)[pi];
        const uint8_t eff_mask = static_cast<uint8_t>(pb.self_sample_rt_mask | (pb.self_sample_rt ? 1u : 0u));
        if (eff_mask == 0u) return texture->gpu_va;
        for (uint32_t rti = 0u; rti < 8u; ++rti) {
            if ((eff_mask & (1u << rti)) == 0u) continue;
            const uint32_t ss = (pb.self_scratch_slots[rti] >= kScratchFirst && pb.self_scratch_slots[rti] <= kScratchLast)
                                    ? pb.self_scratch_slots[rti]
                                    : pb.self_scratch_slot;
            if (ss < kScratchFirst || ss > kScratchLast) continue;
            const auto& sl = rt_pool_[ss];
            if (texture == &sl.tex || texture == &sl.tex_unorm || texture == &sl.tex_e5b9g9r9 ||
                (sl.image != VK_NULL_HANDLE && texture->image == sl.image)) {
                const uint64_t rva = (rti == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[rti];
                if (rva != 0ull) return rva;
            }
        }
        return texture->gpu_va;
    };
    auto append = [&](uint32_t index, bool compute, uint16_t bi, const shader::CompiledPipeline& cp,
                      uint64_t a, uint64_t b) {
        const auto type = cp.bindings[bi].type;
        if (type == 0u) return; // UBO slices and offsets are already in the packet.
        MframeBinding item{};
        item.index = index;
        item.binding = bi;
        item.type = type;
        item.compute = compute;
        item.source = BindingSource(cp.bindings[bi], cp.handle_programs);
        if (type == 2 || type == 3) {
            const auto* texture = reinterpret_cast<const CachedTexture*>(a);
            if (!texture || !texture->view) texture = fallback_tex_;
            item.fallback = !texture || texture == fallback_tex_ ? 1u :
                texture == neutral_fog_tex_ ? 2u : texture == neutral_chroma_tex_ ? 3u : 0u;
            if (texture) {
                item.gpu_va = compute ? texture->gpu_va : logical_scratch_va(index, texture);
                item.key = texture->view_key;
            }
        } else if (a >= pool && a - pool < ssbo_pool_.Capacity()) {
            item.key = a - pool;
            item.size = static_cast<uint32_t>(b);
        } else {
            item.fallback = a ? 4u : 1u;
        }
        out.push_back(item);
    };
    for (uint32_t di = 0; di < draws.size(); ++di) {
        const auto* cp = draws[di].pipeline_id ? pipe_cache_.FindById(draws[di].pipeline_id) : nullptr;
        if (!cp) continue;
        uint32_t cnt = 0;
        const DrawBoundSlot* db = DrawBoundsFor(di, &cnt);
        for (uint16_t bi = 0; bi < cp->bindings.size(); ++bi) {
            const DrawBoundSlot slot = db && bi < cnt && cp->bindings[bi].type != 3 ? db[bi] : DrawBoundSlot{};
            append(di, false, bi, *cp, slot.a, slot.b);
        }
    }
    for (uint32_t ci = 0; ci < computes.size(); ++ci) {
        const auto& c = computes[ci];
        const auto* cp = c.pipeline_id ? pipe_cache_.FindById(c.pipeline_id) : nullptr;
        if (!cp) continue;
        for (uint16_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
            const uint8_t type = cp->bindings[bi].type;
            const uint64_t a = type == 2 || type == 3 ? reinterpret_cast<uint64_t>(c.bound_tex[bi])
                                                       : c.bound_ssbo_va[bi];
            append(ci, true, bi, *cp, a, c.bound_ssbo_sz[bi]);
        }
    }
}

#ifdef MARIACHII_HOST_BUILD
bool ParallelRecorder::RestoreStorage(const MframeData& frame,
                                      const uint8_t* fastmem_base,
                                      TranslateSpanWorkerFn translate_span_ts,
                                      void* translate_user) {
    if (!ssbo_entries_.empty() || !ssbo_pool_.MappedBase()) {
        platform::Log("ssbo_pool: RestoreStorage failed (entries=%zu mapped=%d)",
                      ssbo_entries_.size(), ssbo_pool_.MappedBase() != nullptr ? 1 : 0);
        return false;
    }
    const uint32_t current = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    struct RestoreRange {
        const MframeData::SsboPatch* patch;
        uint32_t entry_idx;
    };
    auto read_span = [&](uint64_t va, uint64_t* span) -> uint64_t {
        if (!translate_span_ts) {
            *span = 0;
            return 0;
        }
        const uint64_t c = translate_span_ts(va, span, 0u, translate_user);
        if (c < 0x100000ull || c >= 0x4000000000ull) {
            *span = 0;
            return 0;
        }
        *span = std::min<uint64_t>(*span, 0x4000000000ull - c);
        return c;
    };
    struct RestorePlan {
        const MframeData::SsboPatch* patch = nullptr;
        size_t phase = 0;
        size_t captured_base = 0;
        size_t alloc_off = SIZE_MAX;
        size_t bytes = 0;
        bool exact_phase = true;
    };
    std::vector<RestorePlan> plans;
    plans.reserve(frame.ssbo_patches.size());
    for (const auto& b : frame.ssbo_patches) {
        if (b.flags & kStorageCpuPatch) continue;
        const size_t phase = SsboPhaseForGuestVa(b.gpu_va);
        const size_t cap_phase = static_cast<size_t>(b.info.offset & 255u);
        if (!b.gpu_va || b.data.empty() ||
            (b.flags & ~(kStorageWritten | kStorageProbed | kStorageCpuNoAccess)) ||
            b.data.size() > ssbo_pool_.Capacity() || (cap_phase != 0u && cap_phase != phase) ||
            ssbo_entries_.size() + plans.size() + 1 >= kSsboCacheBuckets) {
            platform::Log("ssbo_pool: RestoreStorage invalid patch gva=0x%llx sz=%zu off=0x%llx flags=0x%x cap=%zu entries=%zu",
                          static_cast<unsigned long long>(b.gpu_va), b.data.size(),
                          static_cast<unsigned long long>(b.info.offset), b.flags,
                          ssbo_pool_.Capacity(), ssbo_entries_.size() + plans.size());
            return false;
        }
        const size_t need = b.data.size() + phase;
        const size_t bytes = ((need < 256u ? 256u : need) + 255u) & ~size_t{255};
        const size_t base_off = static_cast<size_t>(b.info.offset & ~uint64_t{255});
        if (bytes > ssbo_pool_.Capacity()) {
            platform::Log("ssbo_pool: RestoreStorage size out of range gva=0x%llx bytes=%zu cap=%zu",
                          static_cast<unsigned long long>(b.gpu_va), bytes, ssbo_pool_.Capacity());
            return false;
        }
        plans.push_back({&b, phase, base_off, SIZE_MAX, bytes, cap_phase == phase});
    }
    auto release_reserved = [&]() {
        for (const auto& pl : plans) {
            if (pl.alloc_off != SIZE_MAX) ssbo_alloc_.Free(pl.alloc_off, pl.bytes);
        }
    };
    for (auto& pl : plans) {
        if (!pl.exact_phase) continue;
        if (pl.captured_base > ssbo_pool_.Capacity() - pl.bytes) {
            platform::Log("ssbo_pool: RestoreStorage offset out of range gva=0x%llx off=%zu bytes=%zu cap=%zu",
                          static_cast<unsigned long long>(pl.patch->gpu_va), pl.captured_base, pl.bytes, ssbo_pool_.Capacity());
            release_reserved();
            return false;
        }
        if (!ssbo_alloc_.ReserveAt(pl.captured_base, pl.bytes)) {
            platform::Log("ssbo_pool: RestoreStorage ReserveAt failed gva=0x%llx off=%zu bytes=%zu",
                          static_cast<unsigned long long>(pl.patch->gpu_va), pl.captured_base, pl.bytes);
            release_reserved();
            return false;
        }
        pl.alloc_off = pl.captured_base;
    }
    for (auto& pl : plans) {
        if (pl.exact_phase) continue;
        if (pl.captured_base <= ssbo_pool_.Capacity() - pl.bytes &&
            ssbo_alloc_.ReserveAt(pl.captured_base, pl.bytes)) {
            pl.alloc_off = pl.captured_base;
        } else {
            uint64_t aoff = 0ull;
            if (!ssbo_alloc_.Alloc(pl.bytes, 256u, &aoff)) {
                platform::Log("ssbo_pool: RestoreStorage phase-aligned Alloc failed gva=0x%llx bytes=%zu",
                              static_cast<unsigned long long>(pl.patch->gpu_va), pl.bytes);
                release_reserved();
                return false;
            }
            pl.alloc_off = static_cast<size_t>(aoff);
        }
    }
    std::vector<RestoreRange> ranges;
    for (const auto& pl : plans) {
        const auto& b = *pl.patch;
        const size_t base_off = pl.alloc_off;
        const size_t bytes = pl.bytes;
        const size_t off = base_off + pl.phase;
        if (!ssbo_pool_.EnsureRangeCommitted(base_off, bytes)) {
            platform::Log("ssbo_pool: RestoreStorage EnsureRangeCommitted failed gva=0x%llx off=%zu bytes=%zu",
                          static_cast<unsigned long long>(b.gpu_va), base_off, bytes);
            release_reserved();
            return false;
        }
        if (pl.phase > 0u) {
            std::memset(ssbo_pool_.MappedBase() + base_off, 0, pl.phase);
        }
        uint8_t* ptr = ssbo_pool_.MappedBase() + off;
        std::memcpy(ptr, b.data.data(), b.data.size());
        if (MframeChecksum(ptr, b.data.size()) != b.info.checksum) {
            platform::Log("ssbo_pool: RestoreStorage checksum mismatch gva=0x%llx off=%zu sz=%zu",
                          static_cast<unsigned long long>(b.gpu_va), off, b.data.size());
            release_reserved();
            return false;
        }
        const size_t tail = bytes - pl.phase - b.data.size();
        if (tail > 0u) std::memset(ptr + b.data.size(), 0, tail);
        ssbo_pool_.FlushCpuRangeNoFence(base_off, bytes);
        PersistentSsboEntry e{};
        e.guest_va = b.gpu_va;
        e.host_off[0] = off;
        e.host_va[0] = ssbo_pool_.GpuBase() + off;
        e.size = static_cast<uint32_t>(b.data.size());
        e.pool_sz = static_cast<uint32_t>(bytes);
        e.last_used_frame = e.last_checked_frame = e.last_upload_frame[0] = e.last_presync_frame = current;
        e.gpu_written = (b.flags & kStorageWritten) != 0;
        e.probed_compute_span = (b.flags & kStorageProbed) != 0;
        e.cpu_no_access = e.gpu_written && ((b.flags & kStorageCpuNoAccess) != 0);
        e.in_active_ro = !e.gpu_written;
        const uint32_t index = static_cast<uint32_t>(ssbo_entries_.size());
        if (e.gpu_written) {
            // Preserve live GPU contents in ssbo_pool_/gpu_words while seeding the CPU shadow
            // baseline from restored Frame-0 fastmem so untouched CPU RAM never clobbers live
            // GPU-written exposure/history SSBOs on Frame 1+ of .mseq / --repeat-live replays.
            if (e.UsesLargeShadow() && !e.cpu_no_access && fastmem_base != nullptr &&
                translate_span_ts != nullptr) {
                e.large_shadow = std::make_unique<LargeSsboShadowTable>();
                auto& table = *e.large_shadow;
                const uint32_t pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                table.init_page_hashes.resize(pages);
                if (pages <= kMaxFullHashLargePages) table.page_gpu_hashes.resize(pages);
                alignas(16) uint8_t cpu[kLargeSsboPageBytes];
                for (uint32_t p = 0u; p < pages; ++p) {
                    const uint32_t base = p << kLargeSsboPageShift;
                    const uint32_t n = std::min(kLargeSsboPageBytes, e.size - base) & ~3u;
                    if (!n) continue;
                    table.init_page_hashes[p] = HashGuestLargeSsboPageImpl(
                        e.guest_va, e.size, p, fastmem_base, read_span, cpu);
                    if ((p && e.size > kLargeShadowFullRangeMaxBytes && std::memcmp(cpu, ptr + base, n) == 0) ||
                        table.pages.size() >= kMaxLargeShadowPages) {
                        if (!table.page_gpu_hashes.empty()) {
                            table.page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(ptr + base, n / 4u);
                        }
                        continue;
                    }
                    auto* page = table.EnsurePage(p, e.size / 4u, ptr, nullptr, current, cpu);
                    if (page) {
                        for (uint32_t lw = 0u; lw < page->word_count; ++lw) {
                            if (page->gpu_words[lw] != page->shadow_words[lw] || page->gpu_words[lw] != 0u) {
                                page->shadow_flags[lw] = kSsboWordGpuWrote;
                            }
                        }
                    }
                }
            } else if (!e.UsesLargeShadow() && !e.cpu_no_access && (e.size >= 4u)) {
                const uint32_t nw = e.size / 4u;
                const size_t nbytes = static_cast<size_t>(nw) * 4u;
                e.gpu_words.resize(nw);
                std::memcpy(e.gpu_words.data(), ptr, nbytes);
                e.shadow_words = e.gpu_words;
                if (fastmem_base != nullptr && translate_span_ts != nullptr) {
                    uint8_t* shadow_dst = reinterpret_cast<uint8_t*>(e.shadow_words.data());
                    std::memset(shadow_dst, 0, nbytes);
                    size_t done = 0u;
                    while (done < nbytes) {
                        uint64_t contig = 0ull;
                        const uint64_t cva = translate_span_ts(e.guest_va + done, &contig, 0u, translate_user);
                        const size_t rem = nbytes - done;
                        const size_t step = (contig > 0ull && contig < rem)
                                                ? static_cast<size_t>(contig)
                                                : ((contig >= rem) ? rem : std::min<size_t>(rem, 0x1000u));
                        if (cva >= 0x100000ull && cva < 0x4000000000ull &&
                            contig > 0ull && step <= (0x4000000000ull - cva)) {
                            std::memcpy(shadow_dst + done, fastmem_base + cva, step);
                        }
                        done += step;
                    }
                }
                e.shadow_flags.assign(nw, 0u);
                for (uint32_t wi = 0u; wi < nw; ++wi) {
                    if (e.gpu_words[wi] != e.shadow_words[wi] || e.gpu_words[wi] != 0u) {
                        e.shadow_flags[wi] = kSsboWordGpuWrote;
                    }
                }
            }
            MarkGpuWrittenDirty();
            e.last_gpu_write_frame = current;
            gpu_written_ssbo_indices_.push_back(index);
        } else {
            ro_ssbo_indices_.push_back(index);
            if (bytes >= 4u * 1024u * 1024u) large_ro_ssbo_indices_.push_back(index);
        }
        ssbo_entries_.push_back(std::move(e));
        ranges.push_back({&b, index});
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const RestoreRange& a, const RestoreRange& b) { return a.patch->info.offset < b.patch->info.offset; });
    // A guest page may alias several live views. Address the intended one by pool
    // offset. CPU address translation cannot represent GPU-only tail padding.
    for (const auto& p : frame.ssbo_patches) {
        if (!(p.flags & kStorageCpuPatch)) continue;
        auto it = std::upper_bound(ranges.begin(), ranges.end(), p.info.offset,
            [](uint64_t off, const RestoreRange& v) { return off < v.patch->info.offset; });
        if (it == ranges.begin() || p.flags != kStorageCpuPatch || p.data.size() != 4) return false;
        const auto& ref = *--it;
        const auto& owner = *ref.patch;
        const uint64_t delta = p.info.offset - owner.info.offset;
        if (!(owner.flags & kStorageWritten) || (delta & 3u) || delta > owner.data.size() ||
            owner.data.size() - delta < 4 || p.gpu_va != owner.gpu_va + delta) return false;
        auto& entry = ssbo_entries_[ref.entry_idx];
        const size_t dst_off = entry.host_off[0] + static_cast<size_t>(delta);
        std::memcpy(ssbo_pool_.MappedBase() + dst_off, p.data.data(), 4);
        ssbo_pool_.FlushCpuRangeNoFence(dst_off, 4u);
        uint32_t w = 0u;
        std::memcpy(&w, p.data.data(), 4u);
        const uint32_t wi = static_cast<uint32_t>(delta >> 2);
        if (!entry.UsesLargeShadow()) {
            if (wi < entry.shadow_words.size()) entry.shadow_words[wi] = w;
            if (wi < entry.gpu_words.size()) entry.gpu_words[wi] = w;
            if (wi < entry.shadow_flags.size()) entry.shadow_flags[wi] = 0u;
            entry.InvalidateBlockHash(wi);
        } else if (entry.large_shadow) {
            const uint32_t page_idx = wi >> (kLargeSsboPageShift - 2u);
            const uint32_t pw = wi & (kLargeSsboPageWords - 1u);
            if (page_idx < entry.large_shadow->page_gpu_hashes.size()) {
                entry.large_shadow->page_gpu_hashes[page_idx].valid = false;
            }
            if (auto* pg = entry.large_shadow->FindPage(page_idx); pg != nullptr && pw < pg->word_count) {
                pg->shadow_words[pw] = w;
                pg->gpu_words[pw] = w;
                pg->shadow_flags[pw] = 0u;
                pg->block_hash.valid = false;
            }
        }
    }
    ssbo_pool_.FlushCpuFence();
    RebuildSsboHash();
    ssbo_pool_.FlushWritten();
    replay_input_live_.assign(ssbo_entries_.size(), 1u);
    replay_restored_storage_ = true;
    return true;
}

uint32_t ParallelRecorder::ApplyReplayCpuSsboPatches(const MframeData& frame) {
    if (!ssbo_pool_.MappedBase() || frame.ssbo_patches.empty()) return 0u;
    uint32_t applied = 0u;
    for (const auto& p : frame.ssbo_patches) {
        if ((p.flags & kStorageCpuPatch) == 0u || p.data.size() != 4u || p.gpu_va == 0ull) continue;
        PersistentSsboEntry* owner = nullptr;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[idx];
            if (!e.gpu_written || e.host_va[0] == 0ull) continue;
            if (p.info.offset >= e.host_off[0] &&
                p.info.offset - e.host_off[0] <= e.size &&
                e.size - (p.info.offset - e.host_off[0]) >= 4u &&
                p.gpu_va == e.guest_va + (p.info.offset - e.host_off[0])) {
                owner = &e;
                break;
            }
        }
        if (owner == nullptr) {
            for (const uint32_t idx : gpu_written_ssbo_indices_) {
                if (idx >= ssbo_entries_.size()) continue;
                auto& e = ssbo_entries_[idx];
                if (!e.gpu_written || e.host_va[0] == 0ull) continue;
                if (p.gpu_va >= e.guest_va &&
                    p.gpu_va - e.guest_va <= e.size &&
                    e.size - (p.gpu_va - e.guest_va) >= 4u) {
                    owner = &e;
                    break;
                }
            }
        }
        if (owner == nullptr) continue;
        const uint64_t delta = p.gpu_va - owner->guest_va;
        if ((delta & 3u) != 0ull || delta > owner->size || owner->size - delta < 4u) continue;
        const size_t pool_off = owner->host_off[0] + static_cast<size_t>(delta);
        if (pool_off > ssbo_pool_.Capacity() || ssbo_pool_.Capacity() - pool_off < 4u) continue;
        if (!ssbo_pool_.EnsureRangeCommitted(pool_off, 4u)) continue;
        std::memcpy(ssbo_pool_.MappedBase() + pool_off, p.data.data(), 4u);
        ssbo_pool_.FlushCpuRangeNoFence(pool_off, 4u);
        uint32_t w = 0u;
        std::memcpy(&w, p.data.data(), 4u);
        const uint32_t wi = static_cast<uint32_t>(delta >> 2);
        if (!owner->UsesLargeShadow()) {
            if (wi < owner->shadow_words.size()) owner->shadow_words[wi] = w;
            if (wi < owner->gpu_words.size()) owner->gpu_words[wi] = w;
            if (wi < owner->shadow_flags.size()) owner->shadow_flags[wi] = 0u;
            const uint32_t b = wi >> kSsboHashBlockShift;
            if (b < owner->block_hashes.size()) owner->block_hashes[b].valid = false;
        } else if (owner->large_shadow) {
            const uint32_t page_idx = wi >> (kLargeSsboPageShift - 2u);
            const uint32_t pw = wi & (kLargeSsboPageWords - 1u);
            if (page_idx < owner->large_shadow->page_gpu_hashes.size()) {
                owner->large_shadow->page_gpu_hashes[page_idx].valid = false;
            }
            if (auto* pg = owner->large_shadow->FindPage(page_idx); pg != nullptr && pw < pg->word_count) {
                pg->shadow_words[pw] = w;
                pg->gpu_words[pw] = w;
                pg->shadow_flags[pw] = 0u;
                pg->block_hash.valid = false;
            }
        }
        ++applied;
    }
    if (applied > 0u) ssbo_pool_.FlushCpuFence();
    return applied;
}
#endif

namespace {
struct CheckpointStorageSpan {
    ParallelRecorder::TranslateSpanWorkerFn translate;
    void* user;

    uint64_t operator()(uint64_t va, uint64_t* span) const {
        const uint64_t cpu = translate(va, span, 0u, user);
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull) {
            *span = 0;
            return 0;
        }
        *span = std::min<uint64_t>(*span, 0x4000000000ull - cpu);
        return cpu;
    }
};
} // namespace

#ifdef MARIACHII_HOST_BUILD
void ParallelRecorder::ApplyReplayStorageInputs(const MframeData& frame, const uint8_t* fastmem,
                                                 TranslateSpanWorkerFn translate, void* user) {
    if (!replay_restored_storage_ || !fastmem || !translate || !ssbo_pool_.MappedBase()) return;
    const CheckpointStorageSpan read{translate, user};
    size_t index = 0;
    bool copied = false;
    for (const auto& p : frame.ssbo_patches) {
        if (p.flags & kStorageCpuPatch) continue;
        if (index >= ssbo_entries_.size() || index >= replay_input_live_.size()) break;
        // RestoreStorage assigns one slot per full snapshot in capture order.
        // A resize may relocate the prefix. Restore only the common live range.
        const size_t slot = index++;
        auto& e = ssbo_entries_[slot];
        if (!replay_input_live_[slot] || !(p.flags & kStorageWritten) ||
            !e.gpu_written || !e.host_va[0] || e.guest_va != p.gpu_va ||
            e.cpu_no_access != bool(p.flags & kStorageCpuNoAccess) ||
            e.size + (e.host_off[0] & 255u) > e.pool_sz) continue;
        const uint32_t bytes = static_cast<uint32_t>(std::min<size_t>(p.data.size(), e.size));
        if (!bytes || !ssbo_pool_.IsRangeResident(e.host_off[0], bytes)) continue;
        const uint32_t words = bytes / 4u;
        if (!e.cpu_no_access && !e.UsesLargeShadow() &&
            (words > e.shadow_words.size() || words > e.gpu_words.size() || words > e.shadow_flags.size())) continue;
        uint8_t* dst = ssbo_pool_.MappedBase() + e.host_off[0];
        std::memcpy(dst, p.data.data(), bytes);
        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[0], bytes);
        copied = true;
        if (e.cpu_no_access) continue;

        // Rebase the two sides independently. The guest RAM at the start
        // of the sequence is allowed to differ from the GPU history.
        alignas(16) uint8_t cpu[kLargeSsboPageBytes];
        for (uint32_t off = 0u; off < words; off += kLargeSsboPageWords) {
            const uint32_t page = off / kLargeSsboPageWords;
            const uint32_t n = std::min(kLargeSsboPageWords, words - off);
            const uint64_t hash = HashGuestLargeSsboPageImpl(e.guest_va, e.size, page, fastmem, read, cpu);
            auto seed = [&](uint32_t* guest, uint32_t* gpu, uint8_t* flags) {
                std::memcpy(guest, cpu, n * 4u);
                std::memcpy(gpu, dst + off * 4u, n * 4u);
                for (uint32_t w = 0; w < n; ++w)
                    flags[w] = (gpu[w] || guest[w]) ? kSsboWordGpuWrote : 0u;
            };
            if (!e.UsesLargeShadow()) {
                seed(e.shadow_words.data() + off, e.gpu_words.data() + off, e.shadow_flags.data() + off);
                e.InvalidateBlockHash(off);
            } else if (e.large_shadow) {
                auto& table = *e.large_shadow;
                if (page < table.init_page_hashes.size()) table.init_page_hashes[page] = hash;
                if (page < table.page_gpu_hashes.size()) table.page_gpu_hashes[page].valid = false;
                if (auto* pg = table.FindPage(page); pg && n <= pg->word_count) {
                    seed(pg->shadow_words, pg->gpu_words, pg->shadow_flags);
                    pg->block_hash.valid = false;
                }
            }
        }
    }
    if (copied) ssbo_pool_.FlushCpuFence();
}
#endif

bool ParallelRecorder::CaptureGpuWrittenSsbos(GpuSsboSink sink, void* user,
                                              size_t max_total_bytes,
                                              uint32_t* out_count,
                                              uint64_t* out_bytes,
                                              const uint8_t* fastmem_base,
                                              TranslateSpanWorkerFn translate_span_ts,
                                              void* translate_user) {
    if (out_count) *out_count = 0u;
    if (out_bytes) *out_bytes = 0ull;
    if (!initialized_ || fence_submitted_[0] || fence_submitted_[1] ||
        !ssbo_pool_.MappedBase() || !sink) {
        return false;
    }
    // Snapshot the owners, independent of any transient acceleration index.
    // No prefix is usable if a later owner is missing or aliases another.
    std::vector<const PersistentSsboEntry*> owners;
    owners.reserve(gpu_written_ssbo_indices_.size());
    uint64_t total = 0ull;
    const size_t cap = ssbo_pool_.Capacity();
    for (const auto& e : ssbo_entries_) {
        if (!e.gpu_written) continue;
        if (e.guest_va < 0x100000ull || !e.size || e.size > (128u << 20) ||
            e.guest_va > UINT64_MAX - e.size || e.host_off[0] >= cap ||
            e.size > cap - e.host_off[0] || e.size + (e.host_off[0] & 255u) > e.pool_sz || !e.host_va[0] ||
            e.host_va[0] != ssbo_pool_.GpuBase() + e.host_off[0] ||
            e.size > max_total_bytes - total) return false;
        owners.push_back(&e);
        total += e.size;
    }
    std::sort(owners.begin(), owners.end(), [](const auto* a, const auto* b) {
        return a->guest_va < b->guest_va;
    });
    for (size_t i = 1; i < owners.size(); ++i) {
        if (owners[i - 1]->guest_va + owners[i - 1]->size > owners[i]->guest_va) return false;
    }
    // A guest CPU write made after the last submission is already in RAM
    // but still pending for the GPU. Retain its previous CPU value so the
    // first resumed synchronization compares against the same baseline.
    using H = GpuSsboSnapshotHeader;
    if (owners.size() > H::kMaxRecords) return false;
    std::vector<std::vector<GpuSsboShadowWord>> deltas(owners.size());
    size_t shadow_bytes = 0, records = owners.size();
    const CheckpointStorageSpan read_span{translate_span_ts, translate_user};
    for (size_t i = 0; i < owners.size(); ++i) {
        const auto& e = *owners[i];
        ssbo_pool_.InvalidateCpuRange(e.host_off[0], e.size);
        if (e.cpu_no_access || (!e.UsesLargeShadow() && e.shadow_words.empty())) continue;
        if (!fastmem_base || !translate_span_ts) return false;
        auto& words = deltas[i];
        uint32_t tracked = 0;
        const auto* gpu = ssbo_pool_.MappedBase() + e.host_off[0];
        alignas(16) uint8_t cpu[kLargeSsboPageBytes];
        for (uint32_t off = 0; off < (e.size & ~3u); off += kLargeSsboPageBytes) {
            const uint32_t n = std::min(kLargeSsboPageBytes, e.size - off) & ~3u;
            const uint32_t p = off >> kLargeSsboPageShift;
            const auto hash = HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span, cpu);
            const uint8_t* prior = nullptr;
            size_t bytes = n;
            if (e.UsesLargeShadow() && e.large_shadow) {
                if (const auto* pg = e.large_shadow->FindPage(p)) {
                    if (pg->word_count != n / 4u) return false;
                    prior = reinterpret_cast<const uint8_t*>(pg->shadow_words);
                } else if (e.large_shadow->HasInitPageHash(p) && hash != e.large_shadow->init_page_hashes[p]) {
                    // A newly tracked dirty page is seeded from the GPU pool.
                    prior = gpu + off;
                }
            } else if (off / 4u < e.shadow_words.size()) {
                prior = reinterpret_cast<const uint8_t*>(e.shadow_words.data()) + off;
                bytes = std::min<size_t>(n, e.shadow_words.size() * 4u - off);
            }
            const bool dirty = prior && std::memcmp(prior, cpu, bytes) != 0;
            // Page zero is always tracked. Other sparse pages can use a
            // digest only if all three versions agree.
            if ((!p || dirty || std::memcmp(cpu, gpu + off, n) != 0) && ++tracked > kMaxLargeShadowPages)
                return false;
            if (!dirty) continue;
            for (uint32_t at = 0; at < bytes; at += 4) {
                uint32_t prev, now;
                std::memcpy(&prev, prior + at, 4);
                std::memcpy(&now, cpu + at, 4);
                if (prev == now) continue;
                if (sizeof(GpuSsboShadowWord) > H::kMaxShadowBytes - shadow_bytes ||
                    sizeof(GpuSsboShadowWord) > max_total_bytes - total) return false;
                words.push_back({(off + at) / 4u, prev});
                shadow_bytes += sizeof(GpuSsboShadowWord);
                total += sizeof(GpuSsboShadowWord);
            }
        }
        if (!words.empty() && ++records > H::kMaxRecords) return false;
    }
    for (size_t i = 0; i < owners.size(); ++i) {
        const auto& e = *owners[i];
        GpuSsboSnapshotHeader hdr{};
        hdr.guest_va = e.guest_va;
        hdr.size = e.size;
        hdr.flags = (e.probed_compute_span ? GpuSsboSnapshotHeader::Probed : 0u) |
                    (e.cpu_no_access ? H::CpuNoAccess : 0u) |
                    (!deltas[i].empty() ? H::HasCpuShadow : 0u);
        if (!sink(user, hdr, ssbo_pool_.MappedBase() + e.host_off[0], e.size)) return false;
        if (!deltas[i].empty()) {
            hdr.flags = H::CpuShadow;
            hdr.size = static_cast<uint32_t>(deltas[i].size() * sizeof(GpuSsboShadowWord));
            if (!sink(user, hdr, reinterpret_cast<const uint8_t*>(deltas[i].data()), hdr.size)) return false;
        }
    }
    if (out_count) *out_count = static_cast<uint32_t>(records);
    if (out_bytes) *out_bytes = total;
    return true;
}

bool ParallelRecorder::RestoreGpuWrittenSsbosStream(GpuSsboHeaderSource next_hdr,
                                                    GpuSsboBytesReader read_bytes,
                                                    void* user,
                                                    const uint8_t* fastmem_base,
                                                    TranslateSpanWorkerFn translate_span_ts,
                                                    void* translate_user,
                                                    uint32_t* out_count,
                                                    uint64_t* out_bytes) {
    if (out_count) *out_count = 0u;
    if (out_bytes) *out_bytes = 0ull;
    if (!initialized_ || !ssbo_entries_.empty() || !ssbo_pool_.MappedBase() ||
        !next_hdr || !read_bytes) {
        return false;
    }
    const uint32_t current = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
#ifdef MARIACHII_HOST_BUILD
    replay_input_live_.clear();
#endif
    using H = GpuSsboSnapshotHeader;
    const uint32_t allowed_flags = H::Probed | H::CpuNoAccess | H::HasCpuShadow;
    uint32_t count = 0u;
    size_t shadow_bytes = 0;
    uint64_t total = 0ull;
    uint64_t previous_end = 0;
    const CheckpointStorageSpan read_span{translate_span_ts, translate_user};
    auto abort_restore = [&] {
        for (const auto& e : ssbo_entries_) FreeSsboSlice(e.host_off[0], e.pool_sz);
        ssbo_entries_.clear();
        return false;
    };

    for (;;) {
        bool has_more = false;
        GpuSsboSnapshotHeader hdr{};
        if (!next_hdr(user, &has_more, &hdr)) return abort_restore();
        if (!has_more) break;
        if (count >= H::kMaxRecords || hdr.guest_va < 0x100000ull || hdr.size == 0u || hdr.size > (128u << 20) ||
            hdr.guest_va < previous_end || hdr.guest_va > UINT64_MAX - hdr.size ||
            (hdr.flags & ~allowed_flags) != 0u ||
            ssbo_entries_.size() + 1u >= kSsboCacheBuckets) {
            platform::Log("gpu_rec: invalid streamed SSBO header va=0x%llx sz=%u flags=0x%x",
                          static_cast<unsigned long long>(hdr.guest_va), hdr.size, hdr.flags);
            return abort_restore();
        }
        previous_end = hdr.guest_va + hdr.size;
        const size_t phase = SsboPhaseForGuestVa(hdr.guest_va);
        const size_t need = static_cast<size_t>(hdr.size) + phase;
        const size_t bytes = ((need < 256u ? 256u : need) + 255u) & ~size_t{255};
        size_t base_off = SIZE_MAX;
        if (bytes > ssbo_pool_.Capacity() || !ssbo_alloc_.Alloc(bytes, 256u, &base_off) || base_off == SIZE_MAX) {
            platform::Log("gpu_rec: streamed SSBO alloc failed va=0x%llx sz=%u",
                          static_cast<unsigned long long>(hdr.guest_va), hdr.size);
            return abort_restore();
        }
        const size_t off = base_off + phase;
        auto& e = ssbo_entries_.emplace_back();
        e.host_off[0] = off;
        e.pool_sz = static_cast<uint32_t>(bytes);
        if (base_off > ssbo_pool_.Capacity() - bytes || !ssbo_pool_.EnsureRangeCommitted(base_off, bytes))
            return abort_restore();
        if (phase > 0u) std::memset(ssbo_pool_.MappedBase() + base_off, 0, phase);
        uint8_t* ptr = ssbo_pool_.MappedBase() + off;
        if (!read_bytes(user, ptr, hdr.size)) return abort_restore();
        const size_t tail = bytes - phase - hdr.size;
        if (tail > 0u) {
            std::memset(ptr + hdr.size, 0, tail);
        }
        ssbo_pool_.FlushCpuRangeNoFence(base_off, bytes);

        e.guest_va = hdr.guest_va;
        e.host_va[0] = ssbo_pool_.GpuBase() + off;
        e.size = hdr.size;
        e.last_used_frame = current;
        e.last_upload_frame[0] = current;
        // Guest code can write again before the first resumed submission.
        e.last_presync_frame = 0;
        e.last_gpu_write_frame = current;
        e.gpu_written = true;
        e.in_active_ro = false;
        e.probed_compute_span = (hdr.flags & GpuSsboSnapshotHeader::Probed) != 0u;
        e.cpu_no_access = (hdr.flags & GpuSsboSnapshotHeader::CpuNoAccess) != 0u;

        // Preserve exact GPU contents in ssbo_pool_/gpu_words while seeding shadow_words
        // from restored guest CPU RAM so untouched CPU bytes never clobber GPU writes on Frame 1.
        if (e.UsesLargeShadow() && !e.cpu_no_access) {
            if (!fastmem_base || !translate_span_ts) return abort_restore();
            e.large_shadow = std::make_unique<LargeSsboShadowTable>();
            auto& table = *e.large_shadow;
            const uint32_t pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            table.init_page_hashes.resize(pages);
            if (pages <= kMaxFullHashLargePages) table.page_gpu_hashes.resize(pages);
            alignas(16) uint8_t cpu[kLargeSsboPageBytes];
            for (uint32_t p = 0; p < pages; ++p) {
                const uint32_t base = p << kLargeSsboPageShift;
                const uint32_t n = std::min(kLargeSsboPageBytes, e.size - base) & ~3u;
                if (!n) continue;
                table.init_page_hashes[p] = HashGuestLargeSsboPageImpl(
                    e.guest_va, e.size, p, fastmem_base, read_span, cpu);
                if (p && e.size > kLargeShadowFullRangeMaxBytes && !std::memcmp(cpu, ptr + base, n)) {
                    if (!table.page_gpu_hashes.empty())
                        table.page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(ptr + base, n / 4u);
                    continue;
                }
                auto* page = table.EnsurePage(p, e.size / 4u, ptr, nullptr, 0, cpu);
                if (!page) return abort_restore();
                for (uint32_t w = 0; w < page->word_count; ++w) {
                    if (page->gpu_words[w] != page->shadow_words[w] || page->gpu_words[w])
                        page->shadow_flags[w] = kSsboWordGpuWrote;
                }
            }
        } else if (e.size >= 4u && !e.cpu_no_access) {
            const uint32_t nw = e.size / 4u;
            const size_t nbytes = static_cast<size_t>(nw) * 4u;
            e.gpu_words.resize(nw);
            std::memcpy(e.gpu_words.data(), ptr, nbytes);
            e.shadow_words = e.gpu_words;
            if (fastmem_base != nullptr && translate_span_ts != nullptr) {
                uint8_t* shadow_dst = reinterpret_cast<uint8_t*>(e.shadow_words.data());
                size_t done = 0u;
                while (done < nbytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cva = translate_span_ts(hdr.guest_va + done, &contig, 0u, translate_user);
                    const size_t rem = nbytes - done;
                    const size_t step = (contig > 0ull && contig < rem) ? static_cast<size_t>(contig)
                                                                        : ((contig >= rem) ? rem : std::min<size_t>(rem, 0x1000u));
                    if (cva != 0ull && cva >= 0x100000ull && cva < 0x4000000000ull &&
                        contig > 0ull && step <= (0x4000000000ull - cva)) {
                        std::memcpy(shadow_dst + done, fastmem_base + cva, step);
                    }
                    done += step;
                }
            }
            e.shadow_flags.assign(nw, 0u);
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                if (e.gpu_words[wi] != e.shadow_words[wi] || e.gpu_words[wi] != 0u) {
                    e.shadow_flags[wi] = kSsboWordGpuWrote;
                }
            }
        }

        ++count;
        total += hdr.size;
        if (hdr.flags & H::HasCpuShadow) {
            H shadow{};
            if (count >= H::kMaxRecords || !next_hdr(user, &has_more, &shadow) || !has_more ||
                !ValidateGpuSsboShadowHeader(hdr, shadow, shadow_bytes)) return abort_restore();
            std::vector<GpuSsboShadowWord> words(shadow.size / sizeof(GpuSsboShadowWord));
            auto* raw = reinterpret_cast<uint8_t*>(words.data());
            if (!read_bytes(user, raw, shadow.size) ||
                !ValidateGpuSsboShadowWords(raw, shadow.size, e.size)) return abort_restore();
            for (const auto& word : words) {
                if (e.UsesLargeShadow()) {
                    const uint32_t p = word.index >> kSsboHashBlockShift;
                    // An untracked page had identical CPU and GPU contents.
                    auto* page = e.large_shadow->EnsurePage(p, e.size / 4u, ptr);
                    if (!page) return abort_restore();
                    const uint32_t w = word.index & (kLargeSsboPageWords - 1u);
                    page->shadow_words[w] = word.prior;
                    if (page->gpu_words[w] != word.prior) page->shadow_flags[w] |= kSsboWordGpuWrote;
                } else {
                    e.shadow_words[word.index] = word.prior;
                    if (e.gpu_words[word.index] != word.prior) e.shadow_flags[word.index] |= kSsboWordGpuWrote;
                }
            }
            ++count;
            shadow_bytes += shadow.size;
            total += shadow.size;
        }
    }

    if (count > 0u) {
        for (uint32_t i = 0; i < ssbo_entries_.size(); ++i) gpu_written_ssbo_indices_.push_back(i);
        MarkGpuWrittenDirty();
        ssbo_pool_.FlushCpuFence();
        RebuildSsboHash();
        ssbo_pool_.FlushWritten();
    }
    if (out_count) *out_count = count;
    if (out_bytes) *out_bytes = total;
    return true;
}

void ParallelRecorder::AbsorbSsboShadowInto(PersistentSsboEntry& dst, uint64_t rel_off,
                                            const PersistentSsboEntry& src, const uint8_t* dst_pool_base) {
    if ((rel_off & 3ull) != 0ull || rel_off >= dst.size) return;
    const uint32_t dst_total_w = dst.size / 4u;
    const uint32_t base_dw = static_cast<uint32_t>(rel_off >> 2);
    auto write_word = [&](uint32_t dw, uint32_t sw, uint32_t gw, uint8_t fl) {
        if (dw >= dst_total_w) return;
        if (dst.UsesLargeShadow()) {
            auto* pg = dst.EnsureLargeShadowPage(dw >> kSsboHashBlockShift, dst_pool_base);
            if (!pg) return;
            const uint32_t lw = dw & (kLargeSsboPageWords - 1u);
            if (lw < pg->word_count) {
                pg->shadow_words[lw] = sw;
                pg->gpu_words[lw] = gw;
                pg->shadow_flags[lw] = fl;
                pg->block_hash.valid = false;
            }
        } else if (dw < dst.shadow_words.size()) {
            dst.shadow_words[dw] = sw;
            if (dw < dst.gpu_words.size()) dst.gpu_words[dw] = gw;
            if (dw < dst.shadow_flags.size()) dst.shadow_flags[dw] = fl;
            dst.InvalidateBlockHash(dw);
        }
    };
    if (src.UsesLargeShadow()) {
        if (!src.large_shadow) return;
        for (const auto& spg : src.large_shadow->pages) {
            if (!spg || spg->word_count == 0u) continue;
            const uint32_t src_base_w = spg->page_idx << kSsboHashBlockShift;
            if (dst.UsesLargeShadow()) {
                dst.EnsureLargeShadowRange(rel_off + static_cast<uint64_t>(src_base_w) * 4ull,
                                           spg->word_count * 4u, dst_pool_base);
            }
            for (uint32_t lw = 0u; lw < spg->word_count; ++lw) {
                write_word(base_dw + src_base_w + lw, spg->shadow_words[lw], spg->gpu_words[lw], spg->shadow_flags[lw]);
            }
        }
        return;
    }
    const uint32_t snw = static_cast<uint32_t>(src.shadow_words.size());
    if (snw == 0u) {
        if (dst.UsesLargeShadow() && src.size > 0u) {
            const uint32_t seed_b = (src.size <= 2097152u) ? src.size : 4096u;
            dst.EnsureLargeShadowRange(rel_off, seed_b, dst_pool_base);
        }
        return;
    }
    if (dst.UsesLargeShadow()) {
        dst.EnsureLargeShadowRange(rel_off, snw * 4u, dst_pool_base);
    }
    for (uint32_t swi = 0u; swi < snw; ++swi) {
        const uint32_t gw = (swi < src.gpu_words.size()) ? src.gpu_words[swi] : src.shadow_words[swi];
        const uint8_t fl = (swi < src.shadow_flags.size()) ? src.shadow_flags[swi] : 0u;
        write_word(base_dw + swi, src.shadow_words[swi], gw, fl);
    }
}

void ParallelRecorder::EvictContainedRoSsbos(uint64_t gw_gva, uint32_t gw_sz, uint64_t gw_hva,
                                             uint32_t cur_frame, uint32_t exclude_idx) {
    if (gw_sz == 0u || gw_hva == 0ull || ro_ssbo_indices_.empty()) return;
    const uint64_t gw_end = gw_gva + gw_sz;
    uint32_t evicted = 0u;
    for (const uint32_t ridx : ro_ssbo_indices_) {
        if (ridx == exclude_idx || ridx >= ssbo_entries_.size()) continue;
        auto& ro = ssbo_entries_[ridx];
        if (ro.gpu_written || ro.guest_va == 0ull || ro.host_va[0] == 0ull || ro.size == 0u) continue;
        if (ro.guest_va < gw_gva || ro.guest_va + ro.size > gw_end) continue;
        const uint64_t rel = ro.guest_va - gw_gva;
        const uint32_t avail = static_cast<uint32_t>(gw_sz - rel);
        ssbo_relocs_.push_back({ro.host_va[0], ro.size, gw_hva + rel, avail});
        if (ro.host_va[1] != 0ull) {
            ssbo_relocs_.push_back({ro.host_va[1], ro.size, gw_hva + rel, avail});
        }
        if (ro.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({ro.host_off[0], ro.pool_sz, cur_frame});
            if (ro.host_va[1] != 0ull) retired_ssbo_slices_.push_back({ro.host_off[1], ro.pool_sz, cur_frame});
        }
        RetireSsboVersion(ro);
        ro = {};
        free_ssbo_entry_slots_.push_back(ridx);
        ++evicted;
    }
    if (evicted == 0u) return;
    {
        size_t w = 0;
        for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                ro_ssbo_indices_[w++] = ri;
            }
        }
        ro_ssbo_indices_.resize(w);
    }
    {
        size_t w = 0;
        for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = large_ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                large_ro_ssbo_indices_[w++] = ri;
            }
        }
        large_ro_ssbo_indices_.resize(w);
    }
    RebuildSsboHash();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

bool ParallelRecorder::IsActiveXfbRangeCovered(uint64_t gva, uint32_t need_bytes,
                                               uint32_t reader_draw_idx) const {
    if (active_xfb_ranges_.empty() || need_bytes == 0u) return false;
    const uint64_t req_end = gva + static_cast<uint64_t>(need_bytes);
    size_t lo = 0u, hi = active_xfb_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (active_xfb_ranges_[mid].prefix_max_end <= gva) lo = mid + 1u;
        else hi = mid;
    }
    uint64_t cov = gva;
    for (size_t i = lo; i < active_xfb_ranges_.size(); ++i) {
        const auto& ax = active_xfb_ranges_[i];
        if (ax.gva > cov) break;
        if (ax.end > cov &&
            (ax.write_draw_idx == UINT32_MAX || ax.write_draw_idx < reader_draw_idx)) {
            cov = ax.end;
            if (cov >= req_end) return true;
        }
    }
    return false;
}

void ParallelRecorder::EvictStaleXfbSsbos(uint32_t cur_frame, const uint64_t* new_va,
                                          const uint64_t* new_end, size_t new_cnt) {
    if (!any_xfb_ssbo_ || gpu_written_ssbo_indices_.empty()) return;
    uint32_t evicted = 0u;
    uint32_t remaining_xfb = 0u;
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[gidx];
        if (!e.gpu_written || !e.xfb_only || e.guest_va == 0ull || e.host_va[0] == 0ull || e.size == 0u) continue;
        // 1. Expire cold XFB-only entries neither written nor read as VBs for > 8 frames.
        bool evict = (e.last_used_frame + 8u < cur_frame) && (e.last_gpu_write_frame + 8u < cur_frame);
        // 2. Evict XFB-only entries whose tracked active XFB sub-spans have all expired or been
        //    overwritten by CPU (and are not rewritten in cur_frame), preventing dead slabs from
        //    lingering over reused CPU heap memory.
        if (!evict && e.last_gpu_write_frame < cur_frame) {
            const uint64_t e_end = e.guest_va + e.size;
            bool has_live_xfb = false;
            for (const auto& ax : active_xfb_ranges_) {
                if (ax.gva >= e_end) break;
                if (ax.end > e.guest_va) { has_live_xfb = true; break; }
            }
            if (!has_live_xfb && new_cnt > 0u) {
                for (size_t i = 0; i < new_cnt; ++i) {
                    if (new_va[i] < e_end && new_end[i] > e.guest_va) {
                        has_live_xfb = true;
                        break;
                    }
                }
            }
            if (!has_live_xfb) evict = true;
        }
        // 3. When a new XFB write overlaps an older XFB entry not written in the last 2 frames
        //    (dynamic heap freed & reused for a new mesh), evict instead of snowball-merging.
        if (!evict && e.last_gpu_write_frame + 2u < cur_frame && new_cnt > 0u) {
            const uint64_t e_end = e.guest_va + e.size;
            for (size_t i = 0; i < new_cnt; ++i) {
                if (new_va[i] < e_end && new_end[i] > e.guest_va) {
                    evict = true;
                    break;
                }
            }
        }
        if (!evict) {
            ++remaining_xfb;
            continue;
        }
        bool has_rb = false;
        for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
            for (const uint32_t rbi : pending_ssbo_readback_[sl]) {
                if (rbi == gidx) { has_rb = true; break; }
            }
            if (has_rb) break;
        }
        if (has_rb) {
            ++remaining_xfb;
            continue;
        }
        if (e.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
            if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
        }
        RetireSsboVersion(e);
        e = {};
        free_ssbo_entry_slots_.push_back(gidx);
        ++evicted;
    }
    any_xfb_ssbo_ = (remaining_xfb > 0u);
    if (evicted == 0u) return;
    size_t w = 0;
    for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
        const uint32_t gi = gpu_written_ssbo_indices_[i];
        if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
            gpu_written_ssbo_indices_[w++] = gi;
        }
    }
    gpu_written_ssbo_indices_.resize(w);
    RebuildSsboHash();
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

bool ParallelRecorder::EvictRemappedSsbos(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ranges || count == 0u || ssbo_entries_.empty()) return false;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    uint32_t evicted_ro = 0u;
    uint32_t evicted_gw = 0u;
    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ssbo_entries_.size()); ++idx) {
        auto& e = ssbo_entries_[idx];
        if (e.guest_va == 0ull || e.host_va[0] == 0ull || e.size == 0u) continue;
        const uint64_t e_lo = e.guest_va;
        const uint64_t e_sz = e.size;
        bool hit = false;
        for (size_t i = 0; i < count; ++i) {
            const auto [lo, sz] = ranges[i];
            if (sz && (e_lo >= lo ? e_lo - lo < sz : lo - e_lo < e_sz)) {
                hit = true;
                break;
            }
        }
        if (!hit) continue;
        if (e.gpu_written) {
            ++evicted_gw;
            for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                for (uint32_t& rbi : pending_ssbo_readback_[sl]) {
                    if (rbi == idx) rbi = UINT32_MAX;
                }
            }
            if (!deferred_gw_growths_.empty()) {
                deferred_gw_growths_.erase(
                    std::remove_if(deferred_gw_growths_.begin(), deferred_gw_growths_.end(),
                                   [idx](const DeferredGwGrowth& g) { return g.entry_idx == idx; }),
                    deferred_gw_growths_.end());
            }
        } else {
            ++evicted_ro;
        }
        if (e.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
            if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
        }
        RetireSsboVersion(e);
        e = {};
        free_ssbo_entry_slots_.push_back(idx);
    }
    if (evicted_ro == 0u && evicted_gw == 0u) return false;
    if (evicted_ro > 0u) {
        size_t w = 0u;
        for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                ro_ssbo_indices_[w++] = ri;
            }
        }
        ro_ssbo_indices_.resize(w);
        size_t lw = 0u;
        for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = large_ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                large_ro_ssbo_indices_[lw++] = ri;
            }
        }
        large_ro_ssbo_indices_.resize(lw);
    }
    if (evicted_gw > 0u) {
        size_t w = 0u;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        MarkGpuWrittenDirty();
    }
    RebuildSsboHash();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (evicted_ro > 0u) {
        if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    }
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    return true;
}

void ParallelRecorder::AddGwBloomPages(uint64_t first_page, uint64_t end) {
    if (all_gw_bloom_all_) return;
    for (uint64_t pg = first_page; pg < end; pg += 0x10000ull) {
        GwBloomInsert(all_gw_bloom_, pg);
        if (++all_gw_bloom_pages_ > 32768u) {
            all_gw_bloom_all_ = true;
            break;
        }
    }
}

void ParallelRecorder::InsertGwRangeIncremental(uint32_t gidx) {
    bda_gw_base_dirty_ = true;
    if (all_gw_ranges_dirty_ || gidx >= ssbo_entries_.size()) return;
    const auto& se = ssbo_entries_[gidx];
    if (!se.gpu_written || se.host_va[0] == 0 || se.size == 0) return;
    const auto begin = platform::NowNs();
    const GpuSsboRange nr{se.guest_va, se.guest_va + se.size, se.host_va[0], gidx, 0ull, se.xfb_only};
    auto it = std::lower_bound(all_gw_ranges_.begin(), all_gw_ranges_.end(), nr.gva,
                               [](const GpuSsboRange& r, uint64_t g) { return r.gva < g; });
    const size_t pos = static_cast<size_t>(it - all_gw_ranges_.begin());
    storage_timing_.shifted_bytes += (all_gw_ranges_.size() - pos) * sizeof(nr);
    all_gw_ranges_.insert(it, nr);
    all_gw_min_g_ = all_gw_ranges_.front().gva;
    uint64_t run_max = (pos > 0u) ? all_gw_ranges_[pos - 1u].prefix_max_end : 0ull;
    for (size_t i = pos; i < all_gw_ranges_.size(); ++i) {
        if (all_gw_ranges_[i].end > run_max) run_max = all_gw_ranges_[i].end;
        if (all_gw_ranges_[i].prefix_max_end == run_max && i > pos) break;
        all_gw_ranges_[i].prefix_max_end = run_max;
    }
    if (nr.end > all_gw_max_e_) all_gw_max_e_ = nr.end;
    AddGwBloomPages(nr.gva & ~0xffffull, nr.end);
    ++storage_timing_.inserts;
    storage_timing_.insert_ns += platform::NowNs() - begin;
}

void ParallelRecorder::ReplaceGwOwners(uint32_t owner, size_t removed, bool growing) {
    const bool current = !all_gw_ranges_dirty_;
    MarkGpuWrittenDirty();
    if (!current || owner >= ssbo_entries_.size() ||
        all_gw_ranges_.size() + (growing ? 0u : 1u) != gpu_written_ssbo_indices_.size() + removed) return;
    const auto& e = ssbo_entries_[owner];
    if (!e.gpu_written || !e.size || !e.guest_va || e.gw_active_size) return;
    const GpuSsboRange replacement{e.guest_va, e.guest_va + e.size, e.host_va[0], owner, 0, e.xfb_only};
    if (!StorageSpan::ReplaceOwners(all_gw_ranges_, replacement, removed, growing, [&](uint32_t index) {
            return index < ssbo_entries_.size() && !ssbo_entries_[index].guest_va;
        })) return;
    all_gw_min_g_ = all_gw_ranges_.front().gva;
    all_gw_max_e_ = all_gw_ranges_.back().prefix_max_end;
    AddGwBloomPages(replacement.gva & ~0xffffull, replacement.end);
    // Only the sorted coverage index is current. Preserve every other
    // invalidation, including address tables and active writer ranges.
    all_gw_ranges_dirty_ = false;
}

void ParallelRecorder::RefreshAllGwRanges() {
    if (!all_gw_ranges_dirty_) return;
    const auto begin = platform::NowNs();
    all_gw_ranges_.clear();
    all_gw_ranges_.reserve(gpu_written_ssbo_indices_.size());
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx >= ssbo_entries_.size()) continue;
        const auto& se = ssbo_entries_[gidx];
        if (se.gpu_written && se.host_va[0] != 0 && se.size > 0) {
            const uint32_t eff_sz = (se.gw_active_size > 0u && se.gw_active_size < se.size) ? se.gw_active_size : se.size;
            all_gw_ranges_.push_back({se.guest_va, se.guest_va + eff_sz, se.host_va[0], gidx, 0ull, se.xfb_only});
        }
    }
    std::sort(all_gw_ranges_.begin(), all_gw_ranges_.end(),
              [](const GpuSsboRange& a, const GpuSsboRange& b) { return a.gva < b.gva; });
    all_gw_min_g_ = all_gw_ranges_.empty() ? 0ull : all_gw_ranges_.front().gva;
    all_gw_max_e_ = 0ull;
    std::memset(all_gw_bloom_, 0, sizeof(all_gw_bloom_));
    all_gw_bloom_all_ = false;
    all_gw_bloom_pages_ = 0u;
    for (auto& r : all_gw_ranges_) {
        if (r.end > all_gw_max_e_) all_gw_max_e_ = r.end;
        r.prefix_max_end = all_gw_max_e_;
        AddGwBloomPages(r.gva & ~0xffffull, r.end);
    }
    all_gw_ranges_dirty_ = false;
    ++storage_timing_.rebuilds;
    storage_timing_.rebuild_ns += platform::NowNs() - begin;
}

void ParallelRecorder::AddRoBloomPages(uint64_t first_page, uint64_t end) {
    if (all_ro_bloom_all_) return;
    for (uint64_t pg = first_page; pg < end; pg += 0x10000ull) {
        if (++all_ro_bloom_pages_ > 8192u) {
            all_ro_bloom_all_ = true;
            break;
        }
        GwBloomInsert(all_ro_bloom_, pg);
    }
}

void ParallelRecorder::RefreshAllRoRanges() {
    if (!all_ro_ranges_dirty_) return;
    all_ro_ranges_.clear();
    all_ro_ranges_.reserve(ro_ssbo_indices_.size());
    const uint64_t pool_base = ssbo_pool_.GpuBase();
    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ssbo_entries_.size()); ++idx) {
        const auto& se = ssbo_entries_[idx];
        if (!se.gpu_written && se.size > 0u && se.host_va[0] >= pool_base) {
            all_ro_ranges_.push_back({se.guest_va, se.guest_va + se.size, se.host_va[0], idx, 0ull, false});
        }
    }
    std::sort(all_ro_ranges_.begin(), all_ro_ranges_.end(),
              [](const GpuSsboRange& a, const GpuSsboRange& b) { return a.gva < b.gva; });
    all_ro_min_g_ = all_ro_ranges_.empty() ? 0ull : all_ro_ranges_.front().gva;
    all_ro_max_e_ = 0ull;
    std::memset(all_ro_bloom_, 0, sizeof(all_ro_bloom_));
    all_ro_bloom_all_ = false;
    all_ro_bloom_pages_ = 0u;
    for (auto& r : all_ro_ranges_) {
        if (r.end > all_ro_max_e_) all_ro_max_e_ = r.end;
        r.prefix_max_end = all_ro_max_e_;
        AddRoBloomPages(r.gva & ~0xffffull, r.end);
    }
    all_ro_ranges_dirty_ = false;
}

void ParallelRecorder::EnqueueDeferredGpuOnlyReadbacks(uint32_t slot) {
    if (slot >= kFramesInFlight || gpu_written_ssbo_indices_.empty()) return;
    auto& rb_list = pending_ssbo_readback_[slot];
    bool added = false;
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[gidx];
        if (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) == 0u) continue;
        __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
        e.rb_from_deferred = 1u;
        if (!e.gpu_written || e.host_va[0] == 0ull || e.cpu_no_access) continue;
        bool present = false;
        for (const uint32_t ex : rb_list) {
            if (ex == gidx) { present = true; break; }
        }
        if (!present) {
            e.QueueDeferredMap(slot);
            rb_list.push_back(gidx);
            added = true;
        }
    }
    if (added) {
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
    }
}

void ParallelRecorder::MarkComputeTexAliasRange(uint64_t gva, uint64_t sz,
                                                const uint8_t* fastmem_base,
                                                uint64_t (*translate_va)(uint64_t, void*),
                                                void* user) {
    if (gpu_written_ssbo_indices_.empty() || gva < 0x100000ull || sz == 0ull) return;
    RefreshAllGwRanges();
    if (!OverlapsAllGwRanges(gva, sz)) return;
    const uint64_t end = gva + sz;
    size_t lo = 0, hi = all_gw_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (all_gw_ranges_[mid].end <= gva) lo = mid + 1u;
        else hi = mid;
    }
    bool need_flush_deferred = false;
    const uint32_t prev_s = (cur_slot_ ^ 1u) & 1u;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    for (size_t i = lo; i < all_gw_ranges_.size(); ++i) {
        const auto& r = all_gw_ranges_[i];
        if (r.gva >= end) break;
        if (r.entry_idx < ssbo_entries_.size()) {
            auto& e = ssbo_entries_[r.entry_idx];
            if (!e.gpu_written || e.host_va[0] == 0ull || e.size == 0u) continue;
            const uint64_t ov_lo_va = (gva > e.guest_va) ? gva : e.guest_va;
            const uint64_t e_end = e.guest_va + e.size;
            const uint64_t ov_hi_va = (end < e_end) ? end : e_end;
            if (ov_hi_va <= ov_lo_va) continue;
            const uint32_t ov_lo = static_cast<uint32_t>(ov_lo_va - e.guest_va);
            const uint32_t ov_hi = static_cast<uint32_t>(ov_hi_va - e.guest_va);
            if (!e.tex_alias_sync || (e.tex_alias_last_frame != 0u && cur_frame > e.tex_alias_last_frame + 1u)) {
                e.tex_alias_lo_off = ov_lo;
                e.tex_alias_hi_off = ov_hi;
            } else {
                if (ov_lo < e.tex_alias_lo_off) e.tex_alias_lo_off = ov_lo;
                if (ov_hi > e.tex_alias_hi_off) e.tex_alias_hi_off = ov_hi;
            }
            e.tex_alias_sync = true;
            e.tex_alias_last_frame = cur_frame;
            e.cpu_no_access = false;
            if (!e.UsesLargeShadow() && e.size <= 65536u) {
                e.cpu_read_tier |= SsboReadWatcher::kTierPrevFrame;
            }
            if (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u) {
                __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(0u), __ATOMIC_RELAXED);
                e.rb_from_deferred = 1u;
                bool present = false;
                for (const uint32_t ex : pending_ssbo_readback_[prev_s]) {
                    if (ex == r.entry_idx) { present = true; break; }
                }
                if (!present) {
                    e.QueueDeferredMap(prev_s);
                    pending_ssbo_readback_[prev_s].push_back(r.entry_idx);
                    ssbo_hash_meta_[prev_s].clear();
                    ssbo_hash_job_count_[prev_s] = 0u;
                }
                pending_ssbo_has_prev_frame_read_[prev_s] = true;
                need_flush_deferred = true;
            }
        }
    }
    if (need_flush_deferred && fastmem_base != nullptr && translate_va != nullptr) {
        CompleteSlotFence(prev_s);
        DrainCompletedSsboReadbacksForSlot(prev_s, fastmem_base, translate_va, user,
                                           nullptr, false, 0.0, 0ull,
                                           /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                           /*priority_only=*/true, /*allow_parallel=*/false);
    }
}

void ParallelRecorder::RefreshGpuWrittenRanges() {
    const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const bool reactivated = gw_small_reactivated_.exchange(false, std::memory_order_relaxed);
    if (!gpu_written_dirty_ && !reactivated &&
        (gpu_written_frame_ == cf || cf <= gpu_written_valid_until_)) {
        gpu_written_frame_ = cf;
        return;
    }
    RefreshAllGwRanges();
    const auto begin = platform::NowNs();
    gpu_written_ranges_.clear();
    gpu_written_ranges_.reserve(all_gw_ranges_.size());
    uint32_t min_valid_until = UINT32_MAX;
    for (const auto& r : all_gw_ranges_) {
        auto& se = ssbo_entries_[r.entry_idx];
        const bool keep = (se.size >= 4096u) || (se.last_used_frame + 16u >= cf);
        se.in_gw_range = keep;
        if (keep) {
            gpu_written_ranges_.push_back(r);
            if (se.size < 4096u) {
                const uint32_t exp_frame = (se.last_used_frame <= UINT32_MAX - 16u)
                                               ? (se.last_used_frame + 16u)
                                               : UINT32_MAX;
                if (exp_frame < min_valid_until) min_valid_until = exp_frame;
            }
        }
    }
    gpu_written_min_g_ = gpu_written_ranges_.empty() ? 0ull : gpu_written_ranges_.front().gva;
    gpu_written_max_e_ = 0ull;
    std::memset(gpu_written_bloom_, 0, sizeof(gpu_written_bloom_));
    gpu_written_bloom_all_ = false;
    uint32_t bloom_pages = 0;
    bool has_ovl = false;
    for (size_t i = 0; i < gpu_written_ranges_.size(); ++i) {
        auto& r = gpu_written_ranges_[i];
        if (i > 0u && r.gva < gpu_written_max_e_) has_ovl = true;
        if (r.end > gpu_written_max_e_) gpu_written_max_e_ = r.end;
        r.prefix_max_end = gpu_written_max_e_;
        if (!gpu_written_bloom_all_) {
            for (uint64_t pg = r.gva & ~0xFFFFull; pg < r.end; pg += 0x10000ull) {
                GwBloomInsert(gpu_written_bloom_, pg);
                if (++bloom_pages > 32768u) {
                    gpu_written_bloom_all_ = true;
                    break;
                }
            }
        }
    }
    gpu_written_has_overlaps_ = has_ovl;
    gpu_written_disjoint_.clear();
    gpu_written_overlap_ranges_.clear();
    if (has_ovl) {
        gpu_written_disjoint_.reserve(gpu_written_ranges_.size());
        uint64_t min_next_gva = UINT64_MAX;
        for (size_t i = gpu_written_ranges_.size(); i > 0u; --i) {
            const auto& r = gpu_written_ranges_[i - 1u];
            if (r.end > min_next_gva) {
                gpu_written_overlap_ranges_.push_back(r);
            } else {
                gpu_written_disjoint_.push_back(r);
                min_next_gva = r.gva;
            }
        }
        std::reverse(gpu_written_disjoint_.begin(), gpu_written_disjoint_.end());
        std::reverse(gpu_written_overlap_ranges_.begin(), gpu_written_overlap_ranges_.end());
        uint64_t ovl_max_e = 0ull;
        for (auto& r : gpu_written_overlap_ranges_) {
            if (r.end > ovl_max_e) ovl_max_e = r.end;
            r.prefix_max_end = ovl_max_e;
        }
    }
    gpu_written_frame_ = cf;
    gpu_written_valid_until_ = min_valid_until;
    gpu_written_dirty_ = false;
    ++gpu_written_ranges_gen_;
    storage_timing_.active_ns += platform::NowNs() - begin;
}

void ParallelRecorder::ResetSsboPoolSafe(const uint8_t* fastmem_base,
                                         uint64_t (*translate_va)(uint64_t, void*), void* user) {
    if (!ctx_ || !ctx_->device) return;
    FlushPendingPresents();
    ctx_->LockQueue();
    ctx_->WaitDevice();
    ctx_->UnlockQueue();
    // Drain completed GPU->CPU readbacks from BOTH in-flight slots in chronological order BEFORE
    // wiping ssbo_pool_, and clear pending_ssbo_readback_ so pre-reset indices never alias.
    const uint32_t prev_slot = (cur_slot_ ^ 1u) & 1u;
    const uint32_t active_slot = cur_slot_ & 1u;
    DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    flush_deferred_gpu_only_ = true;
    EnqueueDeferredGpuOnlyReadbacks(active_slot);
    DrainCompletedSsboReadbacksForSlot(active_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        pending_ssbo_has_cpu_visible_[f] = false;
        pending_ssbo_has_prev_frame_read_[f] = false;
        pending_ssbo_has_dma_rb_[f] = false;
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
    }
    ClearStagedSsboDeltas();
    ResetGwWrittenTracking();
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    ssbo_pool_.Reset();
    ssbo_alloc_.Reset();
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    ssbo_entries_.clear();
    mem_versions_.Reset();
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();
    gpu_written_ranges_.clear();
    gpu_written_disjoint_.clear();
    gpu_written_overlap_ranges_.clear();
    gpu_written_has_overlaps_ = false;
    pending_cpu_ssbo_patches_.clear();
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    ++ssbo_pool_reset_count_;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

void ParallelRecorder::PurgeSsboPoolForSceneTransition(const uint8_t* fastmem_base,
                                                       uint64_t (*translate_va)(uint64_t, void*), void* user) {
    if (!ctx_ || !ctx_->device) return;
    FlushPendingPresents();
    ctx_->LockQueue();
    ctx_->WaitDevice();
    ctx_->UnlockQueue();
    const uint32_t prev_slot = (cur_slot_ ^ 1u) & 1u;
    const uint32_t active_slot = cur_slot_ & 1u;
    DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    flush_deferred_gpu_only_ = true;
    EnqueueDeferredGpuOnlyReadbacks(active_slot);
    DrainCompletedSsboReadbacksForSlot(active_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        pending_ssbo_has_cpu_visible_[f] = false;
        pending_ssbo_has_prev_frame_read_[f] = false;
        pending_ssbo_has_dma_rb_[f] = false;
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
    }
    ClearStagedSsboDeltas();
    ResetGwWrittenTracking();
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    pending_cpu_ssbo_patches_.clear();
    ssbo_relocs_.clear();
    for (const auto& r : retired_ssbo_slices_) {
        FreeSsboSlice(r.off, r.size);
    }
    retired_ssbo_slices_.clear();

    uint32_t freed_ro = 0u;
    uint32_t freed_gw = 0u;
    uint32_t kept_gw = 0u;
    uint64_t freed_bytes = 0ull;
    uint64_t kept_bytes = 0ull;
    free_ssbo_entry_slots_.clear();
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();

    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ssbo_entries_.size()); ++idx) {
        auto& e = ssbo_entries_[idx];
        if (e.guest_va == 0 || e.host_va[0] == 0) {
            e = {};
            free_ssbo_entry_slots_.push_back(idx);
            continue;
        }
        bool keep = false;
        if (e.gpu_written && translate_va != nullptr) {
            // Preserve GPU-written SSBOs whose guest VA is still mapped across the scene transition
            // (e.g., persistent GPU-generated terrain/mesh/LUT buffers whose GPU-only pages have no
            // CPU shadow copy); free unmapped old-map GW SSBOs and 100% of RO SSBOs.
            const uint64_t cva = translate_va(e.guest_va, user);
            if (cva >= 0x100000ull && cva < 0x4000000000ull) {
                keep = true;
            }
        }
        if (keep) {
            gpu_written_ssbo_indices_.push_back(idx);
            ++kept_gw;
            kept_bytes += e.pool_sz;
            if (e.host_va[1] != 0) kept_bytes += e.pool_sz;
        } else {
            const bool was_gw = e.gpu_written;
            if (e.pool_sz > 0u) {
                FreeSsboSlice(e.host_off[0], e.pool_sz);
                freed_bytes += e.pool_sz;
                if (e.host_va[1] != 0) {
                    FreeSsboSlice(e.host_off[1], e.pool_sz);
                    freed_bytes += e.pool_sz;
                }
            }
            RetireSsboVersion(e);
            e = {};
            free_ssbo_entry_slots_.push_back(idx);
            if (was_gw) ++freed_gw;
            else ++freed_ro;
        }
    }
    if (kept_gw == 0u) {
        ssbo_pool_.Reset();
        ssbo_alloc_.Reset();
        free_ssbo_entry_slots_.clear();
        ssbo_entries_.clear();
    mem_versions_.Reset();
        gpu_written_ranges_.clear();
        gpu_written_disjoint_.clear();
        gpu_written_overlap_ranges_.clear();
        gpu_written_has_overlaps_ = false;
        ssbo_hash_.assign(kSsboCacheBuckets, -1);
    } else {
        RebuildSsboHash();
        auto can_reclaim_ssbo = [](size_t off, size_t sz, void* u) -> bool {
            return static_cast<const FreeListAllocator*>(u)->IsRangeCompletelyFree(off, sz);
        };
        (void)ssbo_pool_.TrimIdleChunks(UINT64_MAX, 0ull, 0u, can_reclaim_ssbo, &ssbo_alloc_);
    }
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    ++ssbo_pool_reset_count_;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    platform::Log("ssbo_pool: scene-transition purge freed %u RO + %u unmapped GW (%.1f MiB), kept %u mapped GW (%.1f MiB, committed=%zu MiB)",
                  freed_ro, freed_gw, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                  kept_gw, static_cast<double>(kept_bytes) / (1024.0 * 1024.0),
                  ssbo_pool_.CommittedBytes() >> 20);
}

} // namespace mariachii::gpu
