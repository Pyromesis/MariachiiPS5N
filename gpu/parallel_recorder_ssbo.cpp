// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/mframe.h"
#include "gpu/binding_source.h"
#include "gpu/geometry_plan.h"
#include "gpu/storage_span.h"
#include "gpu/word_diff.h"
#include "kernel/sync_trace.h"
#include "platform/ps5/log.h"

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
    std::vector<RestoreRange> ranges;
    for (const auto& b : frame.ssbo_patches) {
        if (b.flags & kStorageCpuPatch) continue;
        if (!b.gpu_va || b.data.empty() ||
            (b.flags & ~(kStorageWritten | kStorageProbed | kStorageCpuNoAccess)) ||
            b.data.size() > ssbo_pool_.Capacity() || (b.info.offset & 255u) ||
            ssbo_entries_.size() + 1 >= kSsboCacheBuckets) {
            platform::Log("ssbo_pool: RestoreStorage invalid patch gva=0x%llx sz=%zu off=0x%llx flags=0x%x cap=%zu entries=%zu",
                          static_cast<unsigned long long>(b.gpu_va), b.data.size(),
                          static_cast<unsigned long long>(b.info.offset), b.flags,
                          ssbo_pool_.Capacity(), ssbo_entries_.size());
            return false;
        }
        const size_t bytes = (b.data.size() + 255u) & ~size_t{255};
        const size_t off = b.info.offset;
        if (off > ssbo_pool_.Capacity() - bytes) {
            platform::Log("ssbo_pool: RestoreStorage offset out of range gva=0x%llx off=%zu bytes=%zu cap=%zu",
                          static_cast<unsigned long long>(b.gpu_va), off, bytes, ssbo_pool_.Capacity());
            return false;
        }
        if (!ssbo_alloc_.ReserveAt(off, bytes)) {
            platform::Log("ssbo_pool: RestoreStorage ReserveAt failed gva=0x%llx off=%zu bytes=%zu",
                          static_cast<unsigned long long>(b.gpu_va), off, bytes);
            return false;
        }
        if (!ssbo_pool_.EnsureRangeCommitted(off, bytes)) {
            platform::Log("ssbo_pool: RestoreStorage EnsureRangeCommitted failed gva=0x%llx off=%zu bytes=%zu",
                          static_cast<unsigned long long>(b.gpu_va), off, bytes);
            return false;
        }
        uint8_t* ptr = ssbo_pool_.MappedBase() + off;
        std::memcpy(ptr, b.data.data(), b.data.size());
        if (MframeChecksum(ptr, b.data.size()) != b.info.checksum) {
            platform::Log("ssbo_pool: RestoreStorage checksum mismatch gva=0x%llx off=%zu sz=%zu",
                          static_cast<unsigned long long>(b.gpu_va), off, b.data.size());
            return false;
        }
        std::memset(ptr + b.data.size(), 0, bytes - b.data.size());
        ssbo_pool_.FlushCpuRangeNoFence(off, bytes);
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
        std::memcpy(ssbo_pool_.MappedBase() + p.info.offset, p.data.data(), 4);
        ssbo_pool_.FlushCpuRangeNoFence(p.info.offset, 4u);
        auto& entry = ssbo_entries_[ref.entry_idx];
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
            e.cpu_no_access != bool(p.flags & kStorageCpuNoAccess) || e.size > e.pool_sz) continue;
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
            e.size > cap - e.host_off[0] || e.size > e.pool_sz || !e.host_va[0] ||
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
        for (const auto& e : ssbo_entries_) ssbo_alloc_.Free(e.host_off[0], e.pool_sz);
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
        const size_t bytes = (static_cast<size_t>(hdr.size) + 255u) & ~size_t{255};
        size_t off = SIZE_MAX;
        if (bytes > ssbo_pool_.Capacity() || !ssbo_alloc_.Alloc(bytes, 256u, &off) || off == SIZE_MAX) {
            platform::Log("gpu_rec: streamed SSBO alloc failed va=0x%llx sz=%u",
                          static_cast<unsigned long long>(hdr.guest_va), hdr.size);
            return abort_restore();
        }
        auto& e = ssbo_entries_.emplace_back();
        e.host_off[0] = off;
        e.pool_sz = static_cast<uint32_t>(bytes);
        if (off > ssbo_pool_.Capacity() - bytes || !ssbo_pool_.EnsureRangeCommitted(off, bytes))
            return abort_restore();
        uint8_t* ptr = ssbo_pool_.MappedBase() + off;
        if (!read_bytes(user, ptr, hdr.size)) return abort_restore();
        if (bytes > hdr.size) {
            std::memset(ptr + hdr.size, 0, bytes - hdr.size);
        }
        ssbo_pool_.FlushCpuRangeNoFence(off, bytes);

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

void ParallelRecorder::SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                                           uint64_t (*translate_va)(uint64_t, void*), void* user,
                                           TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    if (e.cpu_no_access) {
        e.last_presync_frame = cur_frame;
        return;
    }
    const uint8_t* pool_entry_base = ssbo_pool_.MappedBase() + e.host_off[0];
    const bool is_large = e.UsesLargeShadow();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const bool use_dp = HasDirtyPageTracking() && (e.last_presync_frame != 0u) &&
                        (e.last_presync_frame + dp_win >= cur_frame);
    const bool can_gpu_patch = (ctx_->CmdUpdateBuffer != nullptr);
    uint32_t* host_w = reinterpret_cast<uint32_t*>(ssbo_pool_.MappedBase() + e.host_off[0]);

    if (is_large) {
        const bool mark_gw0 = (e.last_gpu_write_frame != 0u) &&
                              (!e.large_shadow || !e.large_shadow->HasInitPageHash(0u));
        e.EnsureLargeShadowPage(0u, pool_entry_base, nullptr, cur_frame, mark_gw0);
        if (!e.large_shadow) return;
        const bool pending_init_only = (e.last_presync_frame == cur_frame);
        if (pending_init_only && !e.large_shadow->has_pending_init_sync) return;
        const uint32_t total_words = e.size / 4u;
        const bool has_dp_loc = HasDirtyPageTracking();
        auto read_span_sync = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
            if (translate_span != nullptr) return translate_span(g, out_c, user);
            *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
            return translate_va(g, user);
        };
        auto emit_large_patch = [&](LargeSsboPageShadow* pg, uint32_t lw, uint32_t wi, uint32_t val) {
            if (can_gpu_patch) {
                pending_cpu_ssbo_patches_.Add(
                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, val, eidx, wi});
            } else {
                host_w[wi] = val;
                if (pg != nullptr) {
                    pg->gpu_words[lw] = val;
                    pg->block_hash.valid = false;
                }
            }
        };
        auto sync_large_page_bytes = [&](LargeSsboPageShadow* pg, uint32_t page_idx, const uint8_t* page_bytes,
                                         bool pg_created) {
            const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
            const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
            const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
            const bool guard_untracked_gpu =
                (pg_created || (pg != nullptr && pg->created_frame == cur_frame)) &&
                (e.last_gpu_write_frame != 0u) &&
                (e.last_gpu_write_frame + 4u >= cur_frame);
            if (!pg) {
                const uint32_t* epw = reinterpret_cast<const uint32_t*>(pool_entry_base) + page_base_w;
                for (uint32_t j = 0u; j < page_wc; ++j) {
                    uint32_t gv = 0u;
                    std::memcpy(&gv, page_bytes + static_cast<size_t>(j) * 4u, 4);
                    const uint32_t pv = epw[j];
                    if (gv != pv && (gv != 0u || !guard_untracked_gpu)) {
                        emit_large_patch(nullptr, j, page_base_w + j, gv);
                    }
                }
                return;
            }
            const uint32_t wc = pg->word_count;
            if (std::memcmp(page_bytes, pg->shadow_words, static_cast<size_t>(wc) * 4u) == 0) return;
            for (uint32_t lw = 0u; lw < wc; ++lw) {
                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0u;
                std::memcpy(&gv, page_bytes + static_cast<size_t>(lw) * 4u, 4);
                const uint32_t pv = pg->shadow_words[lw];
                if (gv == pv) continue;
                if (guard_untracked_gpu && pv != 0u && gv == 0u) {
                    uint64_t cg = 0ull;
                    const uint64_t caddr = read_span_sync(e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull, &cg);
                    const bool cpu_cur = has_dp_loc && caddr >= 0x100000ull && caddr < 0x4000000000ull &&
                                         IsCpuDirtyPageCurFrame(caddr);
                    if (!cpu_cur) {
                        pg->shadow_words[lw] = gv;
                        pg->gpu_words[lw] = pv;
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                        continue;
                    }
                }
                pg->shadow_words[lw] = gv;
                if (gv != 0u) {
                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                        (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                } else {
                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                }
                emit_large_patch(pg, lw, page_base_w + lw, gv);
            }
        };
        if (e.large_shadow->has_pending_init_sync) {
            alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
            for (const auto& pg_ptr : e.large_shadow->pages) {
                LargeSsboPageShadow* pg = pg_ptr.get();
                if (!pg || !pg->needs_init_sync || pg->word_count == 0u) continue;
                (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, pg->page_idx, fastmem_base,
                                                 read_span_sync, page_tmp);
                sync_large_page_bytes(pg, pg->page_idx, page_tmp, false);
                pg->needs_init_sync = false;
            }
            e.large_shadow->has_pending_init_sync = false;
            if (pending_init_only) return;
        }
        if (use_dp) {
            uint32_t last_clean_page = UINT32_MAX;
            uint32_t w = 0;
            while (w < total_words) {
                const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva, &contig, user);
                } else {
                    cpu = translate_va(gva, user);
                    contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                if (!IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                uint32_t k = 0;
                while (k < run_w) {
                    const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                    const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    uint32_t pg_w = pg_rem_b >> 2;
                    if (pg_w == 0u) pg_w = 1u;
                    if (pg_w > run_w - k) pg_w = run_w - k;
                    const bool cpu_touched =
                        IsCpuDirtyPage(caddr) || (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull));
                    if (!cpu_touched) {
                        const uint32_t dp_rem_w =
                            (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                        const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                        k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                        continue;
                    }
                    const uint32_t wi_base = w + k;
                    const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                    const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                    const uint32_t lrem = kLargeSsboPageWords - lw0;
                    const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                    if (page_idx == last_clean_page) {
                        k += chunk_w;
                        continue;
                    }
                    const uint32_t cur_f_guard = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                    bool pg_created = false;
                    LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                    bool has_init_hash = false;
                    uint64_t cur_page_hash = 0ull;
                    if (!pg && e.large_shadow->HasInitPageHash(page_idx)) {
                        has_init_hash = true;
                        cur_page_hash = HashGuestLargeSsboPageImpl(
                            e.guest_va, e.size, page_idx, fastmem_base, read_span_sync, nullptr);
                        if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                            last_clean_page = page_idx;
                            k += chunk_w;
                            continue;
                        }
                    }
                    if (!pg) {
                        pg = e.large_shadow->EnsurePage(page_idx, total_words, pool_entry_base,
                                                        &pg_created, cur_f_guard);
                    }
                    const bool cpu_touched_cur =
                        IsCpuDirtyPageCurFrame(caddr) || (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull));
                    const uint8_t* pptr = fastmem_base + caddr;
                    if (!pg) {
                        // kMaxLargeShadowPages cap hit: still propagate verified CPU writes into ssbo_pool_
                        // so writes past 16 MiB of dirty shadow pages are never silently dropped.
                        const uint32_t* epw = reinterpret_cast<const uint32_t*>(pool_entry_base) + wi_base;
                        for (uint32_t j = 0; j < chunk_w; ++j) {
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            const uint32_t pv = epw[j];
                            if (gv != pv && (gv != 0u || cpu_touched_cur)) {
                                const uint32_t wi = wi_base + j;
                                if (ctx_->CmdUpdateBuffer != nullptr) {
                                    pending_cpu_ssbo_patches_.Add(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                                } else {
                                    const size_t poff = e.host_off[0] + static_cast<size_t>(wi) * 4u;
                                    std::memcpy(ssbo_pool_.MappedBase() + poff, &gv, 4);
                                    ssbo_pool_.FlushCpuRange(poff, 4u);
                                }
                            }
                        }
                        const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                        const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                        const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                        if (has_init_hash && lw0 + chunk_w >= page_wc) {
                            e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                        }
                        if (page_idx < e.large_shadow->page_gpu_hashes.size()) {
                            e.large_shadow->page_gpu_hashes[page_idx].valid = false;
                        }
                        k += chunk_w;
                        continue;
                    }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == cur_f_guard) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= cur_f_guard);
                            for (uint32_t j = 0; j < chunk_w; ++j) {
                                const uint32_t lw = lw0 + j;
                                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t wi = wi_base + j;
                                if (gv != pg->shadow_words[lw]) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                        continue;
                                    }
                                    pg->shadow_words[lw] = gv;
                                    if (gv != 0u) {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                    } else {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    }
                                    emit_large_patch(pg, lw, wi, gv);
                                } else if (cpu_touched_cur && gv == 0u &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != 0u) {
                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    emit_large_patch(pg, lw, wi, 0u);
                                }
                            }
                    k += chunk_w;
                }
                w += run_w;
            }
        } else {
            for (const auto& pg_ptr : e.large_shadow->pages) {
                LargeSsboPageShadow* pg = pg_ptr.get();
                if (!pg || pg->word_count == 0u) continue;
                pg->needs_init_sync = false;
                const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                uint32_t lw = 0;
                while (lw < pg->word_count) {
                    const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                    uint64_t contig = 0;
                    uint64_t cpu = 0;
                    if (translate_span != nullptr) {
                        cpu = translate_span(gva, &contig, user);
                    } else {
                        cpu = translate_va(gva, user);
                        contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                    }
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                        const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                        lw += (skip_w > 0u) ? skip_w : 1u;
                        continue;
                    }
                    const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                    const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                    const uint8_t* pptr = fastmem_base + cpu;
                    const bool guard_untracked_gpu =
                        (pg->created_frame == cur_frame) &&
                        (e.last_gpu_write_frame != 0u) &&
                        (e.last_gpu_write_frame + 4u >= cur_frame);
                    if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                        for (uint32_t j = 0; j < run_w; ++j) {
                            const uint32_t cur_lw = lw + j;
                            if ((pg->shadow_flags[cur_lw] & kSsboWordForceDmaReadback) != 0u) continue;
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            const uint32_t pv = pg->shadow_words[cur_lw];
                            if (gv != pv) {
                                if ((guard_untracked_gpu ||
                                     (pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u) &&
                                    pv != 0u && gv == 0u && !has_dp_loc) {
                                    pg->shadow_words[cur_lw] = 0u;
                                    pg->gpu_words[cur_lw] = pv;
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                        ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    continue;
                                }
                                pg->shadow_words[cur_lw] = gv;
                                if (gv != 0u) {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                } else {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                }
                                emit_large_patch(pg, cur_lw, page_base_w + cur_lw, gv);
                            }
                        }
                    }
                    lw += run_w;
                }
            }
            if (!e.large_shadow->init_page_hashes.empty()) {
                const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                size_t pcur = 0u;
                for (uint32_t p = 0u; p < num_pages; ++p) {
                    while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                        ++pcur;
                    }
                    if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                        ++pcur;
                        continue;
                    }
                    if (!e.large_shadow->HasInitPageHash(p)) continue;
                    const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                        e.guest_va, e.size, p, fastmem_base, read_span_sync, page_tmp);
                    if (cur_h == e.large_shadow->init_page_hashes[p]) continue;
                    bool pg_created = false;
                    LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(
                        p, total_words, pool_entry_base, &pg_created, cur_frame);
                    sync_large_page_bytes(pg, p, page_tmp, pg_created);
                    if (!pg) {
                        e.large_shadow->init_page_hashes[p] = cur_h;
                        if (p < e.large_shadow->page_gpu_hashes.size()) {
                            e.large_shadow->page_gpu_hashes[p].valid = false;
                        }
                    }
                }
            }
            e.large_shadow->has_pending_init_sync = false;
        }
        e.last_presync_frame = cur_frame;
        return;
    }

    const uint32_t shad_bytes = e.size;
    if (e.shadow_words.empty()) {
        const uint32_t nw = shad_bytes / 4u;
        e.shadow_words.resize(nw);
        std::memcpy(e.shadow_words.data(), pool_entry_base, nw * 4u);
        e.gpu_words = e.shadow_words;
        e.shadow_flags.assign(nw, 0u);
    } else if (e.gpu_words.size() != e.shadow_words.size()) {
        e.gpu_words = e.shadow_words;
    }
    if (e.last_presync_frame == cur_frame) return;
    const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
    if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
    uint32_t* shad_w = e.shadow_words.data();
    uint8_t* flags_w = e.shadow_flags.data();
    auto emit_patch = [&](uint32_t word_idx, uint32_t val) {
        if (can_gpu_patch) {
            pending_cpu_ssbo_patches_.Add(
                {e.host_off[0] + static_cast<size_t>(word_idx) * 4u, val, eidx, word_idx});
        } else {
            host_w[word_idx] = val;
            if (word_idx < e.gpu_words.size()) {
                e.gpu_words[word_idx] = val;
                e.InvalidateBlockHash(word_idx);
            }
        }
    };

    uint32_t w = 0;
    while (w < nwords) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (nwords - w < avail_w) ? (nwords - w) : avail_w;
        if (use_dp && !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        uint32_t k = 0;
        uint32_t forced_deferred_pg16_s = UINT32_MAX;
        while (k < run_w) {
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
            uint32_t pg_w = pg_rem_b >> 2;
            if (pg_w == 0u) pg_w = 1u;
            if (pg_w > run_w - k) pg_w = run_w - k;
            const bool cpu_touched = HasDirtyPageTracking() &&
                (IsCpuDirtyPage(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull)));
            const bool cpu_touched_cur = HasDirtyPageTracking() &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull)));
            if (use_dp && !cpu_touched) {
                const uint32_t dp_rem_w = (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                continue;
            }
            const uint8_t* pptr = fastmem_base + caddr;
            e.EnsureCpuDirtyPageFrame16k();
            const uint32_t pg16_s = (w + k) >> 12u;
            const bool entry_deferred_s = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
            const bool was_deferred_s =
                entry_deferred_s &&
                (pg16_s == forced_deferred_pg16_s || !e.IsPage16kRecentlyCpuDirty(pg16_s, cur_frame));
            if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                k += pg_w;
                continue;
            }
            if (was_deferred_s && cpu_touched) {
                forced_deferred_pg16_s = pg16_s;
                e.MarkPage16kCpuDirtyAtomic(pg16_s, cur_frame);
                __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
            }
            bool deferred_page_reused_s = false;
            if (entry_deferred_s && cpu_touched_cur && e.last_gpu_write_frame + 1u < cur_frame &&
                host_w != nullptr && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) != 0) {
                uint32_t page_diffs = 0u;
                for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                    uint32_t cgv = 0u;
                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                    if (cgv != shad_w[w + k + cj] && ++page_diffs >= 4u) break;
                }
                if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                    ssbo_pool_.InvalidateCpuRange(e.host_off[0] + static_cast<size_t>(w + k) * 4u,
                                                  static_cast<size_t>(pg_w) * 4u);
#endif
                    uint32_t cpu_gpu_col = 0u;
                    for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                        const uint32_t cwi = w + k + cj;
                        uint32_t cgv = 0u;
                        std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                        if (cgv != shad_w[cwi] && host_w[cwi] != e.gpu_words[cwi] && cgv != host_w[cwi]) {
                            if (++cpu_gpu_col >= 4u) {
                                deferred_page_reused_s = true;
                                break;
                            }
                        }
                    }
                }
            }
            for (uint32_t j = 0; j < pg_w; ++j) {
                const uint32_t wi = w + k + j;
                if ((flags_w[wi] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                const bool def_cpu_reset =
                    cpu_touched_cur && gv == 0u &&
                    ((was_deferred_s && (flags_w[wi] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                     (deferred_page_reused_s && host_w != nullptr && host_w[wi] != 0u));
                const bool guard_untracked_gpu_c =
                    (!HasDirtyPageTracking()) && (e.last_gpu_write_frame != 0u) &&
                    (e.last_gpu_write_frame + 4u >= cur_frame);
                if (gv != shad_w[wi] || def_cpu_reset) {
                    const uint32_t pv = shad_w[wi];
                    if (!was_deferred_s && !deferred_page_reused_s && guard_untracked_gpu_c && pv != 0u && gv == 0u && !cpu_touched_cur) {
                        shad_w[wi] = 0u;
                        e.gpu_words[wi] = pv;
                        flags_w[wi] = static_cast<uint8_t>(
                            (flags_w[wi] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                    } else {
                        shad_w[wi] = gv;
                        const uint8_t def_bit = deferred_page_reused_s ? kSsboWordDeferredReuse :
                            (entry_deferred_s ? kSsboWordDeferredCpuWrote : 0u);
                        if (gv != 0u) {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote | def_bit) & ~kSsboWordCpuZeroReset);
                        } else {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset | def_bit) & ~kSsboWordCpuWrote);
                        }
                        e.MarkPage16kCpuDirtyAtomic(wi >> 12u, cur_frame);
                        __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                        emit_patch(wi, gv);
                    }
                } else if (cpu_touched_cur && gv == 0u && (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                           (wi >= e.gpu_words.size() || e.gpu_words[wi] != 0u)) {
                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    e.MarkPage16kCpuDirtyAtomic(wi >> 12u, cur_frame);
                    __atomic_store_n(&e.last_cpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                    emit_patch(wi, 0u);
                }
            }
            k += pg_w;
        }
        w += run_w;
    }
    e.last_presync_frame = cur_frame;
}

void ParallelRecorder::PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                    TranslateSpanFn translate_span,
                                                    TranslateSpanWorkerFn translate_span_ts) {
    prof_presync_cnt_ = 0;
    prof_presync_kb_ = 0;
    prof_presync_dirty_ = 0;
    if (!fastmem_base || !translate_va || gpu_written_ssbo_indices_.empty()) return;
    const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const uint32_t n_gw = static_cast<uint32_t>(gpu_written_ssbo_indices_.size());

    if (translate_span_ts == nullptr || ctx_->CmdUpdateBuffer == nullptr) {
        uint64_t total_shad_bytes = 0;
        uint32_t active_cnt = 0;
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[gidx];
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            const bool need_init_sync = e.UsesLargeShadow() && e.large_shadow && e.large_shadow->has_pending_init_sync;
            if (e.last_presync_frame == cf && !need_init_sync) continue;
            if (need_init_sync || e.last_used_frame + 16u >= cf) {
                const uint64_t shad_bytes = e.UsesLargeShadow()
                    ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                    : static_cast<uint64_t>(e.size);
                total_shad_bytes += shad_bytes;
                ++active_cnt;
                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
            }
        }
        prof_presync_cnt_ = active_cnt;
        prof_presync_kb_ = static_cast<uint32_t>(total_shad_bytes >> 10);
        return;
    }

    const bool has_dp = HasDirtyPageTracking();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    psync_chunks_.clear();
    uint32_t active_cnt = 0;
    uint64_t active_bytes = 0;
    size_t large_insert_pos = 0;
    constexpr uint32_t kPreSyncChunkWords = 16384u; // 64 KiB chunks -> zero multi-MiB worker stragglers

    uint32_t evicted_dormant = 0u;
    for (uint32_t wi = 0u; wi < kMaxWorkers; ++wi) psync_need_idx_[wi].clear();
    bool used_par_prescan = false;
    if (n_gw >= 64u) {
        struct PreScanCtx {
            ParallelRecorder* self;
            const uint32_t* gw_indices;
            TranslateSpanWorkerFn tspan_ts;
            void* user;
            uint64_t tlb_ep;
            uint32_t cf;
            uint32_t dp_win;
            bool has_dp;
            std::vector<uint32_t>* need;
            uint32_t active_cnt[kMaxWorkers]{};
            uint64_t active_bytes[kMaxWorkers]{};
        } sctx{this, gpu_written_ssbo_indices_.data(), translate_span_ts, user, tlb_ep, cf, dp_win, has_dp,
               psync_need_idx_};
        RunParallelExact(
            n_gw, kMaxWorkers,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* sc = static_cast<PreScanCtx*>(u);
                const uint32_t widx = wid & 3u;
                auto& need = sc->need[widx];
                auto* self = sc->self;
                const uint32_t cf = sc->cf;
                const uint64_t tlb_ep = sc->tlb_ep;
                const uint32_t dp_win = sc->dp_win;
                const bool has_dp = sc->has_dp;
                SpanCache1 span_cache{};
                auto check_dirty = [&](uint64_t gva, uint32_t sz, uint64_t* out_cpu0, uint64_t* out_contig0) -> bool {
                    return IsDiscontinuousRangeCpuDirty(
                        gva, sz,
                        [&](uint64_t g, uint64_t* cg) -> uint64_t {
                            return sc->tspan_ts(g, cg, widx, sc->user);
                        },
                        [&](uint64_t c, uint64_t len) -> bool {
                            return self->IsCpuDirtyPageRange(c, len);
                        },
                        span_cache, out_cpu0, out_contig0);
                };
                uint32_t loc_act = 0u;
                uint64_t loc_bytes = 0ull;
                const size_t n_entries = self->ssbo_entries_.size();
                for (uint32_t i = begin; i < end; ++i) {
                    if (i + 8u < end) {
                        const uint32_t pgidx = sc->gw_indices[i + 8u];
                        if (pgidx < n_entries) {
                            const char* pe = reinterpret_cast<const char*>(&self->ssbo_entries_[pgidx]);
                            __builtin_prefetch(pe, 1, 1);
                            __builtin_prefetch(pe + 64, 0, 1);
                        }
                    }
                    const uint32_t gidx = sc->gw_indices[i];
                    if (gidx >= n_entries) continue;
                    auto& e = self->ssbo_entries_[gidx];
                    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
                    if (e.cpu_no_access) {
                        e.last_presync_frame = cf;
                        continue;
                    }
                    const bool is_large = e.UsesLargeShadow();
                    const bool need_init_sync = is_large && e.large_shadow && e.large_shadow->has_pending_init_sync;
                    if (e.last_presync_frame == cf && !need_init_sync) continue;
                    if (need_init_sync) {
                        need.push_back(i);
                        continue;
                    }
                    if (e.last_used_frame + 16u < cf) {
                        if (e.last_gpu_write_frame + 16u < cf) {
                            if (has_dp) {
                                bool dirty = false;
                                if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                                    e.cached_contig >= e.size &&
                                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                                    dirty = self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                                } else {
                                    uint64_t cpu0 = 0ull, contig0 = 0ull;
                                    dirty = check_dirty(e.guest_va, e.size, &cpu0, &contig0);
                                    if (tlb_ep != 0ull) {
                                        e.cached_cpu_va = cpu0;
                                        e.cached_contig = contig0;
                                        e.cached_tlb_epoch = tlb_ep;
                                    }
                                }
                                if (!dirty) {
                                    e.last_presync_frame = cf;
                                    continue;
                                }
                                need.push_back(i);
                            } else {
                                if (e.last_dormant_verify_frame != 0u && e.last_dormant_verify_frame + 4u > cf) {
                                    continue;
                                }
                                need.push_back(i);
                            }
                        }
                        continue;
                    }
                    const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                                        (e.last_presync_frame + dp_win >= cf);
                    if (use_dp && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty())) {
                        bool dirty = false;
                        if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                            e.cached_contig >= e.size &&
                            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                            dirty = self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                        } else {
                            uint64_t cpu0 = 0ull, contig0 = 0ull;
                            dirty = check_dirty(e.guest_va, e.size, &cpu0, &contig0);
                            if (tlb_ep != 0ull) {
                                e.cached_cpu_va = cpu0;
                                e.cached_contig = contig0;
                                e.cached_tlb_epoch = tlb_ep;
                            }
                        }
                        if (!dirty) {
                            e.last_presync_frame = cf;
                            ++loc_act;
                            loc_bytes += is_large
                                ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                                : static_cast<uint64_t>(e.size);
                            continue;
                        }
                    }
                    need.push_back(i);
                }
                sc->active_cnt[widx] = loc_act;
                sc->active_bytes[widx] = loc_bytes;
            },
            &sctx);
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            active_cnt += sctx.active_cnt[w];
            active_bytes += sctx.active_bytes[w];
        }
        used_par_prescan = true;
    }

    auto process_presync_idx = [&](uint32_t i) {
        const uint32_t gidx = gpu_written_ssbo_indices_[i];
        if (gidx >= ssbo_entries_.size()) return;
        auto& e = ssbo_entries_[gidx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
        if (e.cpu_no_access) {
            e.last_presync_frame = cf;
            return;
        }
        const bool is_large = e.UsesLargeShadow();
        const bool need_init_sync = is_large && e.large_shadow && e.large_shadow->has_pending_init_sync;
        if (e.last_presync_frame == cf) {
            if (!need_init_sync) return;
            ++active_cnt;
            active_bytes += static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes;
            psync_chunks_.insert(psync_chunks_.begin() + static_cast<ptrdiff_t>(large_insert_pos++),
                                 PreSyncChunk{gidx, 0u, e.size / 4u, 1u, 2u});
            return;
        }
        if (e.last_used_frame + 16u < cf) {
            if (e.last_gpu_write_frame + 16u < cf) {
                bool cpu_dirty_dormant = !has_dp;
                if (has_dp) {
                    if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
                        e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                        cpu_dirty_dormant = IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                    } else {
                        uint64_t off = 0ull;
                        while (off < e.size) {
                            uint64_t contig = 0ull;
                            const uint64_t cva = translate_span_ts(e.guest_va + off, &contig, 0u, user);
                            if (off == 0ull && tlb_ep != 0ull) {
                                e.cached_cpu_va = cva;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = tlb_ep;
                            }
                            const uint64_t step = (contig > 0ull)
                                ? ((e.size - off < contig) ? (e.size - off) : contig)
                                : (0x1000ull - ((e.guest_va + off) & 0xFFFull));
                            if (cva >= 0x100000ull && cva < 0x4000000000ull && contig > 0ull &&
                                IsCpuDirtyPageRange(cva, step)) {
                                cpu_dirty_dormant = true;
                                break;
                            }
                            off += (step > 0ull) ? step : 0x1000ull;
                        }
                    }
                } else if (e.last_dormant_verify_frame != 0u && e.last_dormant_verify_frame + 4u > cf) {
                    return;
                }
                if (cpu_dirty_dormant) {
                    bool has_rb = false;
                    for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                        for (const uint32_t rbi : pending_ssbo_readback_[sl]) {
                            if (rbi == gidx) { has_rb = true; break; }
                        }
                        if (has_rb) break;
                    }
                    if (!has_rb) {
                        // Verify guest RAM inside this stale buffer actually changed (never evict a live
                        // GPU-written scene/terrain buffer due to a coarse 16 KiB shared-page dirty hit).
                        bool actually_modified = false;
                        auto read_span_d = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                            return translate_span_ts(g, out_c, 0u, user);
                        };
                        if (e.UsesLargeShadow() && e.large_shadow) {
                            const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                            for (uint32_t p = 0u; p < num_pages && !actually_modified; ++p) {
                                const uint64_t poff = static_cast<uint64_t>(p) << kLargeSsboPageShift;
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + poff, &cg, 0u, user);
                                const uint32_t rem_b = e.size - static_cast<uint32_t>(poff);
                                const uint32_t len_b = ((rem_b < kLargeSsboPageBytes) ? rem_b : kLargeSsboPageBytes) & ~3u;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) continue;
                                if (has_dp && !IsCpuDirtyPageRange(c, (len_b < cg) ? len_b : cg)) continue;
                                if (auto* pg = e.large_shadow->FindPage(p)) {
                                    alignas(16) uint8_t tmp[kLargeSsboPageBytes];
                                    (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span_d, tmp);
                                    if (std::memcmp(tmp, pg->shadow_words, static_cast<size_t>(pg->word_count) * 4u) != 0) {
                                        actually_modified = true;
                                    }
                                } else if (e.large_shadow->HasInitPageHash(p)) {
                                    const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                                        e.guest_va, e.size, p, fastmem_base, read_span_d, nullptr);
                                    if (cur_h != e.large_shadow->init_page_hashes[p]) {
                                        actually_modified = true;
                                    }
                                } else {
                                    actually_modified = true;
                                }
                            }
                        } else if (!e.shadow_words.empty()) {
                            const uint32_t total_b = static_cast<uint32_t>(e.shadow_words.size()) * 4u;
                            uint32_t off_b = 0u;
                            while (off_b < total_b && !actually_modified) {
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + off_b, &cg, 0u, user);
                                const uint32_t need = total_b - off_b;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) {
                                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>((e.guest_va + off_b) & 0xFFFu);
                                    off_b += (need < pg_rem) ? need : pg_rem;
                                    continue;
                                }
                                const uint32_t take = (need < cg) ? need : static_cast<uint32_t>(cg);
                                if ((!has_dp || IsCpuDirtyPageRange(c, take)) &&
                                    std::memcmp(fastmem_base + c,
                                                reinterpret_cast<const uint8_t*>(e.shadow_words.data()) + off_b,
                                                take) != 0) {
                                    actually_modified = true;
                                }
                                off_b += take;
                            }
                        } else {
                            actually_modified = true;
                        }
                        if (actually_modified) {
                            if (e.pool_sz > 0u) {
                                retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cf});
                                if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cf});
                            }
                            RetireSsboVersion(e);
                            e = {};
                            free_ssbo_entry_slots_.push_back(gidx);
                            ++evicted_dormant;
                            return;
                        } else {
                            e.last_dormant_verify_frame = cf;
                        }
                    }
                }
            }
            return;
        }
        ++active_cnt;
        active_bytes += is_large
            ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
            : static_cast<uint64_t>(e.size);
        const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                            (e.last_presync_frame + dp_win >= cf);
        if (use_dp && !need_init_sync && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty()) &&
            tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
            e.last_presync_frame = cf;
            return;
        }
        e.last_presync_frame = cf;
        if (is_large) {
            const bool mark_gw0 = (e.last_gpu_write_frame != 0u) &&
                                  (!e.large_shadow || !e.large_shadow->HasInitPageHash(0u));
            e.EnsureLargeShadowPage(0u, pool_base + e.host_off[0], nullptr, cf, mark_gw0);
            if (!e.large_shadow) return;
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && !need_init_sync && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            e.EnsureCpuDirtyPageFrame16k();
            // Place large entries first so workers begin long scans immediately.
            psync_chunks_.insert(psync_chunks_.begin() + static_cast<ptrdiff_t>(large_insert_pos++),
                                 PreSyncChunk{gidx, 0u, e.size / 4u, 1u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
        } else {
            const uint32_t nw = e.size / 4u;
            if (e.shadow_words.empty()) {
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), pool_base + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else {
                if (e.gpu_words.size() != e.shadow_words.size()) e.gpu_words = e.shadow_words;
                if (e.shadow_flags.size() < e.shadow_words.size()) e.shadow_flags.resize(e.shadow_words.size(), 0u);
            }
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            e.EnsureCpuDirtyPageFrame16k();
            const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
            if (nwords <= kPreSyncChunkWords) {
                psync_chunks_.push_back(PreSyncChunk{gidx, 0u, nwords, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
            } else {
                for (uint32_t w0 = 0u; w0 < nwords; w0 += kPreSyncChunkWords) {
                    const uint32_t w1 = (w0 + kPreSyncChunkWords < nwords) ? (w0 + kPreSyncChunkWords) : nwords;
                    psync_chunks_.push_back(PreSyncChunk{gidx, w0, w1, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
                }
            }
        }
    };
    if (used_par_prescan) {
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const uint32_t i : psync_need_idx_[w]) process_presync_idx(i);
        }
    } else {
        for (uint32_t i = 0; i < n_gw; ++i) process_presync_idx(i);
    }

    if (evicted_dormant > 0u) {
        size_t gw_w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[gw_w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(gw_w);
        RebuildSsboHash();
        MarkGpuWrittenDirty();
        RefreshGpuWrittenRanges();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    }

    prof_presync_cnt_ = active_cnt;
    prof_presync_kb_ = static_cast<uint32_t>(active_bytes >> 10);
    if (psync_chunks_.empty()) return;

    for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) psync_patches_[wi].clear();

    struct PreSyncCtx {
        ParallelRecorder* self;
        const PreSyncChunk* chunks;
        uint32_t n_chunks;
        uint32_t large_count;
        const uint8_t* fastmem;
        TranslateSpanWorkerFn tspan_ts;
        void* user;
        uint64_t tlb_ep;
        uint32_t cur_frame;
        std::atomic<uint32_t> next_chunk{0};
        std::atomic<uint32_t> dirty_cnt{0};
    } pctx{this, psync_chunks_.data(), static_cast<uint32_t>(psync_chunks_.size()),
           static_cast<uint32_t>(large_insert_pos),
           fastmem_base, translate_span_ts, user, tlb_ep, cf, {0}, {0}};

    auto worker_body = [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
        auto* c = static_cast<PreSyncCtx*>(u);
        const uint32_t widx = wid & 3u;
        auto& out_patches = c->self->psync_patches_[widx];
        const bool has_dp_loc = c->self->HasDirtyPageTracking();
        const uint8_t* pool = c->self->ssbo_pool_.MappedBase();
        const uint64_t ep = c->tlb_ep;
        uint32_t local_dirty = 0;
        uint32_t batch_cur = 0u;
        uint32_t batch_end = 0u;
        for (;;) {
            uint32_t ci;
            if (batch_cur < batch_end) {
                ci = batch_cur++;
            } else {
                const uint32_t peek = c->next_chunk.load(std::memory_order_relaxed);
                if (peek >= c->n_chunks) break;
                const uint32_t step = (peek < c->large_count) ? 1u : 2u;
                const uint32_t base = c->next_chunk.fetch_add(step, std::memory_order_relaxed);
                if (base >= c->n_chunks) break;
                ci = base;
                batch_cur = base + 1u;
                batch_end = (base + step < c->n_chunks) ? (base + step) : c->n_chunks;
            }
            const auto& ch = c->chunks[ci];
            const uint32_t gidx = ch.gidx;
            auto& e = c->self->ssbo_entries_[gidx];
            const bool use_dp = ((ch.use_dp & 1u) != 0u);
            const bool init_sync_only = ((ch.use_dp & 2u) != 0u);
            if (ch.is_large != 0u) {
                const uint8_t* entry_pool = pool + e.host_off[0];
                const uint32_t total_words = ch.w_end;
                bool entry_dirty = false;
                auto read_span_w = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                    return c->tspan_ts(g, out_c, widx, c->user);
                };
                auto sync_large_page_bytes_w = [&](LargeSsboPageShadow* pg, uint32_t page_idx,
                                                   const uint8_t* page_bytes, bool pg_created) {
                    const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                    const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                    const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                    const bool guard_untracked_gpu =
                        (pg_created || (pg != nullptr && pg->created_frame == c->cur_frame)) &&
                        (e.last_gpu_write_frame != 0u) &&
                        (e.last_gpu_write_frame + 4u >= c->cur_frame);
                    if (!pg) {
                        const uint32_t* epw = reinterpret_cast<const uint32_t*>(entry_pool) + page_base_w;
                        for (uint32_t j = 0u; j < page_wc; ++j) {
                            uint32_t gv = 0u;
                            std::memcpy(&gv, page_bytes + static_cast<size_t>(j) * 4u, 4);
                            if (gv != epw[j] && (gv != 0u || !guard_untracked_gpu)) {
                                const uint32_t wi = page_base_w + j;
                                out_patches.Add(
                                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                entry_dirty = true;
                            }
                        }
                        return;
                    }
                    const uint32_t wc = pg->word_count;
                    if (std::memcmp(page_bytes, pg->shadow_words, static_cast<size_t>(wc) * 4u) == 0) return;
                    for (uint32_t cur_lw = 0u; cur_lw < wc; ++cur_lw) {
                        if ((pg->shadow_flags[cur_lw] & kSsboWordForceDmaReadback) != 0u) continue;
                        uint32_t gv = 0u;
                        std::memcpy(&gv, page_bytes + static_cast<size_t>(cur_lw) * 4u, 4);
                        const uint32_t pv = pg->shadow_words[cur_lw];
                        if (gv == pv) continue;
                        if (guard_untracked_gpu && pv != 0u && gv == 0u) {
                            uint64_t cg = 0ull;
                            const uint64_t caddr = read_span_w(
                                e.guest_va + static_cast<uint64_t>(page_base_w + cur_lw) * 4ull, &cg);
                            const bool cpu_cur = has_dp_loc && caddr >= 0x100000ull && caddr < 0x4000000000ull &&
                                                 c->self->IsCpuDirtyPageCurFrame(caddr);
                            if (!cpu_cur) {
                                pg->shadow_words[cur_lw] = gv;
                                pg->gpu_words[cur_lw] = pv;
                                pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                    (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                continue;
                            }
                        }
                        pg->shadow_words[cur_lw] = gv;
                        if (gv != 0u) {
                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                        } else {
                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                        }
                        const uint32_t wi = page_base_w + cur_lw;
                        out_patches.Add(
                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                        entry_dirty = true;
                    }
                };
                if (e.large_shadow->has_pending_init_sync) {
                    alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                    for (const auto& pg_ptr : e.large_shadow->pages) {
                        LargeSsboPageShadow* pg = pg_ptr.get();
                        if (!pg || !pg->needs_init_sync || pg->word_count == 0u) continue;
                        (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, pg->page_idx, c->fastmem,
                                                         read_span_w, page_tmp);
                        sync_large_page_bytes_w(pg, pg->page_idx, page_tmp, false);
                        pg->needs_init_sync = false;
                    }
                    e.large_shadow->has_pending_init_sync = false;
                    if (init_sync_only) {
                        if (entry_dirty) ++local_dirty;
                        continue;
                    }
                }
                if (!use_dp) {
                    for (const auto& pg_ptr : e.large_shadow->pages) {
                        LargeSsboPageShadow* pg = pg_ptr.get();
                        if (!pg || pg->word_count == 0u) continue;
                        pg->needs_init_sync = false;
                        const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                        uint32_t lw = 0;
                        while (lw < pg->word_count) {
                            const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                            uint64_t contig = 0;
                            const uint64_t cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                                const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                                lw += (skip_w > 0u) ? skip_w : 1u;
                                continue;
                            }
                            const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                            const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                            const uint8_t* pptr = c->fastmem + cpu;
                            const bool guard_untracked_gpu =
                                (pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                                for (uint32_t j = 0; j < run_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    const uint32_t cur_lw = lw + j;
                                    const uint32_t wi = page_base_w + cur_lw;
                                    const uint32_t pv = pg->shadow_words[cur_lw];
                                    if (gv != pv) {
                                        const uint64_t caddr_j = cpu + static_cast<uint64_t>(j) * 4ull;
                                        const bool cpu_touched_j = !has_dp_loc || c->self->IsCpuDirtyPage(caddr_j);
                                        const bool cpu_touched_cur_j =
                                            has_dp_loc && c->self->IsCpuDirtyPageCurFrame(caddr_j);
                                        if (!cpu_touched_j &&
                                            ((pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u ||
                                             (guard_untracked_gpu && pv != 0u))) {
                                            continue;
                                        }
                                        if ((guard_untracked_gpu ||
                                             (pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u) &&
                                            pv != 0u && gv == 0u && !cpu_touched_cur_j) {
                                            pg->shadow_words[cur_lw] = gv;
                                            pg->gpu_words[cur_lw] = pv;
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                            continue;
                                        }
                                        pg->shadow_words[cur_lw] = gv;
                                        if (gv != 0u) {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                        }
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                            }
                            lw += run_w;
                        }
                    }
                    if (!e.large_shadow->init_page_hashes.empty()) {
                        const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                        alignas(16) uint8_t page_tmp[kLargeSsboPageBytes];
                        size_t pcur = 0u;
                        for (uint32_t p = 0u; p < num_pages; ++p) {
                            while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                                ++pcur;
                            }
                            if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                                ++pcur;
                                continue;
                            }
                            if (!e.large_shadow->HasInitPageHash(p)) continue;
                            const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                                e.guest_va, e.size, p, c->fastmem, read_span_w, page_tmp);
                            if (cur_h == e.large_shadow->init_page_hashes[p]) continue;
                            bool pg_created = false;
                            LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(
                                p, total_words, entry_pool, &pg_created, c->cur_frame);
                            sync_large_page_bytes_w(pg, p, page_tmp, pg_created);
                            if (!pg) {
                                e.large_shadow->init_page_hashes[p] = cur_h;
                                if (p < e.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[p].valid = false;
                                }
                            }
                        }
                    }
                }
                if (use_dp || has_dp_loc) {
                    uint32_t last_clean_page = UINT32_MAX;
                    uint32_t forced_deferred_pg16_l = UINT32_MAX;
                    uint32_t w = 0;
                    while (w < total_words) {
                        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                        uint64_t contig = 0;
                        uint64_t cpu = 0;
                        if (w == 0u && ep != 0ull && e.cached_tlb_epoch == ep) {
                            cpu = e.cached_cpu_va;
                            contig = e.cached_contig;
                        } else {
                            cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (w == 0u && ep != 0ull) {
                                e.cached_cpu_va = cpu;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = ep;
                            }
                        }
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                            w += (skip_w > 0u) ? skip_w : 1u;
                            continue;
                        }
                        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                        const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                        if (!c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                            w += run_w;
                            continue;
                        }
                        uint32_t k = 0;
                        while (k < run_w) {
                            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                            uint32_t pg_w = pg_rem_b >> 2;
                            if (pg_w == 0u) pg_w = 1u;
                            if (pg_w > run_w - k) pg_w = run_w - k;
                            const bool cpu_touched =
                                c->self->IsCpuDirtyPage(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull));
                            if (!cpu_touched) {
                                const uint32_t dp_rem_w =
                                    (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                                continue;
                            }
                            const uint32_t wi_base = w + k;
                            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                            const uint32_t lrem = kLargeSsboPageWords - lw0;
                            const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                            if (page_idx == last_clean_page) {
                                k += chunk_w;
                                continue;
                            }
                            const uint32_t pg16_l = page_idx >> 2u;
                            const bool entry_deferred_l = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
                            const bool was_deferred_l =
                                entry_deferred_l &&
                                (pg16_l == forced_deferred_pg16_l || !e.IsPage16kRecentlyCpuDirty(pg16_l, c->cur_frame));
                            if (was_deferred_l) {
                                forced_deferred_pg16_l = pg16_l;
                                e.MarkPage16kCpuDirtyAtomic(pg16_l, c->cur_frame);
                                __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                            }
                            bool pg_created = false;
                            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                            bool has_init_hash = false;
                            uint64_t cur_page_hash = 0ull;
                            if (!pg && !was_deferred_l && e.large_shadow->HasInitPageHash(page_idx)) {
                                has_init_hash = true;
                                cur_page_hash = HashGuestLargeSsboPageImpl(
                                    e.guest_va, e.size, page_idx, c->fastmem, read_span_w, nullptr);
                                if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                                    last_clean_page = page_idx;
                                    k += chunk_w;
                                    continue;
                                }
                            }
                            if (!pg) {
                                pg = e.large_shadow->EnsurePage(page_idx, total_words, entry_pool,
                                                                &pg_created, c->cur_frame);
                            }
                            const bool cpu_touched_cur =
                                c->self->IsCpuDirtyPageCurFrame(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull));
                            const uint8_t* pptr = c->fastmem + caddr;
                            if (!pg) {
                                const uint32_t* epw = reinterpret_cast<const uint32_t*>(entry_pool) + wi_base;
                                for (uint32_t j = 0; j < chunk_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    if (gv != epw[j] && (gv != 0u || cpu_touched_cur)) {
                                        const uint32_t wi = wi_base + j;
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                                const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                                const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                                const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                                if (has_init_hash && lw0 + chunk_w >= page_wc) {
                                    e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                                }
                                if (page_idx < e.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[page_idx].valid = false;
                                }
                                k += chunk_w;
                                continue;
                            }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            const uint32_t* epw_l = reinterpret_cast<const uint32_t*>(entry_pool) + wi_base;
                            bool deferred_page_reused_l = false;
                            if (entry_deferred_l && cpu_touched_cur && e.last_gpu_write_frame + 1u < c->cur_frame &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) != 0) {
                                uint32_t page_diffs = 0u;
                                for (uint32_t cj = 0u; cj < chunk_w; ++cj) {
                                    uint32_t cgv = 0u;
                                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                    if (cgv != pg->shadow_words[lw0 + cj] && ++page_diffs >= 4u) break;
                                }
                                if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                                    c->self->ssbo_pool_.InvalidateCpuRange(
                                        e.host_off[0] + static_cast<size_t>(wi_base) * 4u,
                                        static_cast<size_t>(chunk_w) * 4u);
#endif
                                    uint32_t cpu_gpu_col = 0u;
                                    for (uint32_t cj = 0u; cj < chunk_w; ++cj) {
                                        const uint32_t clw = lw0 + cj;
                                        uint32_t cgv = 0u;
                                        std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                        if (cgv != pg->shadow_words[clw] && epw_l[cj] != pg->gpu_words[clw] && cgv != epw_l[cj]) {
                                            if (++cpu_gpu_col >= 4u) {
                                                deferred_page_reused_l = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            for (uint32_t j = 0; j < chunk_w;) {
                                if (!was_deferred_l && !deferred_page_reused_l && j + 8u <= chunk_w) {
#ifdef __AVX2__
                                    const __m256i vg = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                                    const __m256i vs = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pg->shadow_words + lw0 + j));
                                    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                        if (!cpu_touched_cur ||
                                            _mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, _mm256_setzero_si256())) == 0) {
                                            j += 8u;
                                            continue;
                                        }
                                        const __m256i vgpu = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i*>(pg->gpu_words + lw0 + j));
                                        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                            j += 8u;
                                            continue;
                                        }
                                        uint64_t f8 = 0;
                                        std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                        if ((f8 & 0x0101010101010101ull) == 0ull) {
                                            j += 8u;
                                            continue;
                                        }
                                    }
#else
                                    uint64_t f8 = 0;
                                    if (cpu_touched_cur) std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                    if ((!cpu_touched_cur || (f8 & 0x0101010101010101ull) == 0ull) &&
                                        std::memcmp(pptr + static_cast<size_t>(j) * 4u, pg->shadow_words + lw0 + j, 32u) == 0) {
                                        j += 8u;
                                        continue;
                                    }
#endif
                                }
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t lw = lw0 + j;
                                const uint32_t wi = wi_base + j;
                                const bool def_cpu_reset_l =
                                    cpu_touched_cur && gv == 0u &&
                                    ((was_deferred_l && (pg->shadow_flags[lw] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                                     (deferred_page_reused_l && epw_l[j] != 0u));
                                if (gv != pg->shadow_words[lw] || def_cpu_reset_l) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (!was_deferred_l && !deferred_page_reused_l && guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    } else {
                                        pg->shadow_words[lw] = gv;
                                        const uint8_t def_bit_l = deferred_page_reused_l ? kSsboWordDeferredReuse :
                                            (entry_deferred_l ? kSsboWordDeferredCpuWrote : 0u);
                                        if (gv != 0u) {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuWrote | def_bit_l) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuZeroReset | def_bit_l) & ~kSsboWordCpuWrote);
                                        }
                                        e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                        out_patches.Add(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                } else if (cpu_touched_cur && gv == 0u &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != 0u) {
                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                    out_patches.Add(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, 0u, gidx, wi});
                                    entry_dirty = true;
                                }
                                ++j;
                            }
                            k += chunk_w;
                        }
                        w += run_w;
                    }
                }
                if (entry_dirty) {
                    __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                    ++local_dirty;
                }
                continue;
            }

            uint32_t* shad_w = e.shadow_words.data();
            const uint32_t* gpu_w = e.gpu_words.data();
            uint8_t* flags_w = e.shadow_flags.data();
            bool chunk_dirty = false;
            uint32_t w = ch.w_begin;
            const uint32_t w_end = ch.w_end;
            while (w < w_end) {
                const uint64_t byte_off = static_cast<uint64_t>(w) * 4ull;
                const uint64_t gva = e.guest_va + byte_off;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (w == ch.w_begin && ep != 0ull && e.cached_tlb_epoch == ep &&
                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                    byte_off + 4ull <= e.cached_contig) {
                    cpu = e.cached_cpu_va + byte_off;
                    contig = e.cached_contig - byte_off;
                } else {
                    cpu = c->tspan_ts(gva, &contig, widx, c->user);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (w_end - w < avail_w) ? (w_end - w) : avail_w;
                if (use_dp && !c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                    uint32_t k = 0;
                    uint32_t forced_deferred_pg16_c = UINT32_MAX;
                    while (k < run_w) {
                        const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                        const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                        uint32_t pg_w = pg_rem_b >> 2;
                        if (pg_w == 0u) pg_w = 1u;
                        if (pg_w > run_w - k) pg_w = run_w - k;
                        const bool cpu_touched = has_dp_loc &&
                            (c->self->IsCpuDirtyPage(caddr) ||
                             (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull)));
                        const bool cpu_touched_cur = has_dp_loc &&
                            (c->self->IsCpuDirtyPageCurFrame(caddr) ||
                             (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull)));
                        if (use_dp && !cpu_touched) {
                            const uint32_t dp_rem_w =
                                (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                            const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                            k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                            continue;
                        }
                        const uint8_t* pptr = c->fastmem + caddr;
                        const uint32_t pg16_c = (w + k) >> 12u;
                        const bool entry_deferred_c = (__atomic_load_n(&e.gpu_rb_deferred, __ATOMIC_RELAXED) != 0u);
                        const bool was_deferred_c =
                            entry_deferred_c &&
                            (pg16_c == forced_deferred_pg16_c || !e.IsPage16kRecentlyCpuDirty(pg16_c, c->cur_frame));
                        if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                            k += pg_w;
                            continue;
                        }
                        if (was_deferred_c && cpu_touched) {
                            forced_deferred_pg16_c = pg16_c;
                            e.MarkPage16kCpuDirtyAtomic(pg16_c, c->cur_frame);
                            __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                        }
                        const uint32_t* pool_w_c = pool ? (reinterpret_cast<const uint32_t*>(pool + e.host_off[0]) + w + k) : nullptr;
                        bool deferred_page_reused_c = false;
                        if (entry_deferred_c && cpu_touched_cur && e.last_gpu_write_frame + 1u < c->cur_frame &&
                            pool_w_c != nullptr && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) != 0) {
                            uint32_t page_diffs = 0u;
                            for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                                uint32_t cgv = 0u;
                                std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                if (cgv != shad_w[w + k + cj] && ++page_diffs >= 4u) break;
                            }
                            if (page_diffs >= 4u) {
#ifndef MARIACHII_HOST_BUILD
                                c->self->ssbo_pool_.InvalidateCpuRange(
                                    e.host_off[0] + static_cast<size_t>(w + k) * 4u,
                                    static_cast<size_t>(pg_w) * 4u);
#endif
                                uint32_t cpu_gpu_col = 0u;
                                for (uint32_t cj = 0u; cj < pg_w; ++cj) {
                                    const uint32_t cwi = w + k + cj;
                                    uint32_t cgv = 0u;
                                    std::memcpy(&cgv, pptr + static_cast<size_t>(cj) * 4u, 4u);
                                    if (cgv != shad_w[cwi] && pool_w_c[cj] != gpu_w[cwi] && cgv != pool_w_c[cj]) {
                                        if (++cpu_gpu_col >= 4u) {
                                            deferred_page_reused_c = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    for (uint32_t j = 0; j < pg_w;) {
                        if (!was_deferred_c && !deferred_page_reused_c && j + 8u <= pg_w) {
#ifdef __AVX2__
                            const __m256i vg = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                            const __m256i vs = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(shad_w + w + k + j));
                            if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                if (!cpu_touched_cur ||
                                    _mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, _mm256_setzero_si256())) == 0) {
                                    j += 8u;
                                    continue;
                                }
                                const __m256i vgpu = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(gpu_w + w + k + j));
                                if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                    j += 8u;
                                    continue;
                                }
                                uint64_t f8 = 0;
                                std::memcpy(&f8, flags_w + w + k + j, 8);
                                if ((f8 & 0x0101010101010101ull) == 0ull) {
                                    j += 8u;
                                    continue;
                                }
                            }
#else
                            uint64_t f8 = 0;
                            if (cpu_touched_cur) std::memcpy(&f8, flags_w + w + k + j, 8);
                            if ((!cpu_touched_cur || (f8 & 0x0101010101010101ull) == 0ull) &&
                                std::memcmp(pptr + static_cast<size_t>(j) * 4u, shad_w + w + k + j, 32u) == 0) {
                                j += 8u;
                                continue;
                            }
#endif
                        }
                        uint32_t gv = 0;
                        std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                        const uint32_t wi = w + k + j;
                        const bool def_cpu_reset_c =
                            cpu_touched_cur && gv == 0u &&
                            ((was_deferred_c && (flags_w[wi] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) ||
                             (deferred_page_reused_c && pool_w_c != nullptr && pool_w_c[j] != 0u));
                        const bool guard_untracked_gpu_c =
                            (!has_dp_loc) && (e.last_gpu_write_frame != 0u) &&
                            (e.last_gpu_write_frame + 4u >= c->cur_frame);
                        if (gv != shad_w[wi] || def_cpu_reset_c) {
                            const uint32_t pv = shad_w[wi];
                            if (!was_deferred_c && !deferred_page_reused_c && guard_untracked_gpu_c && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                shad_w[wi] = gv;
                                e.gpu_words[wi] = pv;
                                flags_w[wi] = static_cast<uint8_t>(
                                    (flags_w[wi] | kSsboWordGpuWrote) &
                                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                            } else {
                                shad_w[wi] = gv;
                                const uint8_t def_bit_c = deferred_page_reused_c ? kSsboWordDeferredReuse :
                                    (entry_deferred_c ? kSsboWordDeferredCpuWrote : 0u);
                                if (gv != 0u) {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote | def_bit_c) & ~kSsboWordCpuZeroReset);
                                } else {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset | def_bit_c) & ~kSsboWordCpuWrote);
                                }
                                e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                                out_patches.Add(
                                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                chunk_dirty = true;
                            }
                        } else if (cpu_touched_cur && gv == 0u &&
                                   (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                                   gpu_w[wi] != 0u) {
                            flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                            e.MarkPage16kCpuDirtyAtomic(wi >> 12u, c->cur_frame);
                            out_patches.Add(
                                {e.host_off[0] + static_cast<size_t>(wi) * 4u, 0u, gidx, wi});
                            chunk_dirty = true;
                        }
                        ++j;
                    }
                    k += pg_w;
                }
                w += run_w;
            }
            if (chunk_dirty) {
                __atomic_store_n(&e.last_cpu_write_frame, c->cur_frame, __ATOMIC_RELAXED);
                ++local_dirty;
            }
        }
        if (local_dirty) c->dirty_cnt.fetch_add(local_dirty, std::memory_order_relaxed);
    };

    if (pctx.n_chunks >= 8u) {
        RunParallelFor(pctx.n_chunks, worker_body, &pctx);
    } else {
        worker_body(0u, 1u, 0u, &pctx);
    }

    prof_presync_dirty_ = pctx.dirty_cnt.load(std::memory_order_relaxed);
    for (auto& updates : psync_patches_) pending_cpu_ssbo_patches_.Append(updates);
}

void ParallelRecorder::RebuildSsboHash() {
    const auto begin = platform::NowNs();
    all_ro_ranges_dirty_ = true;
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const uint64_t gva = ssbo_entries_[i].guest_va;
        if (gva == 0) continue;
        uint64_t hh = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        hh ^= hh >> 33;
        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[sl] >= 0) sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[sl] = static_cast<int32_t>(i);
    }
    storage_timing_.hash_ns += platform::NowNs() - begin;
}

uint32_t ParallelRecorder::ComputeGeometricGwGrowSize(uint32_t eidx, uint32_t min_need,
                                                      bool exact_size,
                                                      TranslateSpanFn translate_span, void* user) {
    if (exact_size || eidx >= ssbo_entries_.size() || min_need >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const auto& e = ssbo_entries_[eidx];
    if (e.guest_va == 0ull || e.size >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const uint32_t doubled = e.size * 2u;
    uint32_t target = (doubled > min_need) ? doubled : min_need;
    if (target < 4096u) target = 4096u;
    uint32_t geo = 4096u;
    while (geo < target && geo < StorageSpan::kMaxShadow) geo <<= 1;
    if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
    if (geo <= min_need) return min_need;

    uint32_t cap = geo;
    RefreshAllGwRanges();
    if (!all_gw_ranges_.empty()) {
        auto it = std::upper_bound(
            all_gw_ranges_.begin(), all_gw_ranges_.end(), e.guest_va,
            [](uint64_t g, const GpuSsboRange& r) { return g < r.gva; });
        while (it != all_gw_ranges_.end() && it->entry_idx == eidx) ++it;
        if (it != all_gw_ranges_.end() && it->gva > e.guest_va) {
            const uint64_t gap = it->gva - e.guest_va;
            if (gap < cap) cap = static_cast<uint32_t>(gap);
        }
    }
    if (cap > min_need && translate_span != nullptr) {
        uint64_t cg = 0ull;
        const uint64_t cva = translate_span(e.guest_va, &cg, user);
        if (cva >= 0x100000ull && cva < 0x4000000000ull) {
            if (cg < cap) cap = static_cast<uint32_t>(cg);
        } else {
            cap = min_need;
        }
    }
    return (cap > min_need) ? cap : min_need;
}

bool ParallelRecorder::GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                                          const uint8_t* fastmem_base,
                                          uint64_t (*translate_va)(uint64_t, void*), void* user,
                                          TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return false;
    auto& e0 = ssbo_entries_[eidx];
    if (!e0.gpu_written || e0.host_va[0] == 0 || new_sz <= e0.size) return false;
    constexpr uint32_t kMaxGwSz = 64u * 1024u * 1024u;
    if (new_sz > kMaxGwSz) new_sz = kMaxGwSz;
    if (new_sz <= e0.size) return false;

    const uint64_t base_gva = e0.guest_va;
    const auto grow_begin = platform::NowNs();
    ++storage_timing_.growths;
    RefreshAllGwRanges();
    StorageSpan span{base_gva, new_sz};
    const size_t pos = span.IsolatedGrowthIndex(all_gw_ranges_, eidx, e0.size);
    bool isolated = pos < all_gw_ranges_.size();
    if (isolated) {
        for (size_t ri = (pos > 0u ? pos - 1u : 0u); ri < all_gw_ranges_.size(); ++ri) {
            const auto& r = all_gw_ranges_[ri];
            if (r.gva >= base_gva + new_sz) break;
            if (r.entry_idx != eidx && r.gva > base_gva) {
                isolated = false;
                break;
            }
        }
    }
    if (!isolated) {
        if (span.Expand(gpu_written_ssbo_indices_, ssbo_entries_)) new_sz = span.bytes;
        // Also expand past any tail-overlapping GW entries when growing beyond kMaxShadow (up to kMaxGwSz)
        // so split-brain overlapping GPU-written slices never coexist.
        for (;;) {
            uint32_t prev_sz = new_sz;
            for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
                const uint64_t req = (o.guest_va - base_gva) + o.size;
                if (req > new_sz && req <= kMaxGwSz) {
                    new_sz = static_cast<uint32_t>(req);
                }
            }
            if (new_sz == prev_sz) break;
        }
    }

    const uint32_t prev_slot = cur_slot_ ^ 1u;
    const bool prev_slot_active = IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot);
    int32_t existing_dg_idx = -1;
    for (size_t di = 0u; di < deferred_gw_growths_.size(); ++di) {
        if (deferred_gw_growths_[di].entry_idx == eidx && !deferred_gw_growths_[di].is_absorbed_copy) {
            existing_dg_idx = static_cast<int32_t>(di);
            break;
        }
    }
    const bool already_deferred = (existing_dg_idx >= 0);
    auto is_entry_deferred = [&](uint32_t idx) -> bool {
        for (const auto& dg : deferred_gw_growths_) {
            if (dg.entry_idx == idx) return true;
        }
        return false;
    };
    auto is_entry_in_prev_rb = [&](uint32_t idx) -> bool {
        for (const uint32_t rbi : pending_ssbo_readback_[prev_slot]) {
            if (rbi == idx) return true;
        }
        return false;
    };
    const bool prev_slot_may_touch =
        !isolated || already_deferred ||
        (e0.last_used_frame + 1u >= cur_frame && e0.last_used_frame < cur_frame) ||
        (e0.last_gpu_write_frame + 1u >= cur_frame && e0.last_gpu_write_frame < cur_frame) ||
        (e0.last_rb_enqueued_frame + 1u >= cur_frame && e0.last_rb_enqueued_frame < cur_frame);
    const bool was_large0 = e0.UsesLargeShadow();
    const bool now_large0 = (new_sz > 524288u);
    const bool word_aligned_sizes = ((e0.size & 3u) == 0u) && ((new_sz & 3u) == 0u);
    bool overlap_deferred = already_deferred;
    bool can_defer_absorb =
        !isolated && !e0.host_va[1] && !was_large0 && !now_large0 &&
        prev_slot_active && word_aligned_sizes &&
        (!e0.shadow_words.empty() || e0.cpu_no_access) &&
        ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    if (!isolated) {
        for (const uint32_t oidx : gpu_written_ssbo_indices_) {
            if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
            const auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
            if (is_entry_deferred(oidx)) overlap_deferred = true;
            if (can_defer_absorb) {
                if ((o.guest_va - base_gva) + o.size > new_sz && o.size > 65536u) continue;
                const uint64_t rel_off = o.guest_va - base_gva;
                const uint32_t copy_len = (rel_off + o.size <= new_sz) ? o.size : static_cast<uint32_t>(new_sz - rel_off);
                if (o.UsesLargeShadow() || o.host_va[1] != 0ull ||
                    (o.shadow_words.empty() && !o.cpu_no_access) ||
                    (rel_off & 3ull) != 0ull || (copy_len & 3u) != 0u ||
                    is_entry_in_prev_rb(oidx)) {
                    can_defer_absorb = false;
                }
            }
        }
    }
    const bool large_pages_materialized =
        was_large0 && now_large0 && e0.large_shadow && e0.size <= kLargeShadowFullRangeMaxBytes &&
        e0.large_shadow->pages.size() >= ((e0.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift);
    const bool can_defer_large =
        isolated && !already_deferred && !e0.host_va[1] && large_pages_materialized &&
        prev_slot_may_touch && prev_slot_active && word_aligned_sizes &&
        !is_entry_in_prev_rb(eidx) && ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    const bool chained_ok =
        already_deferred && (isolated || can_defer_absorb) &&
        !e0.host_va[1] && !was_large0 && !now_large0 &&
        prev_slot_active && word_aligned_sizes &&
        (!e0.shadow_words.empty() || e0.cpu_no_access) &&
        ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    // Small appends can stay in the already committed 256-byte allocation with zero fence wait.
    // Isolated (and eligible chained / non-isolated <=512 KiB / materialized large) relocating
    // growths while prev_slot is in flight allocate a fresh slice, populate [old_sz, new_sz) from
    // guest RAM, retire old_off on cur_frame, and defer copying GPU-written prefixes to
    // CommitStagedSsboDeltas() after post-wake drain.
    const bool in_place =
        isolated && !e0.host_va[1] && new_sz <= e0.pool_sz && !already_deferred &&
        (!prev_slot_active || !prev_slot_may_touch || !e0.shadow_words.empty() || e0.cpu_no_access || was_large0) &&
        (!prev_slot_active || (e0.size & 63u) == 0u || (!now_large0 && word_aligned_sizes));
    const bool in_place_chained =
        isolated && chained_ok && new_sz <= e0.pool_sz &&
        (deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].copy_old_prefix ||
         (!deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty() &&
          deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].old_bytes +
                  deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.size() ==
              e0.size) ||
         (deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty() &&
          (e0.size & 63u) == 0u));
    const bool in_place_any = in_place || in_place_chained;
    const bool defer_reloc_chained = chained_ok && !in_place_chained;
    const bool defer_reloc =
        !in_place_any &&
        ((isolated && !e0.host_va[1] && !was_large0 && !now_large0 && !already_deferred &&
          prev_slot_may_touch && prev_slot_active && word_aligned_sizes &&
          (!e0.shadow_words.empty() || e0.cpu_no_access) &&
          ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr) ||
         can_defer_large || can_defer_absorb || defer_reloc_chained);
    const bool use_staged_tail =
        (in_place && prev_slot_active && ((e0.size & 63u) != 0u)) ||
        (in_place_chained && !deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].copy_old_prefix &&
         !deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail.empty());

    if (!in_place_any && !defer_reloc) {
        if ((prev_slot_may_touch || overlap_deferred) && prev_slot_active) {
            ++prof_ssbo_fence_waits_[0];
            if (!isolated) ++prof_ssbo_fence_reasons_[0];
            if (already_deferred) ++prof_ssbo_fence_reasons_[1];
            if (was_large0 || now_large0) ++prof_ssbo_fence_reasons_[2];
            if (e0.shadow_words.empty() && !e0.cpu_no_access) ++prof_ssbo_fence_reasons_[3];
            if (!word_aligned_sizes) ++prof_ssbo_fence_reasons_[4];
            if (e0.host_va[1] != 0ull) ++prof_ssbo_fence_reasons_[5];
            CompleteSlotFence(prev_slot);
            DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                               cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                               /*priority_only=*/false,
                                               /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
        }
        if (!deferred_gw_growths_.empty() &&
            !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
            CommitDeferredGwGrowths();
        }
    }

    void* ncpu0 = nullptr;
    uint64_t nhva0 = 0;
    size_t noff0 = 0;
    uint32_t npsz = 0;
    if (in_place_any) {
        noff0 = e0.host_off[0];
        nhva0 = e0.host_va[0];
        ncpu0 = ssbo_pool_.MappedBase() + noff0;
        npsz = e0.pool_sz;
    } else if (!AllocSsboSlice(new_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, /*top_down=*/false)) {
        return false;
    }

    auto& e = ssbo_entries_[eidx];
    const uint64_t old_hva = e.host_va[0];
    const size_t old_off = e.host_off[0];
    const uint64_t old_hva1 = e.host_va[1];
    const size_t old_off1 = e.host_off[1];
    const uint32_t old_sz = e.size;
    const uint32_t old_psz = e.pool_sz;
    uint8_t* dst_base = static_cast<uint8_t*>(ncpu0);
    uint8_t* pool_base = ssbo_pool_.MappedBase();

    // Preserve existing live GPU-written bytes in [0, old_sz) (deferred to CommitStagedSsboDeltas on defer_reloc).
    bool flushed_gw_grow = false;
    if (!in_place_any && !defer_reloc) {
        ssbo_pool_.InvalidateCpuRange(old_off, old_sz);
        std::memcpy(dst_base, pool_base + old_off, old_sz);
        ssbo_pool_.FlushCpuRangeNoFence(noff0, old_sz);
        flushed_gw_grow = true;
    } else if (defer_reloc_chained) {
        const auto& prev_dg = deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)];
        const uint32_t mid_len = (old_sz > prev_dg.old_bytes) ? (old_sz - prev_dg.old_bytes) : 0u;
        if (mid_len > 0u) {
            if (!prev_dg.staged_tail.empty() && prev_dg.staged_tail.size() == mid_len) {
                std::memcpy(dst_base + prev_dg.old_bytes, prev_dg.staged_tail.data(), mid_len);
            } else {
                std::memcpy(dst_base + prev_dg.old_bytes, pool_base + old_off + prev_dg.old_bytes, mid_len);
            }
            ssbo_pool_.FlushCpuRangeNoFence(noff0 + prev_dg.old_bytes, mid_len);
            flushed_gw_grow = true;
        }
    }

    // Populate newly extended tail [old_sz, new_sz) from guest RAM.
    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    const uint32_t tail_need = new_sz - old_sz;
    std::vector<uint8_t> staged_tail;
    uint8_t* tail_dst = dst_base + old_sz;
    if (use_staged_tail) {
        staged_tail.resize(tail_need);
        tail_dst = staged_tail.data();
    }
    uint32_t tail_done = 0;
    while (tail_done < tail_need) {
        const uint64_t gva = base_gva + old_sz + tail_done;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
            const uint32_t page_rem = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
            const uint32_t skip = (tail_need - tail_done < page_rem) ? (tail_need - tail_done) : page_rem;
            std::memset(tail_dst + tail_done, 0, skip);
            tail_done += skip;
            continue;
        }
        const uint32_t take = (tail_need - tail_done < contig) ? (tail_need - tail_done) : static_cast<uint32_t>(contig);
        uint8_t* dp = tail_dst + tail_done;
        if (take >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu, take, dp, take,
                (take >= 262144u) ? pfor_ssbo : nullptr, (take >= 262144u) ? this : nullptr);
            if (rp != dp) std::memcpy(dp, rp, take);
        } else {
            std::memcpy(dp, fastmem_base + cpu, take);
        }
        tail_done += take;
    }
    if (tail_done < tail_need) {
        std::memset(tail_dst + tail_done, 0, tail_need - tail_done);
    }
    if (!use_staged_tail && tail_need > 0u) {
        ssbo_pool_.FlushCpuRangeNoFence(noff0 + old_sz, tail_need);
        flushed_gw_grow = true;
    }
    ssbo_copy_bytes_ += tail_done;

    ssbo_relocs_.push_back({old_hva, old_sz, nhva0, new_sz});
    for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
        if (p.host_off >= old_off && p.host_off < old_off + old_sz) {
            const size_t rel = p.host_off - old_off;
            p.host_off = noff0 + rel;
            p.entry_idx = eidx;
            p.word_idx = static_cast<uint32_t>(rel >> 2);
        }
    }

    // Transition/extend e's own shadow state BEFORE absorbing sub-entries so absorbed
    // shadow_words/gpu_words/shadow_flags merge cleanly into e's final representation.
    const bool was_large = e.UsesLargeShadow();
    const bool now_large = (new_sz > 524288u);
    RetireSsboVersion(e);
    e.host_va[0] = nhva0;
    e.host_off[0] = noff0;
    e.host_va[1] = 0;
    e.host_off[1] = 0;
    e.size = new_sz;
    e.gw_active_size = 0u;
    e.shrink_streak = 0u;
    e.pool_sz = npsz;
    e.active_slot = 0u;
    e.cached_vidx = UINT32_MAX;
    e.block_hashes.clear();

    if (now_large) {
        if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
        if (!was_large && !e.shadow_words.empty()) {
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            e.EnsureLargeShadowRange(0ull, old_nw * 4u, dst_base);
            for (uint32_t wi = 0u; wi < old_nw; ++wi) {
                auto* pg = e.large_shadow->FindPage(wi >> kSsboHashBlockShift);
                if (!pg) continue;
                const uint32_t lw = wi & (kLargeSsboPageWords - 1u);
                if (lw < pg->word_count) {
                    pg->shadow_words[lw] = e.shadow_words[wi];
                    pg->gpu_words[lw] = (wi < e.gpu_words.size()) ? e.gpu_words[wi] : e.shadow_words[wi];
                    pg->shadow_flags[lw] = (wi < e.shadow_flags.size()) ? e.shadow_flags[wi] : 0u;
                    pg->block_hash.valid = false;
                }
            }
        } else if (was_large && e.large_shadow && !e.large_shadow->pages.empty()) {
            // If old tail page was shorter than 1024 words, extend it with freshly copied tail bytes.
            const uint32_t old_tail_pg = (old_sz > 0u) ? ((old_sz - 1u) >> kLargeSsboPageShift) : 0u;
            if (auto* tpg = e.large_shadow->FindPage(old_tail_pg)) {
                const uint32_t new_total_w = new_sz / 4u;
                const uint32_t base_w = tpg->page_idx << kSsboHashBlockShift;
                const uint32_t rem = (new_total_w > base_w) ? (new_total_w - base_w) : 0u;
                const uint32_t target_wc = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
                if (target_wc > tpg->word_count) {
                    const uint32_t add_w = target_wc - tpg->word_count;
                    std::memcpy(tpg->shadow_words + tpg->word_count,
                                dst_base + static_cast<size_t>(base_w + tpg->word_count) * 4u,
                                static_cast<size_t>(add_w) * 4u);
                    std::memcpy(tpg->gpu_words + tpg->word_count, tpg->shadow_words + tpg->word_count,
                                static_cast<size_t>(add_w) * 4u);
                    std::memset(tpg->shadow_flags + tpg->word_count, 0, add_w);
                    tpg->word_count = target_wc;
                    tpg->block_hash.valid = false;
                }
            }
        }
        std::vector<uint32_t>().swap(e.shadow_words);
        std::vector<uint32_t>().swap(e.gpu_words);
        std::vector<uint8_t>().swap(e.shadow_flags);
        if (new_sz <= kLargeShadowFullRangeMaxBytes) {
            e.EnsureLargeShadowRange(0ull, new_sz, dst_base);
        } else {
            e.EnsureLargeShadowPage(0u, dst_base);
        }
        if (e.large_shadow) {
            e.large_shadow->ExtendInitPageHashes(was_large ? old_sz : 0u, new_sz, dst_base);
        }
    } else {
        if (!e.cpu_no_access || !e.shadow_words.empty()) {
            const uint32_t new_nw = new_sz / 4u;
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            if (new_nw != old_nw) {
                e.shadow_words.resize(new_nw);
                e.gpu_words.resize(new_nw);
                e.shadow_flags.resize(new_nw, 0u);
                if (new_nw > old_nw) {
                    if (use_staged_tail && old_nw == old_sz / 4u) {
                        std::memcpy(e.shadow_words.data() + old_nw, staged_tail.data(),
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    } else {
                        std::memcpy(e.shadow_words.data() + old_nw, dst_base + static_cast<size_t>(old_nw) * 4u,
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    }
                    std::memcpy(e.gpu_words.data() + old_nw, e.shadow_words.data() + old_nw,
                                static_cast<size_t>(new_nw - old_nw) * 4u);
                    e.last_presync_frame = 0u;
                }
            }
        } else if (defer_reloc || use_staged_tail) {
            e.last_presync_frame = cur_frame;
        }
    }
    if (defer_reloc_chained) {
        ChainDeferredGwRelocation(deferred_gw_growths_, eidx, old_off, noff0);
    } else if (in_place_chained) {
        if (use_staged_tail && !staged_tail.empty()) {
            auto& dst_tail = deferred_gw_growths_[static_cast<size_t>(existing_dg_idx)].staged_tail;
            dst_tail.insert(dst_tail.end(), staged_tail.begin(), staged_tail.end());
        }
    } else if (defer_reloc || (in_place && prev_slot_active)) {
        deferred_gw_growths_.push_back(
            {eidx, old_off, noff0, old_sz, old_sz / 4u, defer_reloc, /*is_absorbed_copy=*/false,
             std::move(staged_tail)});
    }

    // Absorb any other GPU-written entries strictly inside (base_gva, base_gva + new_sz) so split-brain
    // overlapping ranges unify into a single coherent GPU buffer.
    uint32_t absorbed = 0;
    bool absorbed_unsynced = false;
    if (!isolated) {
        for (const uint32_t oidx : gpu_written_ssbo_indices_) {
            if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
            if ((o.guest_va - base_gva) + o.size > new_sz && o.size > 65536u) continue;
            const uint64_t rel_off = o.guest_va - base_gva;
            const uint32_t copy_len = (rel_off + o.size <= new_sz) ? o.size : static_cast<uint32_t>(new_sz - rel_off);
            if (o.last_presync_frame != cur_frame) absorbed_unsynced = true;
            if (defer_reloc && overlap_deferred) AdoptDeferredGwCopies(deferred_gw_growths_, oidx, eidx);
            if (o.guest_va >= base_gva + old_sz || o.last_gpu_write_frame >= e.last_gpu_write_frame) {
                if (defer_reloc) {
                    deferred_gw_growths_.push_back(
                        {eidx, o.host_off[0], noff0 + static_cast<size_t>(rel_off), copy_len, copy_len / 4u,
                         /*copy_old_prefix=*/true, /*is_absorbed_copy=*/true, {}});
                } else {
                    ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
                    std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                    ssbo_pool_.FlushCpuRangeNoFence(noff0 + static_cast<size_t>(rel_off), copy_len);
                    flushed_gw_grow = true;
                }
                AbsorbSsboShadowInto(e, rel_off, o, dst_base);
                if (now_large && e.large_shadow && !e.large_shadow->init_page_hashes.empty() && copy_len >= 4u) {
                    const uint32_t p0 = static_cast<uint32_t>(rel_off >> kLargeSsboPageShift);
                    const uint32_t p1 = static_cast<uint32_t>((rel_off + copy_len - 1ull) >> kLargeSsboPageShift);
                    const bool o_has_hashes = o.UsesLargeShadow() && o.large_shadow &&
                                              !o.large_shadow->init_page_hashes.empty() &&
                                              ((rel_off & (kLargeSsboPageBytes - 1ull)) == 0ull);
                    for (uint32_t p = p0; p <= p1 && p < e.large_shadow->init_page_hashes.size(); ++p) {
                        const uint32_t op = p - p0;
                        const uint32_t off_b = p << kLargeSsboPageShift;
                        const uint32_t rem = new_sz - off_b;
                        const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                        const bool full_o_page = o_has_hashes && op < o.large_shadow->init_page_hashes.size() &&
                                                 ((static_cast<uint64_t>(op) << kLargeSsboPageShift) + len_b <= copy_len);
                        if (full_o_page) {
                            e.large_shadow->init_page_hashes[p] = o.large_shadow->init_page_hashes[op];
                            if (p < e.large_shadow->page_gpu_hashes.size()) {
                                if (op < o.large_shadow->page_gpu_hashes.size()) {
                                    e.large_shadow->page_gpu_hashes[p] = o.large_shadow->page_gpu_hashes[op];
                                } else {
                                    e.large_shadow->page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(dst_base + off_b, len_b >> 2);
                                }
                            }
                        } else {
                            e.large_shadow->init_page_hashes[p] = HashLargeSsboPageBytes(dst_base + off_b, len_b);
                            if (p < e.large_shadow->page_gpu_hashes.size()) {
                                e.large_shadow->page_gpu_hashes[p] = ComputeSsboBlockDigestCpu(dst_base + off_b, len_b >> 2);
                            }
                        }
                    }
                }
            }
            ssbo_relocs_.push_back({o.host_va[0], o.size, nhva0 + rel_off, static_cast<uint32_t>(new_sz - rel_off)});
            for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = noff0 + rel;
                    p.entry_idx = eidx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            for (auto& pc : pending_cb_splice_pieces_) {
                if (pc.entry_idx == oidx) {
                    pc.entry_idx = eidx;
                    pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            if (!o.xfb_only) e.xfb_only = false;
            e.cpu_read_tier |= o.cpu_read_tier;
            e.tex_alias_sync |= o.tex_alias_sync;
            e.feedback_osc_locked |= o.feedback_osc_locked;
            if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, new_sz);
                if (o_min < e.gpu_dirty_min_off) e.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                if (o_max > e.gpu_dirty_max_off) e.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
            }
            if (o.last_gpu_write_frame > e.last_gpu_write_frame) {
                e.last_gpu_write_frame = o.last_gpu_write_frame;
                e.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                e.first_gpu_write_pass = o.first_gpu_write_pass;
            } else if (o.last_gpu_write_frame == e.last_gpu_write_frame) {
                if (o.first_gpu_write_cs_idx < e.first_gpu_write_cs_idx) {
                    e.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                }
                if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                    (e.last_gpu_write_cs_idx == UINT32_MAX || o.last_gpu_write_cs_idx > e.last_gpu_write_cs_idx)) {
                    e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                }
                if (o.first_gpu_write_pass < e.first_gpu_write_pass) {
                    e.first_gpu_write_pass = o.first_gpu_write_pass;
                }
            }
            if (e.last_gpu_write_frame == cur_frame) {
                MarkGwWrittenThisFrame(eidx, cur_frame, e.first_gpu_write_pass);
            }
            RetireSsboVersion(o);
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
            ++absorbed;
        }
    }

    if (flushed_gw_grow) ssbo_pool_.FlushCpuFence();

    if (!in_place_any && old_psz > 0u) {
        retired_ssbo_slices_.push_back({old_off, old_psz, cur_frame});
        if (old_hva1 != 0) retired_ssbo_slices_.push_back({old_off1, old_psz, cur_frame});
    }

    if (absorbed > 0u) {
        if (absorbed_unsynced) e.last_presync_frame = 0u;
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
    }
    EvictContainedRoSsbos(base_gva, new_sz, nhva0, cur_frame, eidx);

    // The allocator may have evicted owners while reserving the new slice.
    if (isolated && !all_gw_ranges_dirty_ && pos < all_gw_ranges_.size() &&
        all_gw_ranges_[pos].entry_idx == eidx) {
        auto& r = all_gw_ranges_[pos];
        const uint64_t first_new_page = (r.end + 0xffffull) & ~0xffffull;
        r.hva = nhva0;
        r.end = r.prefix_max_end = base_gva + new_sz;
        r.xfb_only = e.xfb_only;
        all_gw_max_e_ = std::max(all_gw_max_e_, r.end);
        AddGwBloomPages(first_new_page, r.end);
        gpu_written_dirty_ = true;
        gpu_written_valid_until_ = 0u;
    } else {
        ReplaceGwOwners(eidx, absorbed, true);
    }
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    BumpSsboGwAddEpoch(ssbo_entries_[eidx].guest_va, ssbo_entries_[eidx].guest_va + ssbo_entries_[eidx].size);
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    ssbo_entries_[eidx].entry_gen = NextSsboEntryGen();
    static uint32_t s_grow_gw_logs = 0;
    storage_timing_.grows_ns += platform::NowNs() - grow_begin;
    // Newly grown or absorbed address ranges may hold brand-new CPU-read query headers (e.g.
    // 8-byte BLAS compacted sizes merged into a larger buffer): re-arm warmup strict-sync probes.
    ssbo_entries_[eidx].gw_drain_count = 0u;
    if (s_grow_gw_logs < 16u) {
        ++s_grow_gw_logs;
        platform::Log("ssbo_pool: grew gw gva=0x%llx %u->%u bytes (absorbed=%u)",
                      static_cast<unsigned long long>(base_gva), old_sz, new_sz, absorbed);
    }
    return true;
}

uint64_t ParallelRecorder::ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva,
                                                 uint32_t want_sz, bool is_written,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 uint32_t* out_sz, TranslateSpanFn translate_span,
                                                 bool defer_gw_sync, bool exact_size, bool is_xfb,
                                                 bool explicit_nvn, bool mark_clamped_ro,
                                                 uint32_t write_pass) {
    if (ssbo_gva < 0x100000ull || !fastmem_base || !translate_va) return 0ull;
    const uint32_t min_sz = (exact_size || explicit_nvn) ? 4u : 256u;
    if (want_sz < min_sz) want_sz = min_sz;
    const uint32_t max_ssbo_sz = is_written ? (64u * 1024u * 1024u) : (256u * 1024u * 1024u);
    if (want_sz > max_ssbo_sz) want_sz = max_ssbo_sz;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);

    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    auto copy_span_no_unpack = [&](uint8_t* dst_p, uint64_t cpu_off, uint32_t n) {
        if (n >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu_off, n, dst_p, n,
                (n >= 262144u) ? pfor_ssbo : nullptr, (n >= 262144u) ? this : nullptr);
            if (rp != dst_p) std::memcpy(dst_p, rp, n);
        } else {
            std::memcpy(dst_p, fastmem_base + cpu_off, n);
        }
    };
    auto copy_guest_pages = [&](uint8_t* dst, uint64_t gva, uint32_t sz,
                                bool skip_all_holes = false,
                                uint32_t* out_mapped = nullptr) -> uint32_t {
        constexpr uint32_t kRoMaxHoleRun = 256u * 1024u;
        uint32_t done = 0;
        uint32_t mapped = 0;
        uint32_t unmapped_run = 0;
        if (translate_span != nullptr) {
            while (done < sz) {
                uint64_t contig = 0;
                const uint64_t cpu = translate_span(gva + done, &contig, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t page_rem = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                    const uint32_t skip = (sz - done < page_rem) ? (sz - done) : page_rem;
                    if (!skip_all_holes && unmapped_run + skip > kRoMaxHoleRun) break;
                    std::memset(dst + done, 0, skip);
                    done += skip;
                    unmapped_run += skip;
                    continue;
                }
                unmapped_run = 0;
                const uint32_t take = (sz - done < contig) ? (sz - done) : static_cast<uint32_t>(contig);
                copy_span_no_unpack(dst + done, cpu, take);
                done += take;
                mapped += take;
            }
            if (out_mapped) *out_mapped = mapped;
            return done;
        }
        while (done < sz) {
            const uint64_t pg_gva = gva + done;
            const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(pg_gva & 0xFFFu);
            const uint32_t chunk0 = (sz - done < pg_rem) ? (sz - done) : pg_rem;
            const uint64_t run_cpu = translate_va(pg_gva, user);
            if (run_cpu < 0x100000ull || run_cpu >= 0x4000000000ull) {
                if (!skip_all_holes && unmapped_run + chunk0 > kRoMaxHoleRun) break;
                std::memset(dst + done, 0, chunk0);
                done += chunk0;
                unmapped_run += chunk0;
                continue;
            }
            unmapped_run = 0;
            uint32_t run_len = chunk0;
            while (done + run_len < sz) {
                const uint64_t next_gva = gva + done + run_len;
                const uint32_t rem = sz - done - run_len;
                const uint32_t nchunk = (rem < 0x1000u) ? rem : 0x1000u;
                const uint64_t next_cpu = translate_va(next_gva, user);
                if (next_cpu != run_cpu + run_len) break;
                run_len += nchunk;
            }
            copy_span_no_unpack(dst + done, run_cpu, run_len);
            done += run_len;
            mapped += run_len;
        }
        if (out_mapped) *out_mapped = mapped;
        return done;
    };

    const uint32_t fslot = cur_slot_ & 1u;
    auto refresh_ro_entry = [&](PersistentSsboEntry& e, size_t /*idx*/) {
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        if (e.host_va[1] == 0 && e.size < 2u * 1024u * 1024u && e.pool_sz > 0u) {
            uint64_t off1 = 0;
            if (ssbo_alloc_.Alloc(e.pool_sz, 256u, &off1)) {
                if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off1), e.pool_sz)) {
                    e.host_va[1] = ssbo_pool_.GpuBase() + off1;
                    e.host_off[1] = static_cast<size_t>(off1);
                    std::memcpy(ssbo_pool_.MappedBase() + off1, ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    ssbo_pool_.FlushCpuRange(static_cast<size_t>(off1), e.size);
                    e.last_upload_frame[1] = e.last_upload_frame[0];
                } else {
                    ssbo_alloc_.Free(off1, e.pool_sz);
                }
            }
        }
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
        const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
        const bool use_dp = HasDirtyPageTracking() &&
                            (e.last_checked_frame != 0u) &&
                            (e.last_checked_frame + dp_win >= cur_frame) &&
                            (e.last_upload_frame[cur_s] != 0u);
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
        uint8_t* next_ptr = pool_base + e.host_off[next_s];
        // Bounded COW for small single-buffered RO SSBOs (<= 256 KiB) when prev_slot is in flight.
        // Larger single-buffered RO SSBOs use parallel dirty-page StageSsboDelta to avoid multi-MiB
        // single-threaded memcpy stalls and full-frame ssbo_relocs_ scans on render_thread.
        bool cow_direct = false;
        if (!dbl && e.pool_sz > 0u && e.pool_sz <= 262144u &&
            !PollSlotFence(fslot ^ 1u) && e.last_used_frame + 1u >= cur_frame) {
            uint64_t check_contig = 0ull;
            const uint64_t check_cpu = translate_span ? translate_span(e.guest_va, &check_contig, user)
                                                      : translate_va(e.guest_va, user);
            const bool likely_dirty =
                (check_cpu >= 0x100000ull && check_cpu < 0x4000000000ull) &&
                (!use_dp || IsDirtyPageRange(check_cpu, std::min<uint64_t>(e.size, check_contig ? check_contig : e.size)));
            if (likely_dirty) {
                const BackingKey bkey{check_cpu, static_cast<uint32_t>(cur_tlb_epoch_), e.size,
                                      translate_span != nullptr && check_contig < e.size};
                const uint32_t vidx = mem_versions_.RegisterOrUpdate(
                    e.guest_va, e.size, bkey, e.host_off[cur_s], e.pool_sz, VisibilityClass::GpuOnly);
                uint64_t cow_off = 0ull;
                if (vidx != UINT32_MAX && ssbo_alloc_.Alloc(e.pool_sz, 256u, &cow_off)) {
                    if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(cow_off), e.pool_sz) &&
                        mem_versions_.TryReserveCow(vidx, e.host_off[cur_s], e.pool_sz,
                                                    cow_off, e.pool_sz, fslot ^ 1u, slot_gen_[fslot ^ 1u])) {
                        const uint64_t old_hva = e.host_va[cur_s];
                        const uint64_t new_hva = ssbo_pool_.GpuBase() + cow_off;
                        std::memcpy(pool_base + cow_off, cur_ptr, e.size);
                        ssbo_pool_.FlushCpuRange(static_cast<size_t>(cow_off), e.size);
                        e.host_off[cur_s] = static_cast<size_t>(cow_off);
                        e.host_va[cur_s] = new_hva;
                        cur_ptr = pool_base + cow_off;
                        next_ptr = pool_base + cow_off;
                        ssbo_relocs_.push_back({old_hva, e.size, new_hva, e.size});
                        cow_direct = true;
                    } else {
                        ssbo_alloc_.Free(cow_off, e.pool_sz);
                    }
                }
            }
        }
        uint32_t copied_b = 0;
        uint32_t done = 0;
        const uint64_t tlb_ep = cur_tlb_epoch_;
        while (done < e.size) {
            uint64_t contig = 0;
            uint64_t cpu = 0;
            if (done == 0u && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep) {
                cpu = e.cached_cpu_va;
                contig = e.cached_contig;
            } else if (translate_span != nullptr) {
                cpu = translate_span(e.guest_va + done, &contig, user);
                if (done == 0u && tlb_ep != 0ull) {
                    e.cached_cpu_va = cpu;
                    e.cached_contig = contig;
                    e.cached_tlb_epoch = tlb_ep;
                }
            } else {
                cpu = translate_va(e.guest_va + done, user);
                contig = 0x1000u - static_cast<uint32_t>((e.guest_va + done) & 0xFFFu);
            }
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                done += step;
                continue;
            }
            const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
            if (use_dp && !IsDirtyPageRange(cpu, take)) {
                done += take;
                continue;
            }
            if (!use_dp && take >= 262144u) {
                constexpr uint32_t kParChunk = 65536u;
                const uint32_t nchunks = (take + kParChunk - 1u) / kParChunk;
                struct RoRefCtx {
                    ParallelRecorder* self;
                    const uint8_t* fastmem;
                    const uint8_t* cur_ptr;
                    uint8_t* next_ptr;
                    size_t host_off_cur;
                    uint64_t cpu;
                    uint32_t done;
                    uint32_t take;
                    bool dbl;
                    bool cow_direct;
                    bool force_copy;
                    std::atomic<uint32_t> copied{0};
                } rctx{this, fastmem_base, cur_ptr, next_ptr, e.host_off[cur_s], cpu, done, take, dbl, cow_direct,
                       (e.last_upload_frame[cur_s] == 0u), {0}};
                RunParallelFor(
                    nchunks,
                    [](uint32_t c0, uint32_t c1, uint32_t wid, void* u) {
                        auto* rc = static_cast<RoRefCtx*>(u);
                        const uint32_t widx = wid & (kMaxWorkers - 1u);
                        uint32_t local_cp = 0;
                        for (uint32_t ci = c0; ci < c1; ++ci) {
                            const uint32_t off0 = ci * kParChunk;
                            const uint32_t off1 = (off0 + kParChunk < rc->take) ? (off0 + kParChunk) : rc->take;
                            uint32_t off = off0;
                            while (off < off1) {
                                const uint64_t caddr = rc->cpu + off;
                                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                                const uint32_t pg = (off1 - off < pg_rem) ? (off1 - off) : pg_rem;
                                if (rc->force_copy ||
                                    std::memcmp(rc->cur_ptr + rc->done + off, rc->fastmem + caddr, pg) != 0) {
                                    if (rc->cow_direct) {
                                        std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                        rc->self->ssbo_pool_.FlushCpuRangeNoFence(
                                            static_cast<size_t>(rc->next_ptr - rc->self->ssbo_pool_.MappedBase()) + rc->done + off, pg);
                                    } else {
                                        if (rc->dbl) {
                                            std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                            rc->self->ssbo_pool_.FlushCpuRangeNoFence(
                                                static_cast<size_t>(rc->next_ptr - rc->self->ssbo_pool_.MappedBase()) + rc->done + off, pg);
                                        }
                                        rc->self->StageSsboDelta(widx, rc->host_off_cur + rc->done + off,
                                                                 rc->fastmem + caddr, pg);
                                    }
                                    local_cp += pg;
                                }
                                off += pg;
                            }
                        }
                        if (local_cp) { rc->self->ssbo_pool_.FlushCpuFence(); rc->copied.fetch_add(local_cp, std::memory_order_relaxed); }
                    },
                    &rctx);
                copied_b += rctx.copied.load(std::memory_order_relaxed);
                done += take;
                continue;
            }
            uint32_t off = 0;
            while (off < take) {
                const uint64_t caddr = cpu + off;
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                if (use_dp && !IsDirtyPage(caddr)) {
                    const uint32_t dp_rem = cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                    const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                    off += (skip < take - off) ? skip : (take - off);
                    continue;
                }
                if (e.last_upload_frame[cur_s] == 0u ||
                    std::memcmp(cur_ptr + done + off, fastmem_base + caddr, pg) != 0) {
                    if (cow_direct) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                    } else if (dbl) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                        ssbo_pool_.FlushCpuRangeNoFence(e.host_off[next_s] + done + off, pg);
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    } else {
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    }
                    copied_b += pg;
                }
                off += pg;
            }
            done += take;
        }
        if (copied_b > 0u) {
            if (cow_direct || dbl) ssbo_pool_.FlushCpuFence();
            ssbo_copy_bytes_ += copied_b;
            e.active_slot = static_cast<uint8_t>(next_s);
            e.last_upload_frame[next_s] = cur_frame;
            if (dbl) e.last_upload_frame[cur_s] = cur_frame;
            e.clean_streak = 0;
        } else {
            ssbo_skip_bytes_ += e.size;
            if (e.clean_streak < 1000u) ++e.clean_streak;
        }
        e.last_checked_frame = cur_frame;
    };

    if (ssbo_hash_.empty()) ssbo_hash_.assign(kSsboCacheBuckets, -1);
    uint64_t h = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = ssbo_hash_[slot];
        if (idx < 0) break;
        auto& e = ssbo_entries_[static_cast<size_t>(idx)];
        if (e.guest_va == ssbo_gva) {
            e.last_used_frame = cur_frame;
            if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                gpu_written_dirty_ = true;
            }
            bool ro_overlaps_inner_gw = false;
            if (!is_written && !e.gpu_written && !gpu_written_ssbo_indices_.empty()) {
                const uint32_t chk_want = (!exact_size && want_sz > 4u * 1024u * 1024u)
                                              ? (4u * 1024u * 1024u) : want_sz;
                const uint32_t ro_chk_sz = (chk_want > e.size) ? chk_want : e.size;
                RefreshAllGwRanges();
                if (OverlapsAllGwRanges(ssbo_gva, ro_chk_sz)) {
                    size_t lo = 0, hi = all_gw_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                        else hi = mid;
                    }
                    // A cached reader may start inside a newer writer and end
                    // beyond it. Let the covering owner below grow over its tail.
                    if (lo != 0u && all_gw_ranges_[lo - 1u].prefix_max_end > ssbo_gva) break;
                    for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                        const auto& r = all_gw_ranges_[ri];
                        if (r.gva >= ssbo_gva + ro_chk_sz) break;
                        const auto& o = ssbo_entries_[r.entry_idx];
                        if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                        if ((o.guest_va - ssbo_gva) + o.size <= max_ssbo_sz) {
                            ro_overlaps_inner_gw = true;
                            break;
                        }
                    }
                }
            }
            if ((is_written || ro_overlaps_inner_gw) && !e.gpu_written) {
                const uint32_t uidx = static_cast<uint32_t>(idx);
                const uint32_t orig_ro_sz = e.size;
                const uint32_t eff_want = (ro_overlaps_inner_gw && !exact_size && want_sz > 4u * 1024u * 1024u)
                                              ? (4u * 1024u * 1024u) : want_sz;
                const uint32_t need_sz = (eff_want > orig_ro_sz) ? eff_want : orig_ro_sz;
                // First check if an earlier GPU-written owner already covers ssbo_gva; if so,
                // unify into that owner instead of creating a duplicate overlapping GW entry.
                if (!gpu_written_ssbo_indices_.empty()) {
                    RefreshAllGwRanges();
                    if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
                        AllGwBloomMayContainPoint(ssbo_gva)) {
                        size_t lo = 0, hi = all_gw_ranges_.size();
                        while (lo < hi) {
                            const size_t mid = (lo + hi) >> 1;
                            if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                            else hi = mid;
                        }
                        for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                            const auto& r = all_gw_ranges_[ri];
                            if (r.gva >= ssbo_gva) break;
                            if (ssbo_gva >= r.end) continue;
                            const uint32_t oidx = r.entry_idx;
                            if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                            auto& owner = ssbo_entries_[oidx];
                            if (!owner.gpu_written || owner.host_va[0] == 0) continue;
                            const uint64_t off = ssbo_gva - owner.guest_va;
                            const uint64_t req_end = off + need_sz;
                            if (req_end > owner.size && req_end <= max_ssbo_sz) {
                                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                                    oidx, static_cast<uint32_t>(req_end), exact_size, translate_span, user);
                                GrowGpuWrittenSsbo(oidx, grow_sz, cur_frame,
                                                   fastmem_base, translate_va, user, translate_span);
                            }
                            auto& owner2 = ssbo_entries_[oidx];
                            if (owner2.gpu_written && owner2.host_va[0] != 0 &&
                                ssbo_gva >= owner2.guest_va &&
                                (ssbo_gva - owner2.guest_va) + want_sz <= owner2.size) {
                                const uint64_t off2 = ssbo_gva - owner2.guest_va;
                                const uint32_t avail2 = static_cast<uint32_t>(owner2.size - off2);
                                // Retire the old RO entry if GrowGpuWrittenSsbo did not already evict it.
                                if (uidx < ssbo_entries_.size() && ssbo_entries_[uidx].guest_va == ssbo_gva &&
                                    !ssbo_entries_[uidx].gpu_written) {
                                    auto& ro = ssbo_entries_[uidx];
                                    ssbo_relocs_.push_back({ro.host_va[0], ro.size, owner2.host_va[0] + off2, avail2});
                                    if (ro.host_va[1] != 0) {
                                        ssbo_relocs_.push_back({ro.host_va[1], ro.size, owner2.host_va[0] + off2, avail2});
                                    }
                                    if (ro.pool_sz > 0u) {
                                        retired_ssbo_slices_.push_back({ro.host_off[0], ro.pool_sz, cur_frame});
                                        if (ro.host_va[1] != 0) retired_ssbo_slices_.push_back({ro.host_off[1], ro.pool_sz, cur_frame});
                                    }
                                    RetireSsboVersion(ro);
                                    ro = {};
                                    free_ssbo_entry_slots_.push_back(uidx);
                                    size_t rw = 0;
                                    for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].in_active_ro) {
                                            ro_ssbo_indices_[rw++] = ri2;
                                        }
                                    }
                                    ro_ssbo_indices_.resize(rw);
                                    size_t lw = 0;
                                    for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = large_ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].size >= 4u * 1024u * 1024u) {
                                            large_ro_ssbo_indices_[lw++] = ri2;
                                        }
                                    }
                                    large_ro_ssbo_indices_.resize(lw);
                                    RebuildSsboHash();
                                    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                                    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
                                    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                                }
                                if (owner2.last_gpu_write_frame != cur_frame) {
                                    owner2.first_gpu_write_cs_idx = UINT32_MAX;
                                    owner2.first_gpu_write_pass = UINT32_MAX;
                                }
                                owner2.last_gpu_write_cs_idx = UINT32_MAX;
                                owner2.last_used_frame = cur_frame;
                                MarkGwWrittenThisFrame(oidx, cur_frame, write_pass);
                                if (owner2.UsesLargeShadow()) {
                                    const uint8_t* pbase = ssbo_pool_.MappedBase() + owner2.host_off[0];
                                    if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                        owner2.EnsureLargeShadowRange(off2, (want_sz < avail2) ? want_sz : avail2, pbase);
                                    } else {
                                        owner2.EnsureLargeShadowPage(static_cast<uint32_t>(off2 >> kLargeSsboPageShift), pbase);
                                    }
                                }
                                if (!defer_gw_sync) {
                                    SyncGpuWrittenEntry(oidx, fastmem_base, translate_va, user, translate_span);
                                }
                                if (out_sz) *out_sz = avail2;
                                return owner2.host_va[0] + off2;
                            }
                            break;
                        }
                    }
                }
                // Preserve latest CPU-uploaded data when promoting a read-only SSBO from slot 1 to slot 0
                // without stalling the overlapped prev_slot fence: swap the active slice into slot 0 and
                // retire the unused slice for reclamation after in-flight GPU work completes.
                if (e.host_va[1] != 0 && e.host_va[0] != 0) {
                    if (e.active_slot != 0u) {
                        std::swap(e.host_va[0], e.host_va[1]);
                        std::swap(e.host_off[0], e.host_off[1]);
                    }
                    if (e.pool_sz > 0u) {
                        retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    e.host_va[1] = 0;
                    e.host_off[1] = 0;
                    e.active_slot = 0u;
                    e.entry_gen = NextSsboEntryGen();
                }
                e.gpu_written = true;
                e.xfb_only = is_written ? is_xfb : true;
                e.in_active_ro = false;
                e.block_hashes.clear();
                gpu_written_ssbo_indices_.push_back(uidx);
                if (e.UsesLargeShadow()) {
                    std::vector<uint32_t>().swap(e.shadow_words);
                    std::vector<uint32_t>().swap(e.gpu_words);
                    std::vector<uint8_t>().swap(e.shadow_flags);
                    if (e.size <= kLargeShadowFullRangeMaxBytes) {
                        e.EnsureLargeShadowRange(0ull, e.size, ssbo_pool_.MappedBase() + e.host_off[0]);
                    } else {
                        e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
                    }
                    if (e.large_shadow) {
                        e.large_shadow->InitPageHashes(ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    }
                } else if (e.shadow_words.empty() && e.size >= 4u) {
                    const uint32_t nw = e.size / 4u;
                    e.shadow_words.resize(nw);
                    std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                    e.gpu_words = e.shadow_words;
                    e.shadow_flags.assign(nw, 0u);
                }
                // Find any existing GW entries overlapped by this promoted entry and absorb them so
                // split-brain overlapping GW entries never coexist.
                uint32_t promo_target_sz = (need_sz > e.size) ? need_sz : e.size;
                bool has_inner_gw = false;
                for (;;) {
                    uint32_t prev_sz = promo_target_sz;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + promo_target_sz) continue;
                        has_inner_gw = true;
                        const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                        if (req > promo_target_sz && req <= max_ssbo_sz) {
                            promo_target_sz = static_cast<uint32_t>(req);
                        }
                    }
                    if (promo_target_sz == prev_sz) break;
                }
                if (promo_target_sz > e.size) {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    }
                    const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                        uidx, promo_target_sz, exact_size || has_inner_gw, translate_span, user);
                    GrowGpuWrittenSsbo(uidx, grow_sz, cur_frame,
                                       fastmem_base, translate_va, user, translate_span);
                } else if (has_inner_gw) {
                    bool inner_prev_slot = false;
                    bool inner_deferred = false;
                    for (const auto& dg : deferred_gw_growths_) {
                        if (dg.entry_idx == uidx) { inner_deferred = true; break; }
                    }
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + ssbo_entries_[uidx].size) continue;
                        if (!inner_deferred) {
                            for (const auto& dg : deferred_gw_growths_) {
                                if (dg.entry_idx == oidx) { inner_deferred = true; break; }
                            }
                        }
                        if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                            (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                            (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                            inner_prev_slot = true;
                        }
                    }
                    const uint32_t prev_slot = cur_slot_ ^ 1u;
                    if ((inner_prev_slot || inner_deferred) &&
                        (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                        ++prof_ssbo_fence_waits_[1];
                        CompleteSlotFence(prev_slot);
                        DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                           cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                           /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                           /*priority_only=*/false,
                                                           /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
                    }
                    if (!deferred_gw_growths_.empty() &&
                        !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                        CommitDeferredGwGrowths();
                    }
                    uint8_t* pool_base = ssbo_pool_.MappedBase();
                    auto& pe = ssbo_entries_[uidx];
                    uint8_t* dst_base = pool_base + pe.host_off[0];
                    uint32_t absorbed_p = 0u;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + pe.size) continue;
                        const uint64_t rel_off = o.guest_va - ssbo_gva;
                        const uint32_t copy_len = (rel_off + o.size <= pe.size)
                            ? o.size : static_cast<uint32_t>(pe.size - rel_off);
                        ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
                        std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                        ssbo_pool_.FlushCpuRangeNoFence(pe.host_off[0] + static_cast<size_t>(rel_off), copy_len);
                        AbsorbSsboShadowInto(pe, rel_off, o, dst_base);
                        ssbo_relocs_.push_back({o.host_va[0], o.size, pe.host_va[0] + rel_off,
                                                static_cast<uint32_t>(pe.size - rel_off)});
                        for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                            if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                                const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                                p.host_off = pe.host_off[0] + rel;
                                p.entry_idx = uidx;
                                p.word_idx = static_cast<uint32_t>(rel >> 2);
                            }
                        }
                        for (auto& pc : pending_cb_splice_pieces_) {
                            if (pc.entry_idx == oidx) {
                                pc.entry_idx = uidx;
                                pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                            }
                        }
                        if (o.pool_sz > 0u) {
                            retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                            if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
                        }
                        if (!o.xfb_only) pe.xfb_only = false;
                        pe.cpu_read_tier |= o.cpu_read_tier;
                        pe.tex_alias_sync |= o.tex_alias_sync;
                        pe.feedback_osc_locked |= o.feedback_osc_locked;
                        // Re-arm warmup strict-sync probes on promoted/absorbed address ranges.
                        pe.gw_drain_count = 0u;
                        if (o.last_presync_frame != cur_frame) pe.last_presync_frame = 0u;
                        if (o.last_rb_enqueued_frame > pe.last_rb_enqueued_frame) pe.last_rb_enqueued_frame = o.last_rb_enqueued_frame;
                        if (o.prev_rb_enqueued_frame > pe.prev_rb_enqueued_frame) pe.prev_rb_enqueued_frame = o.prev_rb_enqueued_frame;
                        if (o.last_dma_copy_rb_frame > pe.last_dma_copy_rb_frame) pe.last_dma_copy_rb_frame = o.last_dma_copy_rb_frame;
                        pe.dma_rb_pending_slots |= o.dma_rb_pending_slots;
                        if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                            const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                            const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, pe.size);
                            if (o_min < pe.gpu_dirty_min_off) pe.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                            if (o_max > pe.gpu_dirty_max_off) pe.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
                        }
                        if (o.last_gpu_write_frame > pe.last_gpu_write_frame) {
                            pe.last_gpu_write_frame = o.last_gpu_write_frame;
                            pe.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                            pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                            pe.first_gpu_write_pass = o.first_gpu_write_pass;
                        } else if (o.last_gpu_write_frame == pe.last_gpu_write_frame) {
                            if (o.first_gpu_write_cs_idx < pe.first_gpu_write_cs_idx) {
                                pe.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                            }
                            if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                                (pe.last_gpu_write_cs_idx == UINT32_MAX ||
                                 o.last_gpu_write_cs_idx > pe.last_gpu_write_cs_idx)) {
                                pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                            }
                            if (o.first_gpu_write_pass < pe.first_gpu_write_pass) {
                                pe.first_gpu_write_pass = o.first_gpu_write_pass;
                            }
                        }
                        if (pe.last_gpu_write_frame == cur_frame) {
                            MarkGwWrittenThisFrame(uidx, cur_frame, pe.first_gpu_write_pass);
                        }
                        RetireSsboVersion(o);
                        o = {};
                        free_ssbo_entry_slots_.push_back(oidx);
                        ++absorbed_p;
                    }
                    if (absorbed_p > 0u) {
                        ssbo_pool_.FlushCpuFence();
                        size_t w = 0;
                        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                            const uint32_t gi = gpu_written_ssbo_indices_[i];
                            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                                ssbo_entries_[gi].gpu_written) {
                                gpu_written_ssbo_indices_[w++] = gi;
                            }
                        }
                        gpu_written_ssbo_indices_.resize(w);
                        RebuildSsboHash();
                        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                    }
                    MarkGpuWrittenDirty();
                    BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + pe.size);
                    EvictContainedRoSsbos(ssbo_gva, pe.size, pe.host_va[0], cur_frame, uidx);
                } else {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    } else {
                        MarkGpuWrittenDirty();
                    }
                    BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + e.size);
                    EvictContainedRoSsbos(ssbo_gva, e.size, e.host_va[0], cur_frame, uidx);
                }
            }
            if (!e.gpu_written && !e.in_active_ro) {
                e.in_active_ro = true;
                ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
                MarkRoSsboRangesDirty();
            }
            if (!e.gpu_written && mark_clamped_ro) {
                e.clamped_ro = true;
            }
            if (e.gpu_written && want_sz > e.size &&
                (is_written || want_sz <= 32u * 1024u * 1024u)) {
                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                    static_cast<uint32_t>(idx), want_sz, exact_size, translate_span, user);
                GrowGpuWrittenSsbo(static_cast<uint32_t>(idx), grow_sz, cur_frame,
                                   fastmem_base, translate_va, user, translate_span);
            }
            if (e.gpu_written && e.UsesLargeShadow()) {
                const uint32_t chk_sz = (want_sz < e.size) ? want_sz : e.size;
                bool any_created = false;
                if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                    if (!e.large_shadow || !e.large_shadow->HasRange(0ull, chk_sz, e.size)) {
                        any_created = EnsureLargeShadowRangeSafe(
                            static_cast<uint32_t>(idx), 0ull, chk_sz, cur_frame,
                            fastmem_base, translate_va, user, translate_span);
                    }
                } else if (!e.large_shadow || !e.large_shadow->FindPage(0u)) {
                    any_created = EnsureLargeShadowPageSafe(
                        static_cast<uint32_t>(idx), 0u, cur_frame,
                        fastmem_base, translate_va, user, translate_span);
                }
                const bool need_init_sync = any_created && e.large_shadow && e.large_shadow->has_pending_init_sync;
                if (((!is_written && any_created && chk_sz <= 65536u && e.last_presync_frame != cur_frame) ||
                     (need_init_sync && e.last_presync_frame == cur_frame))) {
                    SyncLargeShadowSubRange(static_cast<uint32_t>(idx), 0ull, chk_sz,
                                            fastmem_base, translate_va, user,
                                            translate_span, cur_frame);
                }
            }
            if (is_written && e.gpu_written) {
                if (!is_xfb && e.xfb_only) {
                    e.xfb_only = false;
                    MarkGpuWrittenDirty();
                }
                if (e.last_gpu_write_frame != cur_frame) {
                    e.first_gpu_write_cs_idx = UINT32_MAX;
                    e.first_gpu_write_pass = UINT32_MAX;
                }
                e.last_gpu_write_cs_idx = UINT32_MAX;
                MarkGwWrittenThisFrame(static_cast<uint32_t>(idx), cur_frame, write_pass);
                if (!defer_gw_sync) {
                    SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
                }
            } else if (e.gpu_written && !defer_gw_sync && e.last_presync_frame != cur_frame) {
                SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
            }
            const bool grow_dbl = (want_sz < 2u * 1024u * 1024u);
            if (!e.gpu_written && want_sz > e.size) {
                const bool grow_top = (want_sz >= 32u * 1024u * 1024u);
                void* ncpu0 = nullptr; uint64_t nhva0 = 0; size_t noff0 = 0; uint32_t npsz = 0;
                void* ncpu1 = nullptr; uint64_t nhva1 = 0; size_t noff1 = 0; uint32_t npsz1 = 0;
                const bool ok0 = AllocSsboSlice(want_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, grow_top);
                const bool ok1 = ok0 && (!grow_dbl || AllocSsboSlice(want_sz, cur_frame, &ncpu1, &nhva1, &noff1, &npsz1, false));
                if (ok0 && ok1) {
                    if (e.pool_sz > 0u) {
                        if (e.host_va[0] != 0) retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
                        if (e.host_va[1] != 0) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    const uint32_t gslot = grow_dbl ? fslot : 0u;
                    void* dst_cpu = (gslot == 0u) ? ncpu0 : ncpu1;
                    uint32_t grow_mapped = 0u;
                    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(dst_cpu), ssbo_gva, want_sz,
                                                             /*skip_all_holes=*/false, &grow_mapped);
                    if (copied < want_sz) {
                        std::memset(static_cast<uint8_t*>(dst_cpu) + copied, 0, want_sz - copied);
                    }
                    if (grow_dbl) {
                        std::memcpy(gslot == 0u ? ncpu1 : ncpu0, dst_cpu, want_sz);
                        ssbo_pool_.FlushCpuRangeNoFence(gslot == 0u ? noff1 : noff0, want_sz);
                    }
                    ssbo_pool_.FlushCpuRangeNoFence(gslot == 0u ? noff0 : noff1, want_sz);
                    ssbo_pool_.FlushCpuFence();
                    ssbo_copy_bytes_ += grow_mapped;
                    e.host_va[0] = nhva0; e.host_off[0] = noff0;
                    if (grow_dbl) {
                        e.host_va[1] = nhva1; e.host_off[1] = noff1;
                    } else {
                        e.host_va[1] = 0; e.host_off[1] = 0;
                    }
                    const uint32_t prev_sz = e.size;
                    RetireSsboVersion(e);
                    e.size = want_sz;
                    e.gw_active_size = 0u;
                    e.shrink_streak = 0u;
                    e.pool_sz = npsz;
                    if (prev_sz < 4u * 1024u * 1024u && want_sz >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
                    }
                    e.active_slot = static_cast<uint8_t>(gslot);
                    e.last_upload_frame[gslot] = cur_frame;
                    e.last_upload_frame[gslot ^ 1u] = grow_dbl ? cur_frame : 0u;
                    e.clean_streak = 0;
                    e.last_checked_frame = cur_frame;
                } else if (ok0 && !ok1) {
                    ssbo_alloc_.Free(noff0, npsz);
                }
            } else if (!e.gpu_written && e.last_checked_frame != cur_frame) {
                refresh_ro_entry(e, static_cast<size_t>(idx));
            }
            const uint32_t ret_s = e.gpu_written ? 0u : ((e.host_va[e.active_slot] != 0) ? e.active_slot : 0u);
            if (out_sz) *out_sz = e.size;
            return e.host_va[ret_s];
        }
        slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
    }

    // Sub-range aliasing for GPU-written SSBOs: when multiple bindings address nearby offsets inside
    // the same GPU-written buffer (e.g. indirect-args table at +0x00, +0xC0, +0x100, +0x140 with
    // unsized default 64 KiB), alias into the covering GPU-written slot so writers & readers stay coherent.
    // Keep adjacent non-overlapping ranges independent.
    if (!gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayContainPoint(ssbo_gva)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            // Only an unsized pointer may use the available prefix of the default
            // 64 KiB probe. An explicit view needs its full range, including the tail.
            const bool default_probe = !exact_size && !explicit_nvn && want_sz == 65536u;
            size_t best_fit_ri = SIZE_MAX;
            uint64_t best_fit_span = UINT64_MAX;
            size_t best_grow_ri = SIZE_MAX;
            uint64_t best_grow_span = UINT64_MAX;
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva > ssbo_gva) break;
                if (ssbo_gva >= r.end) continue;
                const uint32_t gidx = r.entry_idx;
                const auto& e = ssbo_entries_[gidx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    const uint64_t span_sz = e.size;
                    if (avail >= want_sz || (default_probe && off < 4096u && avail >= 256u)) {
                        if (span_sz < best_fit_span ||
                            (span_sz == best_fit_span && e.guest_va == ssbo_gva &&
                             best_fit_ri != SIZE_MAX && ssbo_entries_[all_gw_ranges_[best_fit_ri].entry_idx].guest_va != ssbo_gva)) {
                            best_fit_span = span_sz;
                            best_fit_ri = ri;
                        }
                    } else if (span_sz < best_grow_span) {
                        best_grow_span = span_sz;
                        best_grow_ri = ri;
                    }
                }
            }
            const size_t chosen_ri = (best_fit_ri != SIZE_MAX) ? best_fit_ri : best_grow_ri;
            for (size_t ri = chosen_ri; ri < all_gw_ranges_.size(); ++ri) {
                if (ri != chosen_ri) break;
                const auto& r = all_gw_ranges_[ri];
                const uint32_t gidx = r.entry_idx;
                auto& e = ssbo_entries_[gidx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    if (avail >= want_sz || (default_probe && off < 4096u && avail >= 256u)) {
                        e.last_used_frame = cur_frame;
                        if (!e.in_gw_range && e.size < 4096u) {
                            gpu_written_dirty_ = true;
                        }
                        if (e.UsesLargeShadow()) {
                            bool any_created = false;
                            const uint32_t chk_sz = (want_sz < avail) ? want_sz : avail;
                            if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                any_created = EnsureLargeShadowRangeSafe(
                                    gidx, off, chk_sz, cur_frame, fastmem_base, translate_va, user, translate_span);
                            } else {
                                any_created = EnsureLargeShadowPageSafe(
                                    gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                    fastmem_base, translate_va, user, translate_span);
                            }
                            const bool need_init_sync =
                                any_created && e.large_shadow && e.large_shadow->has_pending_init_sync;
                            if ((!is_written && any_created && chk_sz <= 65536u && e.last_presync_frame != cur_frame) ||
                                (need_init_sync && e.last_presync_frame == cur_frame)) {
                                SyncLargeShadowSubRange(gidx, off, chk_sz, fastmem_base, translate_va, user,
                                                        translate_span, cur_frame);
                            }
                        }
                        if (is_written) {
                            if (!is_xfb && e.xfb_only) {
                                e.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (e.last_gpu_write_frame != cur_frame) {
                                e.first_gpu_write_cs_idx = UINT32_MAX;
                                e.last_gpu_write_cs_idx = UINT32_MAX;
                                e.first_gpu_write_pass = UINT32_MAX;
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame, write_pass);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                        } else if (!defer_gw_sync && e.last_presync_frame != cur_frame) {
                            SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                        }
                        if (out_sz) *out_sz = avail;
                        return e.host_va[0] + off;
                    }
                    // A straddling writer would split the previous owner, forcing
                    // repeated relocation and readback on subsequent wider views.
                    // Grow with geometric headroom (capped by kMaxShadow, next GW neighbor,
                    // and mapped contiguous guest span) so incremental appends relocate O(log N) times,
                    // while still allowing growth up to max_ssbo_sz to avoid split-brain duplicates.
                    const uint64_t grow_limit = static_cast<uint64_t>(max_ssbo_sz);
                    if (is_written && off + want_sz <= grow_limit) {
                        const uint32_t min_need = static_cast<uint32_t>(off) + want_sz;
                        uint32_t target_sz = min_need;
                        if (!exact_size && min_need < StorageSpan::kMaxShadow) {
                            uint32_t geo = (e.size < 2048u) ? 4096u : (e.size * 2u);
                            if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
                            if (geo > target_sz) {
                                uint32_t cap = geo;
                                if (ri + 1u < all_gw_ranges_.size() && all_gw_ranges_[ri + 1u].gva > e.guest_va) {
                                    const uint64_t gap = all_gw_ranges_[ri + 1u].gva - e.guest_va;
                                    if (gap < cap) cap = static_cast<uint32_t>(gap);
                                }
                                if (cap > target_sz && translate_span != nullptr) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(e.guest_va, &cg, user);
                                    if (cva >= 0x100000ull && cva < 0x4000000000ull && cg < cap) {
                                        cap = static_cast<uint32_t>(cg);
                                    }
                                }
                                if (cap > target_sz) target_sz = cap;
                            }
                        }
                        uint32_t grow_sz = target_sz;
                        StorageSpan joined{e.guest_va, target_sz};
                        if (ExpandStorageSpanFast(joined)) {
                            grow_sz = joined.bytes;
                        }
                        if (GrowGpuWrittenSsbo(gidx, grow_sz, cur_frame, fastmem_base,
                                               translate_va, user, translate_span)) {
                            auto& owner = ssbo_entries_[gidx];
                            if (!is_xfb && owner.xfb_only) {
                                owner.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (owner.last_gpu_write_frame != cur_frame) {
                                owner.first_gpu_write_cs_idx = UINT32_MAX;
                                owner.last_gpu_write_cs_idx = UINT32_MAX;
                                owner.first_gpu_write_pass = UINT32_MAX;
                            }
                            owner.last_used_frame = cur_frame;
                            if (owner.UsesLargeShadow()) {
                                const uint32_t avail_g = static_cast<uint32_t>(owner.size - off);
                                const uint32_t chk_sz = (want_sz < avail_g) ? want_sz : avail_g;
                                if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                    if (!owner.large_shadow || !owner.large_shadow->HasRange(off, chk_sz, owner.size)) {
                                        EnsureLargeShadowRangeSafe(
                                            gidx, off, chk_sz, cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    }
                                } else if (!owner.large_shadow ||
                                           !owner.large_shadow->FindPage(static_cast<uint32_t>(off >> kLargeSsboPageShift))) {
                                    EnsureLargeShadowPageSafe(
                                        gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                        fastmem_base, translate_va, user, translate_span);
                                }
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame, write_pass);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                            if (out_sz) *out_sz = static_cast<uint32_t>(owner.size - off);
                            return owner.host_va[0] + off;
                        }
                    } else if (!is_written) {
                        // Read-only binding straddling the tail of a live GPU-written SSBO:
                        // never fall through to allocate a disjoint stale RO copy from guest RAM.
                        // Grow the covering GW owner across mapped tail bytes (without marking it
                        // written this frame), or alias its resident tail when unmapped/capped.
                        uint64_t req_end = off + static_cast<uint64_t>(want_sz);
                        if (!exact_size && want_sz > 4u * 1024u * 1024u && e.size < 4u * 1024u * 1024u) {
                            const uint64_t ro_cap = std::max<uint64_t>(e.size, off + 4ull * 1024u * 1024u);
                            if (req_end > ro_cap) req_end = ro_cap;
                        }
                        if (req_end > grow_limit) req_end = grow_limit;
                        if (!exact_size && req_end > e.size && translate_span != nullptr) {
                            uint64_t mapped_tail = 0;
                            const uint64_t need_tail = req_end - e.size;
                            while (mapped_tail < need_tail) {
                                uint64_t cg = 0;
                                const uint64_t cva = translate_span(e.guest_va + e.size + mapped_tail, &cg, user);
                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
                                mapped_tail += cg;
                            }
                            if (mapped_tail < need_tail) {
                                req_end = static_cast<uint64_t>(e.size) + mapped_tail;
                            }
                        }
                        bool ro_grew = false;
                        if (req_end > e.size && req_end <= grow_limit) {
                            ro_grew = GrowGpuWrittenSsbo(gidx, static_cast<uint32_t>(req_end), cur_frame,
                                                         fastmem_base, translate_va, user, translate_span);
                        }
                        auto& owner = ssbo_entries_[gidx];
                        if (owner.gpu_written && owner.host_va[0] != 0 &&
                            ssbo_gva >= owner.guest_va && ssbo_gva < owner.guest_va + owner.size) {
                            const uint64_t off2 = ssbo_gva - owner.guest_va;
                            const uint32_t avail2 = static_cast<uint32_t>(owner.size - off2);
                            if (ro_grew || avail2 >= want_sz || (!exact_size && avail2 >= 256u)) {
                                owner.last_used_frame = cur_frame;
                                if (!owner.in_gw_range && owner.size < 4096u) {
                                    gpu_written_dirty_ = true;
                                }
                                if (owner.UsesLargeShadow()) {
                                    bool any_created = false;
                                    const uint32_t chk_sz = (want_sz < avail2) ? want_sz : avail2;
                                    if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                                        any_created = EnsureLargeShadowRangeSafe(
                                            gidx, off2, chk_sz, cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    } else {
                                        any_created = EnsureLargeShadowPageSafe(
                                            gidx, static_cast<uint32_t>(off2 >> kLargeSsboPageShift), cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    }
                                    const bool need_init_sync =
                                        any_created && owner.large_shadow && owner.large_shadow->has_pending_init_sync;
                                    if ((any_created && chk_sz <= 65536u && owner.last_presync_frame != cur_frame) ||
                                        (need_init_sync && owner.last_presync_frame == cur_frame)) {
                                        SyncLargeShadowSubRange(gidx, off2, chk_sz, fastmem_base, translate_va, user,
                                                                translate_span, cur_frame);
                                    }
                                }
                                if (!defer_gw_sync && owner.last_presync_frame != cur_frame) {
                                    SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                                }
                                if (out_sz) *out_sz = avail2;
                                return owner.host_va[0] + off2;
                            }
                        }
                    }
                }
            }
        }
    }

    // Use the same range for the large-pool reuse decision and head unification.
    const uint32_t ro_overlap_size = !is_written && !exact_size && !explicit_nvn
        ? std::min(want_sz, 4u * 1024u * 1024u) : want_sz;
    // Sub-range aliasing for read-only pools (e.g. multiple table pointers inside one 200+ MiB guest pool):
    // reuse the covering large RO entry at +offset instead of duplicating hundreds of MiB in ssbo_pool_.
    if (!is_written) {
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            auto& e = ssbo_entries_[ridx];
            if (e.gpu_written || e.size < 4u * 1024u * 1024u) continue;
            if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                const uint64_t off = ssbo_gva - e.guest_va;
                const uint32_t avail = static_cast<uint32_t>(e.size - off);
                const uint32_t min_accept = (e.clamped_ro || mark_clamped_ro || want_sz >= 64u * 1024u * 1024u)
                                                ? std::min<uint32_t>(want_sz, 16u * 1024u * 1024u)
                                                : want_sz;
                if (avail >= min_accept ||
                    (want_sz >= 256u * 1024u * 1024u && avail >= 64u * 1024u * 1024u)) {
                    // A writer inside this view leaves the larger RO pool alive.
                    // Use the refreshed index above and let the view absorb it below.
                    if (!gpu_written_ssbo_indices_.empty() && OverlapsAllGwRanges(ssbo_gva, ro_overlap_size)) break;
                    e.last_used_frame = cur_frame;
                    if (mark_clamped_ro) e.clamped_ro = true;
                    if (!e.in_active_ro) {
                        e.in_active_ro = true;
                        ro_ssbo_indices_.push_back(ridx);
                    }
                    if (e.last_checked_frame != cur_frame) {
                        refresh_ro_entry(e, ridx);
                    }
                    const uint32_t ret_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                    if (out_sz) *out_sz = avail;
                    return e.host_va[ret_s] + off;
                }
            }
        }
    }

    // Keep adjacent <= 64 KiB unsized GPU-written SSBOs (including tightly packed 0x40/0xC0 indirect-draw
    // entries) strictly disjoint so gpu_written_ranges_ and shadow_words readbacks never cross-write.
    // Explicitly sized GPU writes (e.g. Maxwell3D Transform Feedback target buffers) must never be truncated
    // below their hardware-specified byte size; they unify overlapping sub-entries via contained_gw below.
    if (is_written && !exact_size && !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva + want_sz > all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayOverlap(ssbo_gva, want_sz)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva >= ssbo_gva + want_sz) break;
                if (r.end <= ssbo_gva) continue;
                auto& e = ssbo_entries_[r.entry_idx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (e.size <= 65536u && e.guest_va < ssbo_gva && ssbo_gva < e.guest_va + e.size) {
                    const uint32_t new_sz = static_cast<uint32_t>(ssbo_gva - e.guest_va) & ~3u;
                    if (new_sz >= 16u) {
                        RetireSsboVersion(e);
                        e.size = new_sz;
                        e.gw_active_size = 0u;
                        e.shrink_streak = 0u;
                        if (e.shadow_words.size() > new_sz / 4u) {
                            e.shadow_words.resize(new_sz / 4u);
                            if (e.gpu_words.size() > new_sz / 4u) {
                                e.gpu_words.resize(new_sz / 4u);
                            }
                            if (e.shadow_flags.size() > new_sz / 4u) {
                                e.shadow_flags.resize(new_sz / 4u);
                            }
                        }
                        MarkGpuWrittenDirty();
                    }
                } else if (want_sz <= 65536u && e.guest_va > ssbo_gva && e.guest_va < ssbo_gva + want_sz) {
                    const uint32_t clamped = static_cast<uint32_t>(e.guest_va - ssbo_gva) & ~3u;
                    if (clamped >= 16u) {
                        want_sz = clamped;
                    }
                }
            }
        }
    }

    // When allocating a large (> 64 KiB) or explicitly sized GPU-written buffer that encloses existing
    // smaller GPU-written entries, absorb them into the new unified slice (expanding exact_size spans to
    // cover any overlapping entry tail so zero live GPU-written bytes are truncated).
    std::vector<uint32_t> contained_gw;
    const bool try_ro_head_unify = (!is_written && !gpu_written_ssbo_indices_.empty());
    if (((is_written && (want_sz > 65536u || exact_size)) || try_ro_head_unify) &&
        !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (OverlapsAllGwRanges(ssbo_gva, ro_overlap_size)) {
            uint32_t unify_sz = ro_overlap_size;
            if (is_written && exact_size) {
                StorageSpan span{ssbo_gva, unify_sz};
                if (ExpandStorageSpanFast(span) && span.bytes > unify_sz) {
                    unify_sz = (span.bytes <= max_ssbo_sz) ? span.bytes : max_ssbo_sz;
                }
            }
            // Expand unify_sz across any tail-overlapping GW entries up to max_ssbo_sz (or clamp
            // non-exact probed spans at the neighbor boundary if unifying would exceed max_ssbo_sz)
            // so two GPU-written entries never overlap in guest VA space and RO bindings starting
            // right before a live GW entry (e.g. BVH header +0x000 before +0x180 nodes) unify with it.
            bool ro_can_unify = true;
            for (;;) {
                const uint32_t prev_want = unify_sz;
                size_t lo = 0, hi = all_gw_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                    const auto& r = all_gw_ranges_[ri];
                    if (r.gva >= ssbo_gva + unify_sz) break;
                    const auto& o = ssbo_entries_[r.entry_idx];
                    if (!o.gpu_written || o.host_va[0] == 0) continue;
                    const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                    if (req > unify_sz) {
                        if (req <= max_ssbo_sz) {
                            unify_sz = static_cast<uint32_t>(req);
                        } else if (try_ro_head_unify) {
                            ro_can_unify = false;
                            break;
                        } else if (!exact_size && o.guest_va > ssbo_gva) {
                            const uint32_t clamped = static_cast<uint32_t>(o.guest_va - ssbo_gva) & ~3u;
                            if (clamped >= 256u) unify_sz = clamped;
                            break;
                        }
                    }
                }
                if (!ro_can_unify || unify_sz == prev_want) break;
            }
            if (ro_can_unify) {
                size_t lo = 0, hi = all_gw_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                    const auto& r = all_gw_ranges_[ri];
                    if (r.gva >= ssbo_gva + unify_sz) break;
                    const uint32_t gidx = r.entry_idx;
                    const auto& o = ssbo_entries_[gidx];
                    if (!o.gpu_written || o.host_va[0] == 0) continue;
                    if (o.guest_va > ssbo_gva && o.guest_va < ssbo_gva + unify_sz &&
                        (exact_size || o.size <= 65536u || (o.guest_va - ssbo_gva) + o.size <= unify_sz)) {
                        contained_gw.push_back(gidx);
                    }
                }
                if (!contained_gw.empty() || is_written) {
                    want_sz = unify_sz;
                }
            }
        }
        if (!contained_gw.empty()) {
            bool contained_prev_slot = false;
            bool contained_deferred = false;
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                if (!contained_deferred) {
                    for (const auto& dg : deferred_gw_growths_) {
                        if (dg.entry_idx == oidx) { contained_deferred = true; break; }
                    }
                }
                const auto& o = ssbo_entries_[oidx];
                if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                    (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                    (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                    contained_prev_slot = true;
                }
            }
            const uint32_t prev_slot = cur_slot_ ^ 1u;
            if ((contained_prev_slot || contained_deferred) &&
                (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                ++prof_ssbo_fence_waits_[2];
                CompleteSlotFence(prev_slot);
                DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                   cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                   /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                   /*priority_only=*/false,
                                                   /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
            }
            if (!deferred_gw_growths_.empty() &&
                !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                CommitDeferredGwGrowths();
            }
        }
    }

    // Not found: allocate persistent slice from coalescing free-list + LRU SsboArena.
    if (!is_written) {
        const uint64_t check_cpu = translate_va(ssbo_gva, user);
        if (check_cpu < 0x100000ull || check_cpu >= 0x4000000000ull) {
            return 0ull;
        }
    }
    const bool make_gw = is_written || !contained_gw.empty();
    const uint32_t alloc_sz = (want_sz < 256u) ? 256u : want_sz;
    const bool dbl_buf = (!make_gw && want_sz < 2u * 1024u * 1024u);
    const bool top_down = (!make_gw && alloc_sz >= 32u * 1024u * 1024u);
    const size_t live_entries = ssbo_entries_.size() - free_ssbo_entry_slots_.size();
    // Byte pressure is handled at frame start and on allocation failure.
    if (live_entries * 2u >= kSsboCacheBuckets - 128u) {
        EvictColdRoSsbos(cur_frame, 16u * 1024u * 1024u);
    }
    void* cpu_ptr0 = nullptr; uint64_t hva0 = 0; size_t off0 = 0; uint32_t psz = 0;
    if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down)) {
        const size_t need_bytes = dbl_buf ? (static_cast<size_t>(alloc_sz) * 2u + 512u)
                                          : (static_cast<size_t>(alloc_sz) + 256u);
        platform::Log("ssbo_pool: RESET used=%.1f MiB need=%.1f MiB cap=%.1f MiB entries=%zu (gva=0x%llx sz=%u)",
                      static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                      static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0),
                      ssbo_entries_.size() - free_ssbo_entry_slots_.size(),
                      static_cast<unsigned long long>(ssbo_gva), want_sz);
        ResetSsboPoolSafe(fastmem_base, translate_va, user);
        contained_gw.clear();
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down)) {
            return 0ull;
        }
    }
    void* cpu_ptr1 = cpu_ptr0; uint64_t hva1 = hva0; size_t off1 = off0; uint32_t psz1 = 0;
    if (dbl_buf) {
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr1, &hva1, &off1, &psz1)) {
            cpu_ptr1 = cpu_ptr0;
            hva1 = hva0;
            off1 = off0;
        }
    }
    if (want_sz >= 2u * 1024u * 1024u) {
        static uint32_t s_big_ssbo_logs = 0;
        if (s_big_ssbo_logs < 16u) {
            ++s_big_ssbo_logs;
            platform::Log("ssbo_pool: alloc big gva=0x%llx sz=%.2f MiB wr=%d dbl=%d used=%.1f/%.1f MiB",
                          static_cast<unsigned long long>(ssbo_gva),
                          static_cast<double>(want_sz) / (1024.0 * 1024.0),
                          is_written ? 1 : 0, (hva1 != hva0) ? 1 : 0,
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    const uint32_t init_s = (hva1 != hva0) ? fslot : 0u;
    void* active_cpu = (init_s == 0u) ? cpu_ptr0 : cpu_ptr1;
    uint32_t mapped_bytes = 0u;
    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(active_cpu), ssbo_gva, want_sz,
                                             /*skip_all_holes=*/make_gw, &mapped_bytes);
    if (copied < alloc_sz) {
        std::memset(static_cast<uint8_t*>(active_cpu) + copied, 0, alloc_sz - copied);
    }
    if (cpu_ptr1 != cpu_ptr0) {
        std::memcpy(init_s == 0u ? cpu_ptr1 : cpu_ptr0, active_cpu, alloc_sz);
        ssbo_pool_.FlushCpuRangeNoFence(init_s == 0u ? off1 : off0, alloc_sz);
    }
    ssbo_pool_.FlushCpuRangeNoFence(init_s == 0u ? off0 : off1, alloc_sz);
    ssbo_pool_.FlushCpuFence();
    ssbo_copy_bytes_ += mapped_bytes;
    if (mapped_bytes == 0 && !is_written) {
        ssbo_alloc_.Free(off0, psz);
        if (hva1 != hva0) ssbo_alloc_.Free(off1, psz1);
        return 0ull;
    }
    std::vector<uint64_t> init_large_hashes;
    std::vector<SsboBlockDigest> init_gpu_digests;
    if (make_gw && want_sz > 524288u) {
        const uint32_t num_pages = (want_sz + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
        init_large_hashes.resize(num_pages);
        const bool track_gpu = (num_pages <= kMaxFullHashLargePages);
        if (track_gpu) init_gpu_digests.resize(num_pages);
        const auto* init_b = static_cast<const uint8_t*>(active_cpu);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t off_b = p << kLargeSsboPageShift;
            const uint32_t rem = want_sz - off_b;
            const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
            init_large_hashes[p] = HashLargeSsboPageBytes(init_b + off_b, len_b);
            if (track_gpu) {
                init_gpu_digests[p] = ComputeSsboBlockDigestCpu(init_b + off_b, len_b >> 2);
            }
        }
    }
    bool contained_gw_unsynced = false;
    if (!contained_gw.empty()) {
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size()) continue;
            const auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.last_presync_frame != cur_frame) contained_gw_unsynced = true;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            const uint32_t copy_len = (rel_off + o.size <= want_sz) ? o.size : static_cast<uint32_t>(want_sz - rel_off);
            ssbo_pool_.InvalidateCpuRange(o.host_off[0], copy_len);
            std::memcpy(static_cast<uint8_t*>(active_cpu) + rel_off, pool_base + o.host_off[0], copy_len);
            ssbo_pool_.FlushCpuRange((init_s == 0u ? off0 : off1) + static_cast<size_t>(rel_off), copy_len);
            ssbo_relocs_.push_back({o.host_va[0], o.size, hva0 + rel_off, static_cast<uint32_t>(want_sz - rel_off)});
            if (!init_large_hashes.empty() && copy_len >= 4u) {
                const uint32_t p0 = static_cast<uint32_t>(rel_off >> kLargeSsboPageShift);
                const uint32_t p1 = static_cast<uint32_t>((rel_off + copy_len - 1ull) >> kLargeSsboPageShift);
                const bool o_has_hashes = o.UsesLargeShadow() && o.large_shadow &&
                                          !o.large_shadow->init_page_hashes.empty() &&
                                          ((rel_off & (kLargeSsboPageBytes - 1ull)) == 0ull);
                const auto* dst_b = static_cast<const uint8_t*>(active_cpu);
                for (uint32_t p = p0; p <= p1 && p < init_large_hashes.size(); ++p) {
                    const uint32_t op = p - p0;
                    const uint32_t off_b = p << kLargeSsboPageShift;
                    const uint32_t rem = want_sz - off_b;
                    const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
                    const bool full_o_page = o_has_hashes && op < o.large_shadow->init_page_hashes.size() &&
                                             ((static_cast<uint64_t>(op) << kLargeSsboPageShift) + len_b <= copy_len);
                    if (full_o_page) {
                        init_large_hashes[p] = o.large_shadow->init_page_hashes[op];
                        if (p < init_gpu_digests.size()) {
                            if (op < o.large_shadow->page_gpu_hashes.size()) {
                                init_gpu_digests[p] = o.large_shadow->page_gpu_hashes[op];
                            } else {
                                init_gpu_digests[p] = ComputeSsboBlockDigestCpu(dst_b + off_b, len_b >> 2);
                            }
                        }
                    } else {
                        init_large_hashes[p] = HashLargeSsboPageBytes(dst_b + off_b, len_b);
                        if (p < init_gpu_digests.size()) {
                            init_gpu_digests[p] = ComputeSsboBlockDigestCpu(dst_b + off_b, len_b >> 2);
                        }
                    }
                }
            }
        }
    }
    PersistentSsboEntry ne{};
    ne.guest_va = ssbo_gva;
    ne.host_va[0] = hva0; ne.host_off[0] = off0;
    if (hva1 != hva0) {
        ne.host_va[1] = hva1; ne.host_off[1] = off1;
    }
    ne.size = want_sz;
    ne.pool_sz = psz;
    ne.entry_gen = NextSsboEntryGen();
    ne.last_upload_frame[init_s] = cur_frame;
    if (hva1 != hva0) ne.last_upload_frame[init_s ^ 1u] = cur_frame;
    ne.last_checked_frame = cur_frame;
    ne.last_used_frame = cur_frame;
    ne.active_slot = static_cast<uint8_t>(init_s);
    ne.gpu_written = make_gw;
    ne.xfb_only = is_written ? is_xfb : (!contained_gw.empty());
    ne.in_active_ro = !make_gw;
    ne.clamped_ro = (!make_gw && (mark_clamped_ro || want_sz >= 64u * 1024u * 1024u));
    if (is_written) {
        ne.last_gpu_write_frame = cur_frame;
        ne.first_gpu_write_pass = write_pass;
        ne.last_presync_frame = contained_gw_unsynced ? 0u : cur_frame;
    } else if (make_gw) {
        ne.last_gpu_write_frame = 0u;
        ne.first_gpu_write_cs_idx = UINT32_MAX;
        ne.last_gpu_write_cs_idx = UINT32_MAX;
        ne.first_gpu_write_pass = UINT32_MAX;
        ne.last_presync_frame = contained_gw_unsynced ? 0u : cur_frame;
    }
    if (make_gw && want_sz >= 4u) {
        if (ne.UsesLargeShadow()) {
            if (want_sz <= kLargeShadowFullRangeMaxBytes) {
                ne.EnsureLargeShadowRange(0ull, want_sz, static_cast<const uint8_t*>(active_cpu));
            } else {
                ne.EnsureLargeShadowPage(0u, static_cast<const uint8_t*>(active_cpu));
            }
            if (ne.large_shadow && !init_large_hashes.empty()) {
                ne.large_shadow->init_page_hashes = std::move(init_large_hashes);
                ne.large_shadow->page_gpu_hashes = std::move(init_gpu_digests);
            }
        } else if (copied >= 4u) {
            const uint32_t nw = ((copied < want_sz) ? copied : want_sz) / 4u;
            ne.shadow_words.resize(nw);
            std::memcpy(ne.shadow_words.data(), active_cpu, nw * 4u);
            ne.gpu_words = ne.shadow_words;
            ne.shadow_flags.assign(nw, 0u);
        }
        if (!contained_gw.empty()) {
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0) continue;
                if (!o.xfb_only) ne.xfb_only = false;
                ne.cpu_read_tier |= o.cpu_read_tier;
                ne.tex_alias_sync |= o.tex_alias_sync;
                ne.feedback_osc_locked |= o.feedback_osc_locked;
                // Re-arm warmup strict-sync probes on newly created entries that absorbed sub-entries.
                ne.gw_drain_count = 0u;
                if (o.last_rb_enqueued_frame > ne.last_rb_enqueued_frame) ne.last_rb_enqueued_frame = o.last_rb_enqueued_frame;
                if (o.prev_rb_enqueued_frame > ne.prev_rb_enqueued_frame) ne.prev_rb_enqueued_frame = o.prev_rb_enqueued_frame;
                if (o.last_dma_copy_rb_frame > ne.last_dma_copy_rb_frame) ne.last_dma_copy_rb_frame = o.last_dma_copy_rb_frame;
                ne.dma_rb_pending_slots |= o.dma_rb_pending_slots;
                const uint64_t rel_off = o.guest_va - ssbo_gva;
                if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                    const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                    const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, want_sz);
                    if (o_min < ne.gpu_dirty_min_off) ne.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                    if (o_max > ne.gpu_dirty_max_off) ne.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
                }
                if (o.last_gpu_write_frame > ne.last_gpu_write_frame) {
                    ne.last_gpu_write_frame = o.last_gpu_write_frame;
                    ne.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                    ne.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                    ne.first_gpu_write_pass = o.first_gpu_write_pass;
                } else if (o.last_gpu_write_frame == ne.last_gpu_write_frame) {
                    if (o.first_gpu_write_cs_idx < ne.first_gpu_write_cs_idx) {
                        ne.first_gpu_write_cs_idx = o.first_gpu_write_cs_idx;
                    }
                    if (o.last_gpu_write_cs_idx != UINT32_MAX &&
                        (ne.last_gpu_write_cs_idx == UINT32_MAX || o.last_gpu_write_cs_idx > ne.last_gpu_write_cs_idx)) {
                        ne.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                    }
                    if (o.first_gpu_write_pass < ne.first_gpu_write_pass) {
                        ne.first_gpu_write_pass = o.first_gpu_write_pass;
                    }
                }
                AbsorbSsboShadowInto(ne, rel_off, o, static_cast<const uint8_t*>(active_cpu));
            }
        }
    }
    if (ne.xfb_only) any_xfb_ssbo_ = true;
    const bool mark_new_gw_written = is_written || (make_gw && ne.last_gpu_write_frame == cur_frame);
    const uint32_t new_write_pass = is_written ? std::min(write_pass, ne.first_gpu_write_pass) : ne.first_gpu_write_pass;
    const uint32_t new_idx = AllocSsboEntrySlot(std::move(ne));
    if (!make_gw) {
        ro_ssbo_indices_.push_back(new_idx);
        if (want_sz >= 4u * 1024u * 1024u) {
            large_ro_ssbo_indices_.push_back(new_idx);
        }
        MarkRoSsboRangesDirty();
    } else {
        gpu_written_ssbo_indices_.push_back(new_idx);
        if (mark_new_gw_written) {
            MarkGwWrittenThisFrame(new_idx, cur_frame, new_write_pass);
        }
        if (contained_gw.empty()) {
            if (!all_gw_ranges_dirty_) {
                InsertGwRangeIncremental(new_idx);
                gpu_written_dirty_ = true;
            } else {
                MarkGpuWrittenDirty();
            }
        }
    }
    if (!contained_gw.empty()) {
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size() || oidx == new_idx) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            for (auto& p : pending_cpu_ssbo_patches_.Groups()) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = off0 + rel;
                    p.entry_idx = new_idx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            for (auto& pc : pending_cb_splice_pieces_) {
                if (pc.entry_idx == oidx) {
                    pc.entry_idx = new_idx;
                    pc.src_in_entry_off += static_cast<uint32_t>(rel_off);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            RetireSsboVersion(o);
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
        }
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
        ReplaceGwOwners(new_idx, contained_gw.size(), false);
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        static uint32_t s_abs_gw_logs = 0;
        if (s_abs_gw_logs < 16u) {
            ++s_abs_gw_logs;
            platform::Log("ssbo_pool: new gw gva=0x%llx sz=%u absorbed %zu sub-entries",
                          static_cast<unsigned long long>(ssbo_gva), want_sz, contained_gw.size());
        }
    } else {
        slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[slot] >= 0) slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[slot] = static_cast<int32_t>(new_idx);
    }
    if (make_gw) {
        BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + want_sz);
        EvictContainedRoSsbos(ssbo_gva, want_sz, hva0, cur_frame, new_idx);
    }
    if (out_sz) *out_sz = want_sz;
    return ssbo_entries_[new_idx].host_va[init_s];
}

bool ParallelRecorder::EnsureLargeShadowPageSafe(uint32_t eidx, uint32_t page_idx, uint32_t cur_frame,
                                                 const uint8_t* fastmem_base,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size()) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0) return false;
    if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
    if (e.large_shadow->FindPage(page_idx) != nullptr) return false;
    const uint8_t* pbase = ssbo_pool_.MappedBase() + e.host_off[0];
    bool created = false;
    if (fastmem_base != nullptr && translate_va != nullptr && e.large_shadow->HasInitPageHash(page_idx)) {
        auto read_span = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
            if (translate_span != nullptr) return translate_span(g, out_c, user);
            *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
            return translate_va(g, user);
        };
        alignas(16) uint8_t tmp[kLargeSsboPageBytes];
        const uint64_t cur_h = HashGuestLargeSsboPageImpl(e.guest_va, e.size, page_idx, fastmem_base, read_span, tmp);
        if (cur_h == e.large_shadow->init_page_hashes[page_idx]) {
            // Guest RAM on this page has never changed since entry creation: seed shadow_words from
            // unmodified guest RAM while keeping gpu_words = live ssbo_pool_ so PreSync/SyncSubRange
            // never overwrite GPU-written data with stale pre-existing guest RAM!
            e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame, tmp);
            return created;
        }
        // Guest RAM genuinely differs from this page's initial hash: materialize the page and mark
        // needs_init_sync so PreSync / SyncLargeShadowSubRange always propagates the CPU writes even
        // if they occurred outside the 2-frame dirty-page ring window.
        LargeSsboPageShadow* pg = e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame);
        if (pg != nullptr && created) {
            pg->needs_init_sync = true;
            e.large_shadow->has_pending_init_sync = true;
        }
        return created;
    }
    e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame,
                               nullptr, e.last_gpu_write_frame != 0u);
    return created;
}

bool ParallelRecorder::EnsureLargeShadowRangeSafe(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                                  uint32_t cur_frame, const uint8_t* fastmem_base,
                                                  uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                  TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || byte_len == 0u) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0 || byte_off >= e.size) return false;
    const uint64_t end = std::min<uint64_t>(e.size, byte_off + byte_len);
    if (end - byte_off > 2097152u) return false;
    const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
    const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
    bool any_created = false;
    for (uint32_t p = p0; p <= p1; ++p) {
        if (e.large_shadow && e.large_shadow->pages.size() >= kMaxLargeShadowPages) break;
        if (EnsureLargeShadowPageSafe(eidx, p, cur_frame, fastmem_base, translate_va, user, translate_span)) {
            any_created = true;
        }
    }
    return any_created;
}

void ParallelRecorder::SyncLargeShadowSubRange(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                               const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t, void*), void* user,
                                               TranslateSpanFn translate_span, uint32_t cur_frame) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va || byte_len < 4u) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || !e.large_shadow || e.host_va[0] == 0 || byte_off >= e.size) return;
    if (e.last_presync_frame == cur_frame && !e.large_shadow->has_pending_init_sync) return;
    const bool use_dp = HasDirtyPageTracking();
    const uint64_t end_b = std::min<uint64_t>(e.size, byte_off + byte_len);
    const uint32_t w0 = static_cast<uint32_t>(byte_off >> 2);
    const uint32_t w1 = static_cast<uint32_t>(end_b >> 2);
    uint32_t w = w0;
    while (w < w1) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (w1 - w < avail_w) ? (w1 - w) : avail_w;
        if (use_dp && !e.large_shadow->has_pending_init_sync &&
            !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        const uint8_t* pptr = fastmem_base + cpu;
        uint32_t k = 0;
        while (k < run_w) {
            const uint32_t wi_base = w + k;
            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
            const uint32_t lrem = kLargeSsboPageWords - lw0;
            const uint32_t chunk_w = (run_w - k < lrem) ? (run_w - k) : lrem;
            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
            if (!pg) {
                k += chunk_w;
                continue;
            }
            const bool force_init = pg->needs_init_sync;
            if (e.last_presync_frame == cur_frame && !force_init) {
                k += chunk_w;
                continue;
            }
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const bool cpu_touched = use_dp &&
                (IsCpuDirtyPage(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPage(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            if (use_dp && !force_init && !cpu_touched) {
                k += chunk_w;
                continue;
            }
            // Without dirty-page tracking (e.g. host .mframe replay or post-grow), a freshly seeded
            // sparse shadow page without init_page_hashes holds live ssbo_pool_ bytes; never clobber
            // it with stale/uncaptured guest RAM.
            if (!use_dp && !force_init && pg->created_frame == cur_frame && !e.large_shadow->HasInitPageHash(page_idx)) {
                k += chunk_w;
                continue;
            }
            const bool cpu_touched_cur = use_dp &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPageCurFrame(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            const bool guard_untracked_gpu =
                (pg->created_frame == cur_frame) &&
                (e.last_gpu_write_frame != 0u) &&
                (e.last_gpu_write_frame + 4u >= cur_frame);
            bool chunk_has_nonzero_cpu = false;
            if (guard_untracked_gpu && !cpu_touched_cur) {
                for (uint32_t j = 0; j < chunk_w; ++j) {
                    const uint32_t lw = lw0 + j;
                    if (lw >= pg->word_count) break;
                    uint32_t gv = 0;
                    std::memcpy(&gv, pptr + static_cast<size_t>(k + j) * 4u, 4);
                    if (gv != 0u && gv != pg->shadow_words[lw]) {
                        chunk_has_nonzero_cpu = true;
                        break;
                    }
                }
            }
            for (uint32_t j = 0; j < chunk_w; ++j) {
                const uint32_t lw = lw0 + j;
                if (lw >= pg->word_count) break;
                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(k + j) * 4u, 4);
                if (gv != pg->shadow_words[lw]) {
                    const uint32_t pv = pg->shadow_words[lw];
                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur && !chunk_has_nonzero_cpu) {
                        pg->shadow_words[lw] = gv;
                        pg->gpu_words[lw] = pv;
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                        continue;
                    }
                    const uint32_t wi = wi_base + j;
                    pg->shadow_words[lw] = gv;
                    if (gv != 0u) {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                    } else {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    }
                    if (ctx_ && ctx_->CmdUpdateBuffer != nullptr) {
                        pending_cpu_ssbo_patches_.Add(
                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                    } else {
                        const size_t poff = e.host_off[0] + static_cast<size_t>(wi) * 4u;
                        std::memcpy(ssbo_pool_.MappedBase() + poff, &gv, 4);
                        ssbo_pool_.FlushCpuRange(poff, 4u);
                        pg->gpu_words[lw] = gv;
                        pg->block_hash.valid = false;
                    }
                }
            }
            if (force_init && lw0 == 0u && chunk_w >= pg->word_count) {
                pg->needs_init_sync = false;
            }
            k += chunk_w;
        }
        w += run_w;
    }
    if (e.large_shadow->has_pending_init_sync) {
        bool any_left = false;
        for (const auto& pg_ptr : e.large_shadow->pages) {
            if (pg_ptr && pg_ptr->needs_init_sync) {
                any_left = true;
                break;
            }
        }
        e.large_shadow->has_pending_init_sync = any_left;
    }
}

bool ParallelRecorder::ExpandStorageSpanFast(StorageSpan& span) const {
    if (!span.bytes || span.bytes > StorageSpan::kMaxShadow) return false;
    if (all_gw_ranges_.empty()) return true;
    const uint64_t base = span.base;
    uint32_t end = span.bytes;
    if (base >= all_gw_max_e_ || base + end <= all_gw_min_g_) return true;
    size_t lo = 0u, hi = all_gw_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (all_gw_ranges_[mid].prefix_max_end <= base) lo = mid + 1u;
        else hi = mid;
    }
    size_t i = lo;
    for (; i < all_gw_ranges_.size() && all_gw_ranges_[i].gva < base; ++i) {
        if (all_gw_ranges_[i].end > base) return false;
    }
    for (; i < all_gw_ranges_.size(); ++i) {
        const auto& r = all_gw_ranges_[i];
        const uint64_t off = r.gva - base;
        if (off >= end) break;
        const uint64_t rsz = r.end - r.gva;
        if (rsz > static_cast<uint64_t>(StorageSpan::kMaxShadow) - off) return false;
        const uint32_t next = static_cast<uint32_t>(off + rsz);
        if (end < next) end = next;
    }
    span.bytes = end;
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

void ParallelRecorder::DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                                          const uint8_t* fastmem_base,
                                                          uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                          void* user,
                                                          TranslateSpanWorkerFn translate_span_ts,
                                                          bool prof_log,
                                                          double fence_ms,
                                                          uint64_t guest_now_ns,
                                                          bool drain_ssbos,
                                                          bool concurrent_guest,
                                                          bool priority_only,
                                                          bool allow_parallel) {
    if (!initialized_ || !fastmem_base || !translate_va || slot >= kFramesInFlight) return;
    std::lock_guard<std::mutex> drain_lk(ssbo_drain_mtx_);
    // A storage enlargement can drain the previous slot during compute
    // resolution. Invalidate provisional geometry reads before mutating RAM.
    readback_revision_.fetch_add(1, std::memory_order_release);
    const uint64_t trb0 = prof_log ? platform::NowNs() : 0ull;
    uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
    // A completed writeback changes the guest's next index/vertex view.
    // The sealed dirty table remains visible as the next frame's predecessor; under concurrent_guest
    // Guest CPU Frame F+1 writes into live_dp = dirty_ring_[(cur_didx + 1) & 3].
    // Only treat CPU dirty bits from tables strictly AFTER `slot`'s own frame as newer post-slot
    // CPU writes: when async fence polling drains `slot` before the next frame seals, `cur_didx`
    // still equals `slot_dirty_ring_idx_[slot]` (which holds `slot`'s pre-dispatch CPU clears/inits).
    const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_acquire) & 3u;
    const uint32_t slot_didx = slot_dirty_ring_idx_[slot].load(std::memory_order_acquire);
    auto* written = use_dirty_ring_ ? dirty_ring_[cur_didx] : guest_dirty_pages_;
    const bool same_slot_dp = use_dirty_ring_ && (slot_didx == cur_didx);
    const uint8_t* post_dp0 = use_dirty_ring_
        ? (same_slot_dp ? nullptr : dirty_ring_[cur_didx])
        : guest_dirty_pages_;
    const uint8_t* post_dp1 = use_dirty_ring_
        ? dirty_ring_[(cur_didx + 1u) & 3u]
        : nullptr;
    auto is_page_cpu_dirty_post_prev = [&](uint64_t page) -> bool {
        const size_t idx_p = static_cast<size_t>(page & cpu::kDirtyPageMask);
        if (post_dp0 != nullptr &&
            (__atomic_load_n(&post_dp0[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        if (post_dp1 != nullptr && post_dp1 != post_dp0 &&
            (__atomic_load_n(&post_dp1[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        return false;
    };
    const bool full_gpu_rb_ready = !priority_only || PollSlotReadbacks(slot);
    if (full_gpu_rb_ready) {
        if (copy_readback_.MappedBase() != nullptr && !pending_copy_readback_[slot].empty()) {
            size_t cr_min_off = SIZE_MAX;
            size_t cr_max_end = 0u;
            for (const auto& cr : pending_copy_readback_[slot]) {
                const size_t cr_sz = static_cast<size_t>(cr.rows) * static_cast<size_t>(cr.row_bytes);
                if (cr.buf_off < cr_min_off) cr_min_off = cr.buf_off;
                if (static_cast<size_t>(cr.buf_off) + cr_sz > cr_max_end) {
                    cr_max_end = static_cast<size_t>(cr.buf_off) + cr_sz;
                }
            }
            if (cr_max_end > cr_min_off) {
                copy_readback_.InvalidateCpuRange(cr_min_off, cr_max_end - cr_min_off);
            }
            for (const auto& cr : pending_copy_readback_[slot]) {
                const uint8_t* src = copy_readback_.MappedBase() + cr.buf_off;
                auto mark_rb_pages = [&](uint64_t cpu_va, uint32_t bytes) {
                    if (cr.gpu_rb_mark_only != 0u) {
                        cpu::MarkGuestGpuReadbackPages(written, cpu_va, bytes);
                    } else {
                        cpu::MarkGuestDirtyPages(written, cpu_va, bytes);
                    }
                };
                if (cr.block_height > 0u) {
                    // Swizzle linear GPU readback pixels into Tegra/Switch 2 block-linear layout in guest RAM
                    // (writes only valid 16B texel sectors for y < cr.rows, preserving any tail/padding bytes).
                    const uint32_t bh = cr.block_height;
                    const uint32_t gobs_x = (cr.row_bytes + 63u) >> 6;
                    const size_t block_stride = static_cast<size_t>(bh) * 512u;
                    const bool mw_gob = (cr.maxwell_gob != 0u);
                    uint64_t cache_gva = 0ull, cache_end = 0ull, cache_cva = 0ull;
                    auto write_bl_bytes = [&](uint64_t dst_gva, const uint8_t* data, uint32_t len) {
                        uint32_t done = 0u;
                        while (done < len) {
                            const uint64_t cur_gva = dst_gva + done;
                            if (cur_gva < cache_gva || cur_gva >= cache_end) {
                                uint64_t contig = 0ull;
                                uint64_t c = 0ull;
                                if (translate_span_ts != nullptr) {
                                    c = translate_span_ts(cur_gva, &contig, 0u, user);
                                } else {
                                    c = translate_va(cur_gva, user);
                                    contig = 0x1000ull - (cur_gva & 0xFFFull);
                                }
                                if (c >= 0x100000ull && c < 0x4000000000ull && contig > 0ull) {
                                    const uint64_t max_c = 0x4000000000ull - c;
                                    cache_gva = cur_gva;
                                    cache_end = cur_gva + ((contig < max_c) ? contig : max_c);
                                    cache_cva = c;
                                } else {
                                    cache_gva = cur_gva;
                                    cache_end = (cur_gva & ~0xFFFull) + 0x1000ull;
                                    cache_cva = 0ull;
                                }
                            }
                            const uint64_t avail = cache_end - cur_gva;
                            const uint32_t rem = len - done;
                            const uint32_t chunk = (avail > 0ull && avail < rem) ? static_cast<uint32_t>(avail) : rem;
                            if (cache_cva != 0ull) {
                                const uint64_t c = cache_cva + (cur_gva - cache_gva);
                                std::memcpy(fastmem_mut + c, data + done, chunk);
                                mark_rb_pages(c, chunk);
                            }
                            done += (chunk > 0u) ? chunk : rem;
                        }
                    };
                    for (uint32_t y = 0u; y < cr.rows; ++y, src += cr.row_bytes) {
                        const uint32_t gob_y = y >> 3;
                        const uint32_t in_gob_y = y & 7u;
                        const uint32_t block_y = gob_y / bh;
                        const uint32_t in_block_y = gob_y % bh;
                        const size_t row_block_base =
                            static_cast<size_t>(block_y) * gobs_x * block_stride +
                            static_cast<size_t>(in_block_y) * 512u;
                        for (uint32_t x = 0u; x < cr.row_bytes; x += 16u) {
                            const uint32_t gob_x = x >> 6;
                            const uint32_t in_gob_x = x & 63u;
                            const size_t dst_off =
                                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                                TegraIntraGobOffset(in_gob_x, in_gob_y, mw_gob);
                            const uint32_t take = (cr.row_bytes - x < 16u) ? (cr.row_bytes - x) : 16u;
                            write_bl_bytes(cr.guest_va + dst_off, src + x, take);
                        }
                    }
                    continue;
                }
                for (uint32_t y = 0; y < cr.rows; ++y, src += cr.row_bytes) {
                    const int64_t row_delta = static_cast<int64_t>(y) * static_cast<int64_t>(cr.pitch);
                    uint64_t row_gva = cr.guest_va;
                    if (row_delta >= 0) {
                        if (UINT64_MAX - row_gva < static_cast<uint64_t>(row_delta)) continue;
                        row_gva += static_cast<uint64_t>(row_delta);
                    } else {
                        const uint64_t mag = static_cast<uint64_t>(-(row_delta + 1)) + 1ull;
                        if (row_gva < mag || row_gva - mag < 0x100000ull) continue;
                        row_gva -= mag;
                    }
                    uint32_t done = 0u;
                    while (done < cr.row_bytes) {
                        uint64_t contig = 0ull;
                        uint64_t c = 0ull;
                        if (translate_span_ts != nullptr) {
                            c = translate_span_ts(row_gva + done, &contig, 0u, user);
                        } else {
                            c = translate_va(row_gva + done, user);
                            contig = 0x1000ull - ((row_gva + done) & 0xFFFull);
                        }
                        const uint32_t rem = cr.row_bytes - done;
                        const uint32_t chunk = (contig > 0ull && contig < rem) ? static_cast<uint32_t>(contig) : rem;
                        if (c >= 0x100000ull && c < 0x4000000000ull &&
                            static_cast<uint64_t>(chunk) <= 0x4000000000ull - c) {
                            if (cr.d24_from_f32 != 0u && (done & 3u) == 0u && (chunk & 3u) == 0u) {
                                const uint32_t nw = chunk >> 2;
                                for (uint32_t wi = 0u; wi < nw; ++wi) {
                                    float fv = 0.0f;
                                    std::memcpy(&fv, src + done + static_cast<size_t>(wi) * 4u, 4u);
                                    double dv = static_cast<double>(fv);
                                    if (!(dv >= 0.0)) dv = 0.0;
                                    if (dv > 1.0) dv = 1.0;
                                    const uint32_t d24 = static_cast<uint32_t>(dv * 16777215.0 + 0.5) & 0xFFFFFFu;
                                    std::memcpy(fastmem_mut + c + static_cast<size_t>(wi) * 4u, &d24, 4u);
                                }
                            } else {
                                std::memcpy(fastmem_mut + c, src + done, chunk);
                            }
                            mark_rb_pages(c, chunk);
                        }
                        done += (chunk > 0u) ? chunk : rem;
                    }
                }
            }
        }
        pending_copy_readback_[slot].clear();
    }
    const bool drain_occ = full_gpu_rb_ready || slot_occ_ready_at_mid_rb_[slot].load(std::memory_order_acquire);
    if (drain_occ) {
        if (!pending_occ_queries_[slot].empty()) {
            const uint32_t inv_qslots = (slot_occ_qslots_[slot] > 0u && slot_occ_qslots_[slot] <= kMaxOccQueries)
                                            ? slot_occ_qslots_[slot]
                                            : kMaxOccQueries;
            const uint64_t ts_ns = (guest_now_ns != 0ull) ? guest_now_ns : platform::NowNs();
            const uint64_t* occ_pairs = nullptr;
            if (slot_occ_direct_pool_[slot] && full_gpu_rb_ready &&
                occ_query_pools_[slot] != VK_NULL_HANDLE && ctx_->GetQueryPoolResults != nullptr) {
                std::memset(occ_host_results_, 0, static_cast<size_t>(inv_qslots) * 16u);
                (void)ctx_->GetQueryPoolResults(
                    ctx_->device, occ_query_pools_[slot], 0u, inv_qslots,
                    static_cast<size_t>(inv_qslots) * 16u, occ_host_results_, 16u,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
                occ_pairs = occ_host_results_;
            } else {
                occ_readback_buf_.InvalidateCpuRange(
                    static_cast<size_t>(slot) * kOccReadbackSlotBytes,
                    static_cast<size_t>(inv_qslots) * 16u);
                const uint8_t* occ_base = occ_readback_buf_.MappedBase();
                occ_pairs = (occ_base != nullptr)
                                ? reinterpret_cast<const uint64_t*>(
                                      occ_base + static_cast<size_t>(slot) * kOccReadbackSlotBytes)
                                : nullptr;
            }
            uint32_t occ_nz = 0u, occ_z = 0u, occ_qslots = 0u, occ_fb = 0u;
#ifdef MARIACHII_HOST_BUILD
            const char* dump_occ_str = std::getenv("MARIACHII_DUMP_OCC");
            const bool dump_occ_env = (dump_occ_str != nullptr);
            const bool dump_occ_all = (dump_occ_str != nullptr && dump_occ_str[0] == 'a');
            uint32_t dump_occ_idx = 0u;
#endif
            uint64_t last_occ_pg_gva = UINT64_MAX;
            uint64_t last_occ_pg_cpu = 0ull;
            uint64_t last_occ_dp_pg = UINT64_MAX;
            for (const auto& q : pending_occ_queries_[slot]) {
                uint64_t total = 0ull;
                if (q.overflow) {
                    total = q.span_count;
                    ++occ_fb;
                } else if (q.slot_count > 0u && occ_pairs != nullptr) {
                    occ_qslots += q.slot_count;
                    bool any_unavail = false;
                    for (uint32_t k = 0u; k < q.slot_count; ++k) {
                        const uint32_t qs = q.first_slot + k;
                        if (qs >= kMaxOccQueries || occ_qslot_valid_[slot][qs] == 0u ||
                            occ_pairs[qs * 2u + 1u] == 0ull) {
                            any_unavail = true;
                            total += 1ull;
                        } else {
                            total += occ_pairs[qs * 2u];
                        }
                    }
                    if (any_unavail) {
                        ++occ_fb;
                    }
                }
                if (total > 0ull) ++occ_nz;
                else ++occ_z;
#ifdef MARIACHII_HOST_BUILD
                if (dump_occ_env && (dump_occ_all || dump_occ_idx < 48u || (total == 0ull && q.slot_count > 0u && dump_occ_idx < 120u))) {
                    const uint64_t raw_c = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u] : 0ull;
                    const uint64_t raw_a = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u + 1u] : 0ull;
                    platform::Log("DUMP_OCC q[%u] va=0x%llx qslot=%u+%u sp=%u ovf=%u raw=(%llu,a=%llu) total=%llu",
                                  dump_occ_idx, static_cast<unsigned long long>(q.guest_va),
                                  q.first_slot, q.slot_count, q.span_count, q.overflow ? 1u : 0u,
                                  static_cast<unsigned long long>(raw_c),
                                  static_cast<unsigned long long>(raw_a),
                                  static_cast<unsigned long long>(total));
                }
                ++dump_occ_idx;
#endif
                const uint64_t q_pg = q.guest_va & ~0xFFFull;
                const uint64_t q_off = q.guest_va & 0xFFFull;
                uint64_t c = 0ull;
                if (q_pg == last_occ_pg_gva && last_occ_pg_cpu != 0ull) {
                    c = last_occ_pg_cpu + q_off;
                } else {
                    c = translate_va(q.guest_va, user);
                    if (c >= 0x100000ull && c < 0x4000000000ull && (c & 0xFFFull) == q_off) {
                        last_occ_pg_gva = q_pg;
                        last_occ_pg_cpu = c - q_off;
                    }
                }
                if (c >= 0x100000ull && c < 0x4000000000ull) {
                    const uint32_t q_len = q.long_report ? 16u : 4u;
                    const uint64_t dp0 = c >> cpu::kDirtyPageShift;
                    const uint64_t dp1 = (c + q_len - 1u) >> cpu::kDirtyPageShift;
                    if (dp0 != last_occ_dp_pg || dp1 != dp0) {
                        cpu::MarkGuestDirtyPages(written, c, q_len);
                        last_occ_dp_pg = dp1;
                    }
                    if (q.long_report) {
                        const uint64_t rep[2] = {total, ts_ns};
                        std::memcpy(fastmem_mut + c, rep, sizeof(rep));
                    } else {
                        const uint32_t v32 = static_cast<uint32_t>(total);
                        std::memcpy(fastmem_mut + c, &v32, sizeof(v32));
                    }
                }
            }
            if (prof_log
#ifdef MARIACHII_HOST_BUILD
                || dump_occ_env
#endif
            ) {
                platform::Log("PROF_LIVE_OCC f=%llu: queries=%zu qslots=%u nonzero=%u zero=%u fallback=%u",
                              static_cast<unsigned long long>(wsi_frames_presented_),
                              pending_occ_queries_[slot].size(), occ_qslots, occ_nz, occ_z, occ_fb);
            }
            pending_occ_queries_[slot].clear();
        }
        slot_occ_qslots_[slot] = 0u;
        slot_occ_ready_at_mid_rb_[slot].store(false, std::memory_order_release);
        slot_occ_direct_pool_[slot] = false;
    }
    if (!drain_ssbos) {
        return;
    }
    bool force_flush_all_deferred = false;
    if (!priority_only) {
        ReclaimCompletedSlotMemory(slot);
        if (capture_reads_ != nullptr || flush_deferred_gpu_only_) {
            force_flush_all_deferred = true;
            flush_deferred_gpu_only_ = false;
            EnqueueDeferredGpuOnlyReadbacks(slot);
        }
    }
    auto& rb_list = pending_ssbo_readback_[slot];
    if (rb_list.empty()) {
        pending_ssbo_has_cpu_visible_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
        if (priority_only) {
            ReclaimCompletedSlotMemory(slot);
        }
        last_rb_hash_skipped_blocks_ = 0u;
        last_rb_hash_checked_blocks_ = 0u;
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (n=0 kb=0 dirty_e=0 dirty_w=0) gw_ranges=%zu bloom_all=%d",
                          fence_ms, gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    if (priority_only && !pending_ssbo_has_cpu_visible_[slot] &&
        !pending_ssbo_has_prev_frame_read_[slot] && !pending_ssbo_has_dma_rb_[slot]) {
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (priority_skip n=%zu) gw_ranges=%zu bloom_all=%d",
                          fence_ms, rb_list.size(), gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    const bool map_epoch_changed =
        (pending_rb_map_epoch_[slot] != 0u &&
         pending_rb_map_epoch_[slot] != static_cast<uint32_t>(cur_tlb_epoch_));
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t n_rb = rb_list.size();
    // Mid-frame priority_only drains run before end-of-frame ssbo_hash_pipe_ completes.
    const bool use_gpu_hash = (!priority_only &&
                               ssbo_hash_job_count_[slot] > 0u &&
                               ssbo_hash_meta_[slot].size() == n_rb &&
                               ssbo_hash_buf_.MappedBase() != nullptr);
    if (use_gpu_hash) {
        ssbo_hash_buf_.InvalidateCpuRange(
            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase,
            static_cast<size_t>(ssbo_hash_job_count_[slot]) * 16u);
    }
    const uint32_t* hash_digests = use_gpu_hash
        ? reinterpret_cast<const uint32_t*>(ssbo_hash_buf_.MappedBase() +
                                            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase)
        : nullptr;
    auto is_cpu_visible_entry = [&](const PersistentSsboEntry& e) -> bool {
        return e.gpu_written && e.host_va[0] != 0 && !e.cpu_no_access && e.last_eff_vis_cpu_visible;
    };
    const uint32_t mid_max_cs =
        (priority_only && slot_has_mid_frame_cpu_rb_[slot].load(std::memory_order_acquire))
            ? slot_mid_rb_max_cs_[slot]
            : UINT32_MAX;
    auto is_priority_entry = [&](uint32_t idx) -> bool {
        if (idx >= ssbo_entries_.size()) return false;
        const auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.cpu_no_access) return false;
        // Explicit GPU->CPU DmaBufferCopy readbacks must never drain mid-frame before the copy
        // finishes, and must ALWAYS drain once full_gpu_rb_ready is true before any NVN fence
        // semaphore is signaled to the guest CPU.
        if ((e.dma_rb_pending_slots & static_cast<uint8_t>(1u << slot)) != 0u) {
            return full_gpu_rb_ready;
        }
        const bool prev_frame_entry = (e.cpu_read_tier & SsboReadWatcher::kTierPrevFrame) != 0u;
        if ((e.last_eff_vis_cpu_visible || prev_frame_entry) &&
            (full_gpu_rb_ready || (!e.UsesLargeShadow() && e.size <= 65536u))) {
            return true;
        }
        if (e.UsesLargeShadow()) {
            return full_gpu_rb_ready && e.tex_alias_sync && e.tex_alias_hi_off > e.tex_alias_lo_off;
        }
        // When a mid-frame CPU-visible readback cut is active, also drain all small (<= 16 KiB)
        // compute-written SSBOs whose last GPU write already completed before the mid-frame event cut.
        if (mid_max_cs != UINT32_MAX && e.size <= 16384u && !e.xfb_only &&
            e.last_gpu_write_cs_idx != UINT32_MAX && e.last_gpu_write_cs_idx <= mid_max_cs) {
            return true;
        }
        return false;
    };
    auto resolve_deferred_rb = [&](uint32_t idx, size_t cur_off, uint32_t cur_nw,
                                   size_t* out_off, uint32_t* out_nw) {
        *out_off = cur_off;
        *out_nw = cur_nw;
        if (deferred_gw_growths_.empty()) return;
        for (const auto& dg : deferred_gw_growths_) {
            if (dg.entry_idx == idx && !dg.is_absorbed_copy) {
                *out_off = dg.old_off;
                if (dg.old_words < cur_nw) *out_nw = dg.old_words;
                return;
            }
        }
    };
    uint64_t total_words = 0;
    uint64_t dirty_chunk_words = 0;
    uint64_t checked_blocks = 0;
    uint64_t skipped_blocks = 0;
    uint64_t lazy_pg_skipped_blocks = 0;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    rb_chunks_.clear();
    constexpr uint32_t kRbChunkWords = 8192u; // 32 KiB chunks aligned to 64B shadow_flags lines
    for (uint32_t rpos = 0; rpos < static_cast<uint32_t>(n_rb); ++rpos) {
        const uint32_t idx = rb_list[rpos];
        if (idx >= ssbo_entries_.size()) continue;
        if (priority_only && !is_priority_entry(idx)) continue;
        auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0) continue;
        // Guard copy-back against guest VA remap/unmap since submission (including older deferred
        // GPU-only entries enqueued on a newer slot): never read or write unmapped/remapped fastmem!
        const bool entry_epoch_stale =
            map_epoch_changed || (cur_tlb_epoch_ != 0ull && e.cached_tlb_epoch != cur_tlb_epoch_);
        const auto& writer = e.writer_map;
        if (writer.bytes) {
            if (!(e.writer_slots & (1u << slot))) continue;
            if (e.cached_meta_epoch != cur_tlb_epoch_) {
                auto current = [&](uint64_t va, uint64_t* n) {
                    return translate_span_ts ? translate_span_ts(va, n, 0u, user) : translate_va(va, user);
                };
                uint64_t span = 0ull;
                const uint64_t cpu = current(e.guest_va, &span);
                if (DescribeSsboWriter(e.guest_va, writer.bytes, cpu, span, current) != writer) continue;
            }
        } else if (entry_epoch_stale && e.cached_cpu_va != 0ull &&
                   translate_va(e.guest_va, user) != e.cached_cpu_va) {
            continue;
        }
        if (e.tex_alias_sync && e.tex_alias_last_frame != 0u &&
            cur_frame > e.tex_alias_last_frame + 60u) {
            e.tex_alias_sync = false;
            e.tex_alias_lo_off = UINT32_MAX;
            e.tex_alias_hi_off = 0u;
        }
        const bool is_dormant_flush =
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 60u < cur_frame);
        const bool large_subrange_alias =
            e.UsesLargeShadow() && e.tex_alias_sync && e.tex_alias_hi_off > e.tex_alias_lo_off;
        const bool lazy_page_skip =
            !force_flush_all_deferred && !is_dormant_flush && (!priority_only || large_subrange_alias) &&
            IsLazyGpuOnlyPageSkipEligible(LazyGpuOnlyState{
                .read_watcher_active = HasActiveReadWatcher(),
                .allow_passive_ovl = passive_overlap_active_,
                .capture_active = capture_reads_ != nullptr,
                .sync_mode = frame_hot_cfg_.sync_mode,
                .readback_preempt = frame_hot_cfg_.readback_preempt,
                .gpu_written = e.gpu_written,
                .host_va0 = e.host_va[0],
                .cpu_no_access = e.cpu_no_access,
                .last_eff_vis_cpu_visible = e.last_eff_vis_cpu_visible,
                .feedback_osc_locked = e.feedback_osc_locked,
                .cpu_read_tier = e.cpu_read_tier,
                .tex_alias_sync = large_subrange_alias ? false : e.tex_alias_sync,
                .last_dma_copy_rb_frame = e.last_dma_copy_rb_frame,
                .size = e.size,
                .gw_drain_count = e.gw_drain_count,
                .last_cpu_write_frame = 0u,
                .cur_frame = cur_frame,
            });
        auto page_is_tex_aliased = [&](uint32_t page_idx) -> bool {
            if (!large_subrange_alias) return false;
            const uint32_t pg_lo = page_idx << kLargeSsboPageShift;
            const uint32_t pg_hi = pg_lo + kLargeSsboPageBytes;
            return pg_hi > e.tex_alias_lo_off && pg_lo < e.tex_alias_hi_off;
        };
        if (e.UsesLargeShadow()) {
            if (!e.large_shadow) continue;
            const uint32_t total_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
            const uint32_t entry_total_words = e.size / 4u;
            if (use_gpu_hash) {
                const auto& hm = ssbo_hash_meta_[slot][rpos];
                if (hm.entry_idx == idx && hm.host_off == e.host_off[0] &&
                    hm.word_count == UINT32_MAX - 1u && hm.block_count == total_pages &&
                    hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                    size_t pcur = 0u;
                    for (uint32_t p = 0u; p < total_pages; ++p) {
                        const uint32_t woff = p << kSsboHashBlockShift;
                        if (woff >= entry_total_words) break;
                        const uint32_t wcnt = (entry_total_words - woff < kLargeSsboPageWords)
                                                  ? (entry_total_words - woff) : kLargeSsboPageWords;
                        if (wcnt == 0u) continue;
                        if ((lazy_page_skip || (priority_only && large_subrange_alias)) &&
                            !page_is_tex_aliased(p) &&
                            (!e.IsPage16kRecentlyCpuDirty(p >> 2u, cur_frame) || priority_only)) {
                            __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                            ++lazy_pg_skipped_blocks;
                            continue;
                        }
                        const uint32_t job_i = hm.first_job + p;
                        const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                        ++checked_blocks;
                        LargeSsboPageShadow* pg = nullptr;
                        while (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx < p) {
                            ++pcur;
                        }
                        if (pcur < e.large_shadow->pages.size() && e.large_shadow->pages[pcur]->page_idx == p) {
                            pg = e.large_shadow->pages[pcur].get();
                            ++pcur;
                        }
                        if (pg != nullptr) {
                            total_words += pg->word_count;
                            const auto& bh = pg->block_hash;
                            if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                                bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                                ++skipped_blocks;
                                continue;
                            }
                            rb_chunks_.push_back({idx, rpos, woff, pg->word_count, job_i, 0u, e.host_off[0]});
                            dirty_chunk_words += pg->word_count;
                        } else {
                            const bool have_pg_hash = (p < e.large_shadow->page_gpu_hashes.size());
                            if (have_pg_hash) {
                                const auto& ph = e.large_shadow->page_gpu_hashes[p];
                                if (ph.valid && ph.h[0] == gh[0] && ph.h[1] == gh[1] &&
                                    ph.h[2] == gh[2] && ph.h[3] == gh[3]) {
                                    ++skipped_blocks;
                                    continue;
                                }
                            }
                            const uint32_t len_b = wcnt * 4u;
                            const SsboBlockDigest zero_dg = ZeroPageSsboBlockDigest(wcnt);
                            const bool known_zero_init =
                                e.large_shadow->HasInitPageHash(p) &&
                                e.large_shadow->init_page_hashes[p] == ZeroPageInitHash(len_b) &&
                                have_pg_hash && e.large_shadow->page_gpu_hashes[p].valid &&
                                e.large_shadow->page_gpu_hashes[p].h[0] == zero_dg.h[0] &&
                                e.large_shadow->page_gpu_hashes[p].h[1] == zero_dg.h[1] &&
                                e.large_shadow->page_gpu_hashes[p].h[2] == zero_dg.h[2] &&
                                e.large_shadow->page_gpu_hashes[p].h[3] == zero_dg.h[3];
                            bool created = false;
                            if (known_zero_init) {
                                pg = e.large_shadow->EnsurePage(p, entry_total_words, nullptr, &created,
                                                                cur_frame, nullptr);
                            } else {
                                alignas(16) uint8_t guest_pg[kLargeSsboPageBytes];
                                std::memset(guest_pg, 0, sizeof(guest_pg));
                                if (fastmem_base != nullptr && (translate_span_ts != nullptr || translate_va != nullptr)) {
                                    auto read_span_rb = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                                        if (translate_span_ts != nullptr) return translate_span_ts(g, out_c, 0u, user);
                                        *out_c = 0x1000ull - (g & 0xFFFull);
                                        return translate_va(g, user);
                                    };
                                    (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span_rb, guest_pg);
                                }
                                pg = e.large_shadow->EnsurePage(p, entry_total_words, nullptr, &created,
                                                                cur_frame, guest_pg);
                            }
                            if (created) ++pcur;
                            if (pg != nullptr && pg->word_count > 0u) {
                                total_words += pg->word_count;
                                rb_chunks_.push_back({idx, rpos, woff, pg->word_count, job_i, 0u, e.host_off[0]});
                                dirty_chunk_words += pg->word_count;
                            }
                        }
                    }
                    continue;
                }
            }
            if (e.large_shadow->pages.empty()) continue;
            const auto& pages = e.large_shadow->pages;
            const uint32_t npages = static_cast<uint32_t>(pages.size());
            bool hash_ok = false;
            uint32_t first_job = 0u;
            if (use_gpu_hash) {
                const auto& hm = ssbo_hash_meta_[slot][rpos];
                if (hm.entry_idx == idx && hm.host_off == e.host_off[0] &&
                    hm.word_count == UINT32_MAX && hm.block_count == npages &&
                    hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                    hash_ok = true;
                    first_job = hm.first_job;
                }
            }
            for (uint32_t pi = 0u; pi < npages; ++pi) {
                const auto* pg = pages[pi].get();
                if (!pg || pg->word_count == 0u) continue;
                if ((lazy_page_skip || (priority_only && large_subrange_alias)) &&
                    !page_is_tex_aliased(pg->page_idx) &&
                    (!e.IsPage16kRecentlyCpuDirty(pg->page_idx >> 2u, cur_frame) || priority_only)) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                    ++lazy_pg_skipped_blocks;
                    continue;
                }
                total_words += pg->word_count;
                uint32_t job_i = UINT32_MAX;
                if (hash_ok) {
                    job_i = first_job + pi;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = pg->block_hash;
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                }
                rb_chunks_.push_back({idx, rpos, pg->page_idx << kSsboHashBlockShift, pg->word_count, job_i, 0u, e.host_off[0]});
                dirty_chunk_words += pg->word_count;
            }
            continue;
        }
        if (e.shadow_words.empty()) continue;
        const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
        if (e.gpu_words.size() != nwords) {
            e.gpu_words = e.shadow_words;
            e.block_hashes.clear();
        }
        if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
        size_t rb_host_off = e.host_off[0];
        uint32_t rb_nwords = nwords;
        resolve_deferred_rb(idx, e.host_off[0], nwords, &rb_host_off, &rb_nwords);
        total_words += rb_nwords;
        const bool entry_is_dma_copy_rb =
            (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame + 1u >= cur_frame);
        uint64_t edited_pages = 0;
        // A split writer has no common CPU base. For those rare dormant
        // drains collect at most one physical page per guest 4 KiB fragment.
        uint32_t split_edits[1 + (StorageSpan::kMaxShadow >> kLargeSsboPageShift)];
        uint32_t split_count = 0;
        if (is_dormant_flush && !entry_is_dma_copy_rb && rb_nwords > 0u) {
            // The flat shadow covers at most 512 KiB (33 CPU dirty pages
            // including misalignment). An edit can explain a dirty bit in
            // another 4 KiB block, but only on the very same backing page.
            const uint64_t cpu_base = writer.Base();
            const bool linear = writer.Linear() && cpu_base && writer.bytes / 4u >= rb_nwords;
            uint64_t last_fragment = UINT64_MAX;
            const uint32_t* d_host_w = reinterpret_cast<const uint32_t*>(pool_base + rb_host_off);
            uint32_t d_col = 0u;
            bool replaced = false;
            uint64_t d_sg = 0ull, d_se = 0ull, d_sc = 0ull;
            for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                const uint8_t fl = e.shadow_flags[wi];
                if ((fl & kSsboWordForceDmaReadback) != 0u) continue;
                // Mapping changes were checked above. Reuse inside a still-live
                // mapping needs a writer conflict, not a count of edited words.
                if ((fl & kSsboWordDeferredReuse) != 0u) {
                    replaced = true;
                    break;
                }
                if (fl & kSsboWordDeferredCpuWrote) {
                    if (linear) {
                        const uint64_t page = (cpu_base + 4ull * wi) >> cpu::kDirtyPageShift;
                        edited_pages |= 1ull << (page - (cpu_base >> cpu::kDirtyPageShift));
                    } else if (!writer.Linear() && wi < writer.bytes / 4u) {
                        const uint64_t va = e.guest_va + 4ull * wi;
                        const uint64_t fragment = va >> kLargeSsboPageShift;
                        if (fragment != last_fragment && split_count < std::size(split_edits)) {
                            last_fragment = fragment;
                            const uint64_t cpu_va = translate_va(va, user);
                            if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                                split_edits[split_count++] = static_cast<uint32_t>(cpu_va >> cpu::kDirtyPageShift);
                            }
                        }
                    }
                }
                if (d_host_w[wi] != e.gpu_words[wi]) {
                    if ((fl & kSsboWordCpuWrote) != 0u) {
                        ++d_col;
                    } else {
                        const uint64_t gva = e.guest_va + static_cast<uint64_t>(wi) * 4ull;
                        if (gva < d_sg || gva + 4ull > d_se) {
                            if (translate_span_ts != nullptr) {
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(gva, &cg, 0u, user);
                                if (c >= 0x100000ull && c < 0x4000000000ull && cg >= 4ull) {
                                    d_sg = gva;
                                    d_se = gva + cg;
                                    d_sc = c;
                                } else {
                                    d_sg = gva;
                                    d_se = (gva & ~0xFFFull) + 0x1000ull;
                                    d_sc = 0ull;
                                }
                            } else {
                                const uint64_t pg = gva & ~0xFFFull;
                                const uint64_t c = translate_va(pg, user);
                                d_sg = pg;
                                d_se = pg + 0x1000ull;
                                d_sc = (c >= 0x100000ull && c < 0x4000000000ull) ? (c & ~0xFFFull) : 0ull;
                            }
                        }
                        if (d_sc != 0ull) {
                            uint32_t cg = 0u;
                            std::memcpy(&cg, fastmem_mut + d_sc + (gva - d_sg), 4u);
                            if (cg != e.shadow_words[wi] && cg != d_host_w[wi]) {
                                ++d_col;
                            }
                        }
                    }
                }
                if (d_col >= 4u) break;
            }
            if (replaced || d_col) {
                edited_pages = 0;
                split_count = 0;
            }
            if (replaced || d_col >= 4u) {
                bool d_has_force = false;
                for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                    if ((e.shadow_flags[wi] & kSsboWordForceDmaReadback) != 0u) {
                        d_has_force = true;
                        break;
                    }
                }
                if (!d_has_force) {
                    std::memcpy(e.gpu_words.data(), d_host_w, static_cast<size_t>(rb_nwords) * 4u);
                    for (uint32_t wi = 0u; wi < rb_nwords; ++wi) {
                        e.shadow_flags[wi] &= static_cast<uint8_t>(
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboDeferredMask));
                    }
                    e.block_hashes.clear();
                    e.rb_from_deferred = 0u;
                    continue;
                }
            }
        }
        auto enqueue_flat = [&](uint32_t off, uint32_t count, uint32_t job) {
            uint32_t mask = 0;
            if (edited_pages) {
                const uint64_t base = writer.Base();
                const uint64_t start = (base + 4ull * off) >> cpu::kDirtyPageShift;
                mask = static_cast<uint32_t>(edited_pages >> (start - (base >> cpu::kDirtyPageShift)));
            } else if (split_count) {
                // Resolve once before dispatching workers. Neighbouring fragments
                // can map far apart, or onto the same dirty page in reverse order.
                static_assert((kRbChunkWords * 4u >> kLargeSsboPageShift) + 1u <= 32u);
                const uint64_t start = e.guest_va + 4ull * off;
                const uint64_t limit = e.guest_va + std::min((off + count) * 4u, writer.bytes);
                uint32_t bit = 1;
                for (uint64_t va = start; va < limit; bit <<= 1) {
                    const uint64_t next = std::min<uint64_t>(
                        limit, (va | (kLargeSsboPageBytes - 1u)) + 1u);
                    const uint64_t cpu_va = translate_va(va, user);
                    if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                        const uint32_t page = static_cast<uint32_t>(cpu_va >> cpu::kDirtyPageShift);
                        if (std::find(split_edits, split_edits + split_count, page) != split_edits + split_count &&
                            (translate_va(next - 1u, user) >> cpu::kDirtyPageShift) == page) mask |= bit;
                    }
                    va = next;
                }
            }
            rb_chunks_.push_back({idx, rpos, off, count, job, mask, rb_host_off});
        };
        if (use_gpu_hash) {
            const auto& hm = ssbo_hash_meta_[slot][rpos];
            if (hm.entry_idx == idx && hm.host_off == rb_host_off &&
                hm.word_count == rb_nwords && hm.block_count > 0u &&
                hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                if (e.block_hashes.size() != hm.block_count) {
                    e.block_hashes.assign(hm.block_count, SsboBlockDigest{});
                }
                for (uint32_t b = 0u; b < hm.block_count; ++b) {
                    if (lazy_page_skip && !e.IsPage16kRecentlyCpuDirty(b >> 2u, cur_frame)) {
                        __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                        ++lazy_pg_skipped_blocks;
                        continue;
                    }
                    const uint32_t job_i = hm.first_job + b;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = e.block_hashes[b];
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                    const uint32_t off = b << kSsboHashBlockShift;
                    const uint32_t cnt = (rb_nwords - off < kSsboHashBlockWords) ? (rb_nwords - off) : kSsboHashBlockWords;
                    enqueue_flat(off, cnt, job_i);
                    dirty_chunk_words += cnt;
                }
                continue;
            }
        }
        if (!e.block_hashes.empty()) e.block_hashes.clear();
        if (lazy_page_skip) {
            constexpr uint32_t kPg16Words = 4096u;
            for (uint32_t off = 0u; off < rb_nwords; off += kPg16Words) {
                if (!e.IsPage16kRecentlyCpuDirty(off >> 12u, cur_frame)) {
                    __atomic_store_n(&e.gpu_rb_deferred, static_cast<uint8_t>(1u), __ATOMIC_RELAXED);
                    lazy_pg_skipped_blocks += 4u;
                    continue;
                }
                const uint32_t cnt = (rb_nwords - off < kPg16Words) ? (rb_nwords - off) : kPg16Words;
                enqueue_flat(off, cnt, UINT32_MAX);
                dirty_chunk_words += cnt;
            }
        } else {
            for (uint32_t off = 0; off < rb_nwords; off += kRbChunkWords) {
                const uint32_t cnt = (rb_nwords - off < kRbChunkWords) ? (rb_nwords - off) : kRbChunkWords;
                enqueue_flat(off, cnt, UINT32_MAX);
                dirty_chunk_words += cnt;
            }
        }
    }
    last_rb_hash_checked_blocks_ = checked_blocks;
    last_rb_hash_skipped_blocks_ = skipped_blocks;
    const bool trace_rb = sync_trace::Active();
    const bool track_rb_stats = prof_log || trace_rb;
    std::vector<uint8_t> prof_dirty_flags;
    if (track_rb_stats) prof_dirty_flags.assign(n_rb, 0u);
    std::atomic<uint32_t> prof_dirty_w{0};

    const uint64_t tlb_ep_rb = cur_tlb_epoch_;
    struct WorkerTexDirty {
        uint32_t entry_idx;
        uint32_t lo;
        uint32_t hi;
    };
    std::vector<WorkerTexDirty> worker_tex_dirty[kMaxWorkers];
    auto process_chunk = [&](const RbChunk& ch, uint32_t wid, bool use_ts) {
        auto& e = ssbo_entries_[ch.entry_idx];
        const uint32_t* host_w = reinterpret_cast<const uint32_t*>(pool_base + ch.host_off) + ch.word_off;
        uint32_t* gpu_w = nullptr;
        uint32_t* shad_w = nullptr;
        uint8_t* flags_w = nullptr;
        LargeSsboPageShadow* lpg = nullptr;
        if (e.UsesLargeShadow()) {
            lpg = e.large_shadow ? e.large_shadow->FindPage(ch.word_off >> kSsboHashBlockShift) : nullptr;
            if (!lpg || ch.word_cnt > lpg->word_count) return;
            gpu_w = lpg->gpu_words;
            shad_w = lpg->shadow_words;
            flags_w = lpg->shadow_flags;
        } else {
            gpu_w = e.gpu_words.data() + ch.word_off;
            shad_w = e.shadow_words.data() + ch.word_off;
            flags_w = e.shadow_flags.data() + ch.word_off;
        }
        const uint64_t chunk_base_gva = e.guest_va + static_cast<uint64_t>(ch.word_off) * 4ull;
        // Recognize both single-buffered (period 1) and N-buffered (double/triple/quad-slot)
        // recurring GPU->CPU readback rings so coarse 16 KiB page false-sharing with adjacent
        // buffers does not drop active readbacks, while keeping one-shot / transient buffers
        // (prev == 0 or period > 4) under full post-slot CPU ABA overwrite protection.
        const bool recurring_gw =
            (e.prev_rb_enqueued_frame > 0u &&
             e.last_rb_enqueued_frame > e.prev_rb_enqueued_frame &&
             (e.last_rb_enqueued_frame - e.prev_rb_enqueued_frame) <= 4u);
        // When draining the just-submitted slot before Frame F+1 resolves (same_slot_dp),
        // gpu_submit_seq_ was just incremented to slot's submit frame (cur_frame - 1).
        // Under !concurrent_guest, entries written on this slot are safe from post-slot CPU ABA;
        // under concurrent_guest, keep full ABA protection on non-zero->zero overwrites (Frame K3)
        // while allowing 0->non-zero live GPU writebacks (e.g. initial BVH build on a shared 16 KiB
        // page, Frame K5) via per-word CAS 0->val.
        const bool same_slot_live =
            same_slot_dp && (e.last_gpu_write_frame != 0u) &&
            (e.last_gpu_write_frame >= static_cast<uint32_t>(gpu_submit_seq_));
        const bool drained_this_frame = !concurrent_guest && same_slot_live;
        const bool active_this_frame = (e.last_used_frame >= cur_frame) || drained_this_frame || recurring_gw;
        const bool gpu_active_this_frame = (e.last_gpu_write_frame >= cur_frame) || drained_this_frame || recurring_gw;
        const bool is_dma_copy_rb =
            (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame + 1u >= cur_frame);
        const bool entry_dormant_rb =
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 60u < cur_frame);
        const bool stale_deferred_rb =
            entry_dormant_rb ||
            (e.rb_from_deferred != 0u) ||
            (e.last_gpu_write_frame != 0u && e.last_gpu_write_frame + 2u < cur_frame);
        bool cur_sub_hits_shader = false;
        // Even a single shadow block may cross a CPU page boundary.
        // Keep the fallback evidence for each backing page separate.
        uint64_t local_edits[2]{};
        auto disjoint_on_page = [&](uint64_t page, uint64_t gva) {
            if (local_edits[0] == page || local_edits[1] == page) return true;
            if (!ch.edited_pages) return false;
            const uint64_t bit = e.writer_map.Linear()
                ? page - ((e.writer_map.Base() + 4ull * ch.word_off) >> cpu::kDirtyPageShift)
                : (gva >> kLargeSsboPageShift) - (chunk_base_gva >> kLargeSsboPageShift);
            return bit < 32u && (ch.edited_pages & (1u << bit));
        };
        uint64_t span_gva = 0;
        uint64_t span_end = 0;
        uint64_t span_cpu = 0;
        if (tlb_ep_rb != 0ull && e.cached_tlb_epoch == tlb_ep_rb &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            e.cached_contig >= 4ull) {
            span_gva = e.guest_va;
            span_end = e.guest_va + e.cached_contig;
            span_cpu = e.cached_cpu_va;
        }
        uint32_t dirty_w_local = 0;
        uint32_t chunk_gpu_min_w = UINT32_MAX;
        uint32_t chunk_gpu_max_w = 0u;
        uint64_t marked_page = UINT64_MAX;
        auto ensure_span = [&](uint64_t gva, uint32_t len) {
            if (gva >= span_gva && gva + len <= span_end) return;
            if (use_ts) {
                uint64_t contig = 0;
                const uint64_t c = translate_span_ts(gva, &contig, wid, user);
                if (c >= 0x100000ull && c < 0x4000000000ull && contig >= 4ull) {
                    span_gva = gva;
                    span_end = gva + contig;
                    span_cpu = c;
                } else {
                    span_gva = gva;
                    span_end = (gva & ~0xFFFull) + 0x1000ull;
                    span_cpu = 0ull;
                }
            } else {
                const uint64_t pg_gva = gva & ~0xFFFull;
                const uint64_t c = translate_va(pg_gva, user);
                span_gva = pg_gva;
                span_end = pg_gva + 0x1000ull;
                span_cpu = (c >= 0x100000ull && c < 0x4000000000ull) ? (c & ~0xFFFull) : 0ull;
            }
        };
        auto process_word = [&](uint32_t lw) {
            if (lw < chunk_gpu_min_w) chunk_gpu_min_w = lw;
            if (lw + 1u > chunk_gpu_max_w) chunk_gpu_max_w = lw + 1u;
            const uint32_t val = host_w[lw];
            const bool force_dma = (flags_w[lw] & kSsboWordForceDmaReadback) != 0u;
            flags_w[lw] |= kSsboWordGpuWrote;
            gpu_w[lw] = val;
            const bool cpu_wrote = (flags_w[lw] & kSsboWordCpuWrote) != 0u;
            const bool cpu_zero = (flags_w[lw] & kSsboWordCpuZeroReset) != 0u;
            flags_w[lw] &= static_cast<uint8_t>(
                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordForceDmaReadback | kSsboDeferredMask));
            if (force_dma || (!cpu_wrote && (!cpu_zero || active_this_frame))) {
                const uint64_t gva = chunk_base_gva + static_cast<uint64_t>(lw) * 4ull;
                if (!force_dma && cur_sub_hits_shader && OverlapsExactShaderSpan(gva, gva + 4ull)) {
                    return;
                }
                ensure_span(gva, 4u);
                if (span_cpu != 0ull) {
                    const uint64_t address = span_cpu + (gva - span_gva);
                    if (force_dma || is_dma_copy_rb) {
                        ++dirty_w_local;
                        shad_w[lw] = val;
                        std::memcpy(fastmem_mut + address, &val, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        if (page != marked_page) {
                            cpu::MarkGuestGpuReadbackPages(written, address, 4);
                            marked_page = page;
                        }
                    } else if (concurrent_guest && (address & 3ull) == 0ull) {
                        // Never overwrite a Guest CPU Frame F/F+1 write (including 0-resets or transient
                        // buffer reuse such as 1.0f -> GPU 0.0f -> CPU 1.0f) on a page dirtied after
                        // prev_s when the GPU is no longer writing this entry in Frame F; keep
                        // gpu_active_this_frame buffers draining normally so every-frame GPU readbacks
                        // (e.g. luminance/exposure) never lose updates.
                        uint32_t expected = shad_w[lw];
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        // One-shot CPU-visible / first-drain 0->non-zero GPU writes (e.g. BVH compactedSize
                        // query headers sharing a 16 KiB dirty page with heap/allocator metadata) MUST still
                        // drain via atomic CAS 0->val even if Frame F+1 already rotated cur_dirty_ring_idx_
                        // (same_slot_dp == false) before prev_slot's fence completed: the deferred completion
                        // semaphore/syncpoint has not signaled yet, and atomic CAS still preserves any
                        // concurrent non-zero Guest CPU write to the same word.
                        const bool zero_to_nz_live =
                            (!entry_dormant_rb || disjoint_on_page(page, gva)) &&
                            (same_slot_live || e.last_eff_vis_cpu_visible || e.gw_drain_count == 0u ||
                             (!HasActiveReadWatcher() && e.size <= 65536u)) &&
                            (expected == 0u) && (val != 0u);
                        const bool cpu_dirty_new =
                            is_page_cpu_dirty_post_prev(page) &&
                            ((expected == 0u && val != 0u && !active_this_frame && !zero_to_nz_live) ||
                             (expected != 0u && val == 0u && !gpu_active_this_frame));
                        if (!cpu_dirty_new &&
                            __atomic_compare_exchange_n(reinterpret_cast<uint32_t*>(fastmem_mut + address),
                                                        &expected, val, false,
                                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (expected == val) {
                            // Mid-frame inline marker drain already wrote `val` into guest RAM; keep shadow synced.
                            shad_w[lw] = val;
                        }
                    } else {
                        uint32_t cur_guest = 0;
                        std::memcpy(&cur_guest, fastmem_mut + address, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        const bool zero_to_nz_live_nc =
                            (!entry_dormant_rb || disjoint_on_page(page, gva)) &&
                            (same_slot_live || e.last_eff_vis_cpu_visible || e.gw_drain_count == 0u ||
                             (!HasActiveReadWatcher() && e.size <= 65536u)) &&
                            (shad_w[lw] == 0u) && (val != 0u);
                        const bool cpu_dirty_new =
                            is_page_cpu_dirty_post_prev(page) &&
                            ((shad_w[lw] == 0u && val != 0u && !active_this_frame && !zero_to_nz_live_nc) ||
                             (shad_w[lw] != 0u && val == 0u && !gpu_active_this_frame));
                        if (!cpu_dirty_new && cur_guest == shad_w[lw]) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            std::memcpy(fastmem_mut + address, &val, 4);
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (cur_guest == val) {
                            shad_w[lw] = val;
                        }
                    }
                }
            }
        };
        // Diff post-GPU ssbo_pool_ against exact pre-GPU state (gpu_words): only words actually modified
        // by this completed frame's GPU work are candidates for readback, and Guest CPU non-zero writes
        // or freed/reused VA regions are never clobbered.
#ifdef __AVX2__
        auto process_vec8 = [&](uint32_t base, __m256i hv, unsigned diff_mask) {
            if (!cur_sub_hits_shader && diff_mask == 0xFFu) {
                if (base < chunk_gpu_min_w) chunk_gpu_min_w = base;
                if (base + 8u > chunk_gpu_max_w) chunk_gpu_max_w = base + 8u;
                uint64_t f8 = 0;
                std::memcpy(&f8, flags_w + base, 8);
                const bool all_force = ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull);
                const bool any_force = ((f8 & 0x0808080808080808ull) != 0ull);
                if (all_force || (!any_force && (f8 & 0x0606060606060606ull) == 0ull)) {
                    const bool force_vec = all_force || is_dma_copy_rb;
                    const uint64_t gva0 = chunk_base_gva + static_cast<uint64_t>(base) * 4ull;
                    ensure_span(gva0, 32u);
                    if (span_cpu != 0ull && gva0 >= span_gva && gva0 + 32ull <= span_end) {
                        const uint64_t addr0 = span_cpu + (gva0 - span_gva);
                        const uint64_t p0_chk = addr0 >> cpu::kDirtyPageShift;
                        const uint64_t p1_chk = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                        const bool page_cpu_dirty = !force_vec && !gpu_active_this_frame &&
                            (is_page_cpu_dirty_post_prev(p0_chk) ||
                             (p1_chk != p0_chk && is_page_cpu_dirty_post_prev(p1_chk)));
                        if (page_cpu_dirty) {
                            // Fall through to scalar process_word so cpu_dirty_new guards 0-resets!
                        } else if (!concurrent_guest || force_vec) {
                            bool ok_write = force_vec;
                            if (!ok_write) {
                                const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                                const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                                const unsigned eq = static_cast<unsigned>(
                                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                                ok_write = (eq == 0xFFu);
                            }
                            if (ok_write) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(shad_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(fastmem_mut + addr0), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                dirty_w_local += 8u;
                                const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                if (p0 != marked_page || p1 != marked_page) {
                                    cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                    marked_page = p1;
                                }
                                return;
                            }
                        } else if ((addr0 & 7ull) == 0ull) {
                            // AVX2 pre-filter + 4x 64-bit CAS avoids scalar 32-bit LOCK traffic
                            // while remaining 100% race-safe against concurrent Guest CPU writes.
                            const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                            const unsigned eq = static_cast<unsigned>(
                                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                            if (eq == 0u) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                return;
                            }
                            if (eq == 0xFFu) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x3E3E3E3E3E3E3E3Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                uint64_t hq[4], sq[4];
                                std::memcpy(hq, host_w + base, 32u);
                                std::memcpy(sq, shad_w + base, 32u);
                                auto* dst64 = reinterpret_cast<uint64_t*>(fastmem_mut + addr0);
                                uint32_t ok_words = 0u;
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    uint64_t exp64 = sq[qi];
                                    if (__atomic_compare_exchange_n(dst64 + qi, &exp64, hq[qi], false,
                                                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                        std::memcpy(shad_w + base + qi * 2u, &hq[qi], 8u);
                                        ok_words += 2u;
                                    } else {
                                        // Partial 64-bit contention: fall back to 32-bit CAS for these 2 words.
                                        auto* dst32 = reinterpret_cast<uint32_t*>(dst64 + qi);
                                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                            const uint32_t lw = base + qi * 2u + sub;
                                            uint32_t exp32 = shad_w[lw];
                                            if (__atomic_compare_exchange_n(dst32 + sub, &exp32, host_w[lw], false,
                                                                            __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                                shad_w[lw] = host_w[lw];
                                                ++ok_words;
                                            }
                                        }
                                    }
                                }
                                if (ok_words > 0u) {
                                    dirty_w_local += ok_words;
                                    const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                    const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                    if (p0 != marked_page || p1 != marked_page) {
                                        cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                        marked_page = p1;
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            for (unsigned m = diff_mask; m; m &= m - 1u) {
                process_word(base + static_cast<uint32_t>(__builtin_ctz(m)));
            }
        };
        auto flags8_force_mask = [](uint64_t f8) -> unsigned {
            if ((f8 & 0x0808080808080808ull) == 0ull) return 0u;
            if ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull) return 0xFFu;
            unsigned m = 0u;
            for (unsigned b = 0; b < 8u; ++b) {
                if (((f8 >> (b * 8u)) & kSsboWordForceDmaReadback) != 0u) m |= (1u << b);
            }
            return m;
        };
#endif
        for (uint32_t sub_w0 = 0u; sub_w0 < ch.word_cnt; sub_w0 += 1024u) {
            const uint32_t sub_w1 = (ch.word_cnt - sub_w0 < 1024u) ? ch.word_cnt : (sub_w0 + 1024u);
            const uint64_t sub_gva0 = chunk_base_gva + static_cast<uint64_t>(sub_w0) * 4ull;
            const uint64_t sub_gva1 = chunk_base_gva + static_cast<uint64_t>(sub_w1) * 4ull;
            cur_sub_hits_shader = OverlapsExactShaderSpan(sub_gva0, sub_gva1);
            bool sub_post_dirty = false;
            if (!is_dma_copy_rb && !stale_deferred_rb && HasDirtyPageTracking()) {
                ensure_span(sub_gva0, 4u);
                if (span_cpu != 0ull) {
                    const uint64_t a0 = span_cpu + (sub_gva0 - span_gva);
                    const uint64_t p0 = a0 >> cpu::kDirtyPageShift;
                    sub_post_dirty = is_page_cpu_dirty_post_prev(p0);
                    if (!sub_post_dirty && (sub_gva1 - sub_gva0) > 4ull) {
                        const uint64_t last_g = sub_gva1 - 4ull;
                        ensure_span(last_g, 4u);
                        if (span_cpu != 0ull) {
                            const uint64_t p1 = (span_cpu + (last_g - span_gva)) >> cpu::kDirtyPageShift;
                            if (p1 != p0) sub_post_dirty = is_page_cpu_dirty_post_prev(p1);
                        }
                    }
                }
            }
            local_edits[0] = local_edits[1] = 0;
            bool deferred_edit = false;
            if (!is_dma_copy_rb && (stale_deferred_rb || sub_post_dirty)) {
                uint32_t cpu_gpu_collisions = 0u;
                bool replaced = false;
                for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                    const uint8_t fl = flags_w[lw];
                    if ((fl & kSsboWordForceDmaReadback) != 0u) continue;
                    if (stale_deferred_rb && (fl & kSsboDeferredMask)) {
                        if (fl & kSsboWordDeferredReuse) {
                            replaced = true;
                            break;
                        }
                        deferred_edit = true;
                        if (entry_dormant_rb && !ch.edited_pages) {
                            const uint64_t va = sub_gva0 + 4ull * (lw - sub_w0);
                            ensure_span(va, 4u);
                            if (span_cpu) {
                                const uint64_t page = (span_cpu + (va - span_gva)) >> cpu::kDirtyPageShift;
                                if (!local_edits[0]) local_edits[0] = page;
                                else if (local_edits[0] != page) local_edits[1] = page;
                            }
                        }
                    }
                    if (host_w[lw] != gpu_w[lw]) {
                        if ((fl & kSsboWordCpuWrote) != 0u) {
                            if (++cpu_gpu_collisions >= 4u) break;
                        } else {
                            const uint64_t gva = chunk_base_gva + static_cast<uint64_t>(lw) * 4ull;
                            ensure_span(gva, 4u);
                            if (span_cpu != 0ull) {
                                uint32_t cg = 0u;
                                std::memcpy(&cg, fastmem_mut + span_cpu + (gva - span_gva), 4u);
                                if (cg != shad_w[lw] && cg != host_w[lw]) {
                                    if (++cpu_gpu_collisions >= 4u) break;
                                }
                            }
                        }
                    }
                }
                // CPU runs can bracket the GPU payload without touching it.
                // In that case a dirty page alone must not veto the per-word
                // compare/exchange, even on a late drain.
                if (cpu_gpu_collisions) local_edits[0] = local_edits[1] = 0;
                if (replaced || cpu_gpu_collisions >= 4u) {
                    for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                        if ((flags_w[lw] & kSsboWordForceDmaReadback) != 0u) {
                            process_word(lw);
                        } else {
                            gpu_w[lw] = host_w[lw];
                            flags_w[lw] &= static_cast<uint8_t>(
                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboDeferredMask));
                        }
                    }
                    continue;
                }
            }
            uint32_t wi = sub_w0;
#ifdef __AVX2__
            for (; sub_w1 - wi >= 16u; wi += 16u) {
                if (wi + 64u < sub_w1) {
                    _mm_prefetch(reinterpret_cast<const char*>(host_w + wi + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(gpu_w + wi + 64u), _MM_HINT_T0);
                }
                uint64_t f0 = 0, f1 = 0;
                std::memcpy(&f0, flags_w + wi, 8);
                std::memcpy(&f1, flags_w + wi + 8u, 8);
                const bool any_force = (((f0 | f1) & 0x0808080808080808ull) != 0ull);
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi));
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi + 8u));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi + 8u));
                const __m256i x01 = _mm256_or_si256(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
                if (!any_force && _mm256_testz_si256(x01, x01)) continue;
                const unsigned d0 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a0, b0))))) |
                                    (any_force ? flags8_force_mask(f0) : 0u);
                const unsigned d1 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))))) |
                                    (any_force ? flags8_force_mask(f1) : 0u);
                if (d0 != 0u) process_vec8(wi, a0, d0);
                if (d1 != 0u) process_vec8(wi + 8u, a1, d1);
            }
#endif
            for (; wi < sub_w1; ++wi) {
                if (host_w[wi] != gpu_w[wi] || (flags_w[wi] & kSsboWordForceDmaReadback) != 0u) {
                    process_word(wi);
                }
            }
            if (deferred_edit) {
                for (uint32_t lw = sub_w0; lw < sub_w1; ++lw) {
                    flags_w[lw] &= static_cast<uint8_t>(~kSsboDeferredMask);
                }
            }
        }
        if (ch.hash_job_idx != UINT32_MAX && hash_digests != nullptr) {
            const uint32_t* gh = hash_digests + static_cast<size_t>(ch.hash_job_idx) * 4u;
            if (lpg != nullptr) {
                lpg->block_hash.h[0] = gh[0];
                lpg->block_hash.h[1] = gh[1];
                lpg->block_hash.h[2] = gh[2];
                lpg->block_hash.h[3] = gh[3];
                lpg->block_hash.valid = true;
                if (e.large_shadow && lpg->page_idx < e.large_shadow->page_gpu_hashes.size()) {
                    e.large_shadow->page_gpu_hashes[lpg->page_idx] = lpg->block_hash;
                }
            } else {
                const uint32_t blk = ch.word_off >> kSsboHashBlockShift;
                if (blk < e.block_hashes.size()) {
                    auto& bh = e.block_hashes[blk];
                    bh.h[0] = gh[0];
                    bh.h[1] = gh[1];
                    bh.h[2] = gh[2];
                    bh.h[3] = gh[3];
                    bh.valid = true;
                }
            }
        }
        if (chunk_gpu_min_w < chunk_gpu_max_w) {
            const uint32_t min_b = (ch.word_off + chunk_gpu_min_w) * 4u;
            const uint32_t max_b = (ch.word_off + chunk_gpu_max_w) * 4u;
            if (e.tex_alias_sync) {
                worker_tex_dirty[wid & 3u].push_back({ch.entry_idx, min_b, max_b});
            }
            uint32_t cur_min = __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED);
            while (min_b < cur_min &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_min_off, &cur_min, min_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            uint32_t cur_max = __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED);
            while (max_b > cur_max &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_max_off, &cur_max, max_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        }
        if (track_rb_stats && dirty_w_local > 0u) {
            __atomic_store_n(&prof_dirty_flags[ch.rb_pos], 1u, __ATOMIC_RELAXED);
            prof_dirty_w.fetch_add(dirty_w_local, std::memory_order_relaxed);
        }
    };

    const uint32_t n_chunks = static_cast<uint32_t>(rb_chunks_.size());
    if (allow_parallel && dirty_chunk_words >= 4096ull && n_chunks >= 2u && translate_span_ts != nullptr) {
        struct RbCtx {
            const RbChunk* chunks;
            uint32_t count;
            uint32_t batch;
            std::atomic<uint32_t> next{0};
            decltype(&process_chunk) fn;
        } rctx{rb_chunks_.data(), n_chunks, (n_chunks >= 32u) ? 4u : 1u, {0}, &process_chunk};
        RunParallelFor(
            16u,
            [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                auto* c = static_cast<RbCtx*>(u);
                const uint32_t w = wid & 3u;
                const uint32_t bsz = c->batch;
                for (;;) {
                    const uint32_t c0 = c->next.fetch_add(bsz, std::memory_order_relaxed);
                    if (c0 >= c->count) break;
                    const uint32_t c1 = (c0 + bsz < c->count) ? (c0 + bsz) : c->count;
                    for (uint32_t ci = c0; ci < c1; ++ci) {
                        (*c->fn)(c->chunks[ci], w, true);
                    }
                }
            },
            &rctx);
    } else {
        for (const auto& ch : rb_chunks_) {
            process_chunk(ch, 0u, false);
        }
    }
    uint32_t dirty_e = 0u;
    if (track_rb_stats) {
        for (uint8_t f : prof_dirty_flags) dirty_e += f;
    }
    if (prof_log) {
        const double rb_ms = static_cast<double>(platform::NowNs() - trb0) / 1e6;
        platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=%.2f ms (n=%zu kb=%llu dirty_e=%u dirty_w=%u hash_skip=%llu/%llu lazy_pg=%llu) gw_ranges=%zu bloom_all=%d",
                      fence_ms, rb_ms, n_rb,
                      static_cast<unsigned long long>((total_words * 4ull) >> 10),
                      dirty_e,
                      prof_dirty_w.load(std::memory_order_relaxed),
                      static_cast<unsigned long long>(skipped_blocks),
                      static_cast<unsigned long long>(checked_blocks),
                      static_cast<unsigned long long>(lazy_pg_skipped_blocks),
                      gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
    }
    if (trace_rb) {
        sync_trace::Record(
            sync_trace::Kind::ReadbackPublished, gpu_submit_seq_, 0ull, static_cast<uint32_t>(n_rb),
            static_cast<uint32_t>(slot_gen_[slot]), slot,
            sync_trace::PackSpScope(0u, static_cast<uint8_t>(concurrent_guest ? 1u : 0u), 0u, 0u),
            static_cast<uint32_t>((total_words * 4ull) >> 10),
            prof_dirty_w.load(std::memory_order_relaxed),
            dirty_e,
            static_cast<uint32_t>((skipped_blocks & 0xFFFFu) | ((checked_blocks & 0xFFFFu) << 16)));
    }
    auto check_feedback_osc = [&](uint32_t idx, PersistentSsboEntry& pe) {
        if (!passive_overlap_active_) return;
        if (pe.feedback_osc_locked || pe.UsesLargeShadow() || pe.size > 16384u || pe.host_va[0] == 0) return;
        const uint32_t df = pe.last_rb_enqueued_frame - pe.prev_rb_enqueued_frame;
        if (pe.last_rb_enqueued_frame == 0u || df == 0u || df > 4u) return;
        size_t osc_off = pe.host_off[0];
        uint32_t osc_nw = pe.size / 4u;
        resolve_deferred_rb(idx, pe.host_off[0], osc_nw, &osc_off, &osc_nw);
        const uint32_t osc_bytes = osc_nw * 4u;
        const uint32_t g_min = __atomic_load_n(&pe.gpu_dirty_min_off, __ATOMIC_RELAXED);
        const uint32_t g_max = __atomic_load_n(&pe.gpu_dirty_max_off, __ATOMIC_RELAXED);
        if (g_min >= g_max || g_max > osc_bytes) return;
        const uint32_t w0 = g_min >> 2;
        const uint32_t w1 = std::min<uint32_t>(g_max >> 2, w0 + 4u);
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(pool_base + osc_off);
        double cur_sig = 0.0;
        uint32_t n_floats = 0u;
        for (uint32_t w = w0; w < w1; ++w) {
            float fv = 0.0f;
            std::memcpy(&fv, &hw[w], 4);
            if (std::isfinite(fv)) {
                const float afv = std::fabs(fv);
                if (afv >= 1e-4f && afv <= 1e5f) {
                    cur_sig += static_cast<double>(fv);
                    ++n_floats;
                }
            }
        }
        if (n_floats == 0u) return;
        // Skip locking pure single integer-valued GPU counters (e.g. 48.0 -> 96.0 indirect/culling counts)
        // that were never observed read by the guest CPU via SsboReadWatcher.
        if (n_floats == 1u && pe.cpu_read_tier == 0u &&
            cur_sig == std::floor(cur_sig) && pe.prev_drain_sig == std::floor(pe.prev_drain_sig)) {
            pe.osc_streak = 0u;
            pe.prev_drain_dir = 0;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
            return;
        }
        const double delta = cur_sig - pe.prev_drain_sig;
        const double ap = std::fabs(pe.prev_drain_sig);
        const double ac = std::fabs(cur_sig);
        const double scale = std::max(ap, ac);
        if (ap > 0.5 && ac > 0.5 && std::fabs(delta) > scale * 0.20) {
            const int8_t dir = (delta > 0.0) ? 1 : -1;
            const bool ret_ok = (pe.osc_streak == 0u) ||
                                (std::fabs(cur_sig - pe.prev2_drain_sig) <= std::fabs(delta) * 0.55);
            if (pe.prev_drain_dir != 0 && dir == -pe.prev_drain_dir && ret_ok) {
                const double min_sig = std::min(ap, ac);
                const bool strong_p2 = (min_sig > 0.5 && (scale / min_sig) >= 1.75 &&
                                        std::fabs(cur_sig - pe.prev2_drain_sig) <= std::fabs(delta) * 0.25);
                const uint32_t lock_streak = strong_p2 ? 2u : 4u;
                if (++pe.osc_streak >= lock_streak) {
                    const uint64_t wcs = pe.last_writer_cs_va;
                    if (wcs != 0ull) {
                        uint32_t total_writer_entries = 0u;
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            const auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.UsesLargeShadow() &&
                                sib.size <= 16384u && sib.last_writer_cs_va == wcs) {
                                ++total_writer_entries;
                            }
                        }
                        if (total_writer_entries > 16u) {
                            pe.osc_streak = 0u;
                            pe.prev_drain_dir = dir;
                            pe.prev2_drain_sig = pe.prev_drain_sig;
                            pe.prev_drain_sig = cur_sig;
                            return;
                        }
                    }
                    pe.feedback_osc_locked = true;
                    uint32_t siblings = 0u;
                    if (wcs != 0ull) {
                        if (!IsFeedbackOscCsVa(wcs, pe.size) && feedback_osc_cs_cnt_ < 16u) {
                            feedback_osc_cs_vas_[feedback_osc_cs_cnt_] = wcs;
                            feedback_osc_cs_sz_[feedback_osc_cs_cnt_] = pe.size;
                            ++feedback_osc_cs_cnt_;
                        }
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.feedback_osc_locked &&
                                !sib.UsesLargeShadow() && sib.size == pe.size &&
                                sib.last_writer_cs_va == wcs) {
                                sib.feedback_osc_locked = true;
                                ++siblings;
                            }
                        }
                    }
                    platform::Log("gpu_read_watch: LOCKED period-2 feedback SSBO gva=0x%llx cs=0x%llx (+%u siblings, streak=%u sig=%.4f->%.4f)",
                                  static_cast<unsigned long long>(pe.guest_va),
                                  static_cast<unsigned long long>(wcs),
                                  siblings,
                                  static_cast<unsigned>(pe.osc_streak), pe.prev_drain_sig, cur_sig);
                }
            } else {
                pe.osc_streak = 0u;
            }
            pe.prev_drain_dir = dir;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        } else {
            pe.osc_streak = 0u;
            pe.prev_drain_dir = 0;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        }
    };
    std::vector<std::pair<uint32_t, uint32_t>> tex_dirty_spans;
    std::vector<std::pair<uint64_t, uint64_t>> tex_inval_ranges;
    auto invalidate_tex_alias_spans = [&](uint32_t idx, const PersistentSsboEntry& pe) {
        if (!pe.tex_alias_sync) return;
        tex_dirty_spans.clear();
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const auto& d : worker_tex_dirty[w]) {
                if (d.entry_idx == idx && d.lo < d.hi && d.hi <= pe.size) {
                    tex_dirty_spans.emplace_back(d.lo, d.hi);
                }
            }
        }
        tex_inval_ranges.clear();
        if (!tex_dirty_spans.empty()) {
            std::sort(tex_dirty_spans.begin(), tex_dirty_spans.end());
            uint32_t cur_lo = tex_dirty_spans[0].first;
            uint32_t cur_hi = tex_dirty_spans[0].second;
            for (size_t si = 1u; si < tex_dirty_spans.size(); ++si) {
                if (tex_dirty_spans[si].first <= cur_hi + 64u) {
                    if (tex_dirty_spans[si].second > cur_hi) cur_hi = tex_dirty_spans[si].second;
                } else {
                    tex_inval_ranges.emplace_back(pe.guest_va + cur_lo, static_cast<uint64_t>(cur_hi - cur_lo));
                    cur_lo = tex_dirty_spans[si].first;
                    cur_hi = tex_dirty_spans[si].second;
                }
            }
            tex_inval_ranges.emplace_back(pe.guest_va + cur_lo, static_cast<uint64_t>(cur_hi - cur_lo));
        } else {
            const uint32_t gmin = __atomic_load_n(&pe.gpu_dirty_min_off, __ATOMIC_RELAXED);
            const uint32_t gmax = __atomic_load_n(&pe.gpu_dirty_max_off, __ATOMIC_RELAXED);
            if (gmin < gmax && gmax <= pe.size) {
                tex_inval_ranges.emplace_back(pe.guest_va + gmin, static_cast<uint64_t>(gmax - gmin));
            }
        }
        if (!tex_inval_ranges.empty()) {
            if (tex_cache_.InvalidateRanges(tex_inval_ranges.data(), tex_inval_ranges.size(),
                                            /*keep_dirty_pitch_r8=*/true) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
        }
    };
    if (priority_only) {
        size_t keep_w = 0u;
        const bool compact_hash = (ssbo_hash_meta_[slot].size() == n_rb);
        const bool had_cpu_vis = pending_ssbo_has_cpu_visible_[slot];
        const uint8_t slot_bit = static_cast<uint8_t>(1u << slot);
        bool any_cpu_vis_remaining = false;
        bool any_dma_rb_remaining = false;
        for (size_t rpos = 0u; rpos < n_rb; ++rpos) {
            const uint32_t idx = rb_list[rpos];
            if (idx >= ssbo_entries_.size()) continue;
            if (is_priority_entry(idx)) {
                auto& pe = ssbo_entries_[idx];
                pe.dma_rb_pending_slots &= static_cast<uint8_t>(~slot_bit);
                pe.rb_from_deferred = 0u;
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                invalidate_tex_alias_spans(idx, pe);
                check_feedback_osc(idx, pe);
                continue;
            }
            rb_list[keep_w] = idx;
            if (compact_hash) {
                ssbo_hash_meta_[slot][keep_w] = ssbo_hash_meta_[slot][rpos];
            }
            if (had_cpu_vis && is_cpu_visible_entry(ssbo_entries_[idx])) {
                any_cpu_vis_remaining = true;
            }
            if ((ssbo_entries_[idx].dma_rb_pending_slots & slot_bit) != 0u) {
                any_dma_rb_remaining = true;
            }
            ++keep_w;
        }
        rb_list.resize(keep_w);
        if (compact_hash) {
            ssbo_hash_meta_[slot].resize(keep_w);
        }
        pending_ssbo_has_cpu_visible_[slot] = had_cpu_vis && any_cpu_vis_remaining;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = any_dma_rb_remaining;
        if (keep_w == 0u) {
            ssbo_hash_meta_[slot].clear();
            ssbo_hash_job_count_[slot] = 0u;
            // Never reclaim slot GPU allocations during mid-frame priority_only drain;
            // the full-frame fence completion will safely call ReclaimCompletedSlotMemory(slot).
        }
    } else {
        const uint8_t slot_bit = static_cast<uint8_t>(1u << slot);
        for (const uint32_t idx : rb_list) {
            if (idx < ssbo_entries_.size()) {
                auto& pe = ssbo_entries_[idx];
                pe.dma_rb_pending_slots &= static_cast<uint8_t>(~slot_bit);
                pe.rb_from_deferred = 0u;
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                invalidate_tex_alias_spans(idx, pe);
                check_feedback_osc(idx, pe);
            }
        }
        pending_ssbo_readback_[slot].clear();
        pending_ssbo_has_cpu_visible_[slot] = false;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        pending_ssbo_has_dma_rb_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
    }
}

void ParallelRecorder::DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                                   uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                   void* user,
                                                   TranslateSpanWorkerFn translate_span_ts,
                                                   bool prof_log,
                                                   double fence_ms,
                                                   uint64_t guest_now_ns) {
    DrainCompletedSsboReadbacksForSlot(cur_slot_, fastmem_base, translate_va, user,
                                       translate_span_ts, prof_log, fence_ms, guest_now_ns);
}

void ParallelRecorder::ReapRetiredSsboSlices(uint32_t cur_frame) {
    if (retired_ssbo_slices_.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < retired_ssbo_slices_.size(); ++i) {
        const auto& r = retired_ssbo_slices_[i];
        if (r.retire_frame + 4u <= cur_frame) {
            ssbo_alloc_.Free(r.off, r.size);
        } else {
            retired_ssbo_slices_[w++] = r;
        }
    }
    retired_ssbo_slices_.resize(w);
}

uint32_t ParallelRecorder::EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down,
                                            uint32_t min_ro_age, bool allow_gw_evict,
                                            uint32_t max_gw_age_override) {
    ReapRetiredSsboSlices(cur_frame);
    std::vector<uint32_t> ro_cands;
    std::vector<uint32_t> gw_cands;
    ro_cands.reserve(ro_ssbo_indices_.size());
    if (allow_gw_evict) gw_cands.reserve(gpu_written_ssbo_indices_.size());
    const size_t pool_used = ssbo_alloc_.UsedBytes();
    const size_t pool_cap = ssbo_pool_.Capacity();
    const uint32_t gw_age = (max_gw_age_override > 0u)
                          ? max_gw_age_override
                          : ((pool_used > (pool_cap * 7u) / 8u) ? 600u
                          : ((pool_used > (pool_cap * 13u) / 16u) ? 900u : 1800u));
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const auto& e = ssbo_entries_[i];
        if (e.guest_va == 0 || e.host_va[0] == 0 || e.pool_sz == 0) continue;
        if (!e.gpu_written) {
            if (e.last_used_frame + min_ro_age < cur_frame) {
                ro_cands.push_back(i);
            }
        } else if (allow_gw_evict && e.last_used_frame + gw_age < cur_frame &&
                   (max_gw_age_override == 0u || e.prev_rb_enqueued_frame + 3u < cur_frame)) {
            // Reclaim abandoned GPU-written SSBOs from unloaded areas/saves completely unreferenced.
            gw_cands.push_back(i);
        }
    }
    if (ro_cands.empty() && gw_cands.empty()) return 0u;
    auto sort_cands = [&](std::vector<uint32_t>& vec) {
        std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) {
            if (top_down) {
                const bool la = ssbo_entries_[a].pool_sz >= 32u * 1024u * 1024u;
                const bool lb = ssbo_entries_[b].pool_sz >= 32u * 1024u * 1024u;
                if (la != lb) return la;
            }
            return ssbo_entries_[a].last_used_frame < ssbo_entries_[b].last_used_frame;
        });
    };
    sort_cands(ro_cands);
    sort_cands(gw_cands);

    uint32_t evicted_ro = 0u;
    uint32_t evicted_gw = 0u;
    uint64_t freed_bytes = 0u;
    const uint64_t target_need = (need_bytes < 256u) ? 256ull : ((need_bytes + 255ull) & ~255ull);
    auto probe_fits = [&]() -> bool {
        if (freed_bytes < target_need) return false;
        uint64_t probe_off = 0;
        const bool fits = top_down ? ssbo_alloc_.AllocTop(target_need, 256u, &probe_off)
                                   : ssbo_alloc_.Alloc(target_need, 256u, &probe_off);
        if (fits) {
            ssbo_alloc_.Free(probe_off, target_need);
            return true;
        }
        return false;
    };
    auto free_entry = [&](uint32_t idx) {
        auto& e = ssbo_entries_[idx];
        const bool was_gw = e.gpu_written;
        ssbo_alloc_.Free(e.host_off[0], e.pool_sz);
        freed_bytes += e.pool_sz;
        if (e.host_va[1] != 0) {
            ssbo_alloc_.Free(e.host_off[1], e.pool_sz);
            freed_bytes += e.pool_sz;
        }
        RetireSsboVersion(e);
        e = {};
        free_ssbo_entry_slots_.push_back(idx);
        if (was_gw) ++evicted_gw;
        else ++evicted_ro;
    };

    // Always reclaim cold RO entries first; only evict abandoned GPU-written entries if RO eviction
    // alone cannot satisfy the allocation (prevents dropping live auto-exposure/terrain GW SSBOs).
    uint64_t dm_free_ssbo = UINT64_MAX;
    const bool dm_tight = platform::GetCachedDmStats(&dm_free_ssbo, nullptr) && dm_free_ssbo < (2048ull << 20);
    const uint64_t ro_keep_floor = dm_tight ? (pool_cap / 4u) : ((pool_cap * 3u) / 4u);
    const uint64_t ro_batch_target =
        std::min<uint64_t>(pool_cap / 4u, std::max<uint64_t>(target_need, 32ull * 1024ull * 1024ull));
    if (!probe_fits() || (freed_bytes < ro_batch_target && ssbo_alloc_.UsedBytes() > ro_keep_floor)) {
        for (const uint32_t idx : ro_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            free_entry(idx);
            if (probe_fits() && (freed_bytes >= ro_batch_target || ssbo_alloc_.UsedBytes() <= ro_keep_floor)) break;
        }
    }
    if (!probe_fits() && !gw_cands.empty()) {
        for (const uint32_t idx : gw_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            if (ssbo_entries_[idx].last_used_frame + gw_age >= cur_frame) continue;
            free_entry(idx);
            if (probe_fits()) break;
        }
    }

    const uint32_t evicted = evicted_ro + evicted_gw;
    if (evicted > 0u) {
        if (evicted_ro > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                    const uint32_t ri = ro_ssbo_indices_[i];
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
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
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
                        !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_[w++] = ri;
                    }
                }
                large_ro_ssbo_indices_.resize(w);
            }
        }
        if (evicted_gw > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                    const uint32_t gi = gpu_written_ssbo_indices_[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        gpu_written_ssbo_indices_[w++] = gi;
                    }
                }
                gpu_written_ssbo_indices_.resize(w);
            }
            for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
                auto& rb = pending_ssbo_readback_[f];
                size_t w = 0;
                for (size_t i = 0; i < rb.size(); ++i) {
                    const uint32_t gi = rb[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        rb[w++] = gi;
                    }
                }
                rb.resize(w);
                ssbo_hash_meta_[f].clear();
                ssbo_hash_job_count_[f] = 0u;
            }
            pending_cpu_ssbo_patches_.EraseIf([this](uint32_t idx, uint32_t) {
                return idx >= ssbo_entries_.size() || ssbo_entries_[idx].guest_va == 0 ||
                       !ssbo_entries_[idx].gpu_written;
            });
            if (!deferred_gw_growths_.empty()) {
                deferred_gw_growths_.erase(
                    std::remove_if(deferred_gw_growths_.begin(), deferred_gw_growths_.end(),
                                   [this](const DeferredGwGrowth& g) {
                                       return g.entry_idx >= ssbo_entries_.size() ||
                                              ssbo_entries_[g.entry_idx].guest_va == 0ull ||
                                              !ssbo_entries_[g.entry_idx].gpu_written;
                                   }),
                    deferred_gw_growths_.end());
            }
            MarkGpuWrittenDirty();
        }
        RebuildSsboHash();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (evicted_ro > 0u) {
            if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
        }
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        if (evicted_gw > 0u || freed_bytes >= 512ull * 1024ull) {
            platform::Log("ssbo_pool: LRU evicted %u RO + %u GW cold entries (freed %.1f MiB, used=%.1f/%.1f MiB)",
                          evicted_ro, evicted_gw, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    return evicted;
}

bool ParallelRecorder::AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                                      uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                                      bool top_down) {
    if (ssbo_pool_.MappedBase() == nullptr || ssbo_pool_.Capacity() == 0) return false;
    const uint32_t psz = ((alloc_sz < 256u ? 256u : alloc_sz) + 255u) & ~255u;
    uint64_t off = 0;
    auto try_alloc = [&](uint64_t* o) -> bool {
        return top_down ? ssbo_alloc_.AllocTop(psz, 256u, o) : ssbo_alloc_.Alloc(psz, 256u, o);
    };
    if (!try_alloc(&off)) {
        ReapRetiredSsboSlices(cur_frame);
        if (!try_alloc(&off)) {
            EvictColdRoSsbos(cur_frame, psz, top_down);
            if (!try_alloc(&off)) {
                // Progressive emergency reclaim of quiescent RO/GW entries before falling back
                // to a full mid-frame ResetSsboPoolSafe() (which invalidates earlier frame BDAs).
                EvictColdRoSsbos(cur_frame, psz, top_down, 1u, true, 60u);
                if (!try_alloc(&off)) {
                    EvictColdRoSsbos(cur_frame, psz, top_down, 0u, true, 4u);
                    if (!try_alloc(&off)) {
                        return false;
                    }
                }
            }
        }
    }
    if (!ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off), psz)) {
        ssbo_alloc_.Free(off, psz);
        return false;
    }
    if (out_cpu) *out_cpu = ssbo_pool_.MappedBase() + off;
    if (out_hva) *out_hva = ssbo_pool_.GpuBase() + off;
    if (out_off) *out_off = static_cast<size_t>(off);
    if (out_pool_sz) *out_pool_sz = psz;
    return true;
}

uint32_t ParallelRecorder::AllocSsboEntrySlot(PersistentSsboEntry&& ne) {
    ++storage_timing_.allocated;
#ifdef MARIACHII_HOST_BUILD
    const size_t slot = free_ssbo_entry_slots_.empty() ? ssbo_entries_.size() : free_ssbo_entry_slots_.back();
    if (slot < replay_input_live_.size()) replay_input_live_[slot] = 0u;
#endif
    if (!free_ssbo_entry_slots_.empty()) {
        const uint32_t idx = free_ssbo_entry_slots_.back();
        free_ssbo_entry_slots_.pop_back();
        ssbo_entries_[idx] = std::move(ne);
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(ssbo_entries_.size());
    ssbo_entries_.push_back(std::move(ne));
    return idx;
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
        ssbo_alloc_.Free(r.off, r.size);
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
                ssbo_alloc_.Free(e.host_off[0], e.pool_sz);
                freed_bytes += e.pool_sz;
                if (e.host_va[1] != 0) {
                    ssbo_alloc_.Free(e.host_off[1], e.pool_sz);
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

void ParallelRecorder::CommitDeferredGwGrowths() {
    if (deferred_gw_growths_.empty()) return;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    bool flushed = false;
    if (pool_base != nullptr) {
        bool inv_old = false;
        for (const auto& g : deferred_gw_growths_) {
            if (g.copy_old_prefix && g.old_bytes > 0u && g.old_off != g.new_off &&
                g.old_off + g.old_bytes <= cap && g.new_off + g.old_bytes <= cap) {
#ifndef MARIACHII_HOST_BUILD
                ssbo_pool_.FlushCpuRangeNoFence(g.old_off, g.old_bytes);
                inv_old = true;
#else
                if (!ssbo_pool_.IsCoherent()) ssbo_pool_.InvalidateCpuRange(g.old_off, g.old_bytes);
#endif
            }
        }
        if (inv_old) ssbo_pool_.FlushCpuFence();
        flushed = ApplyDeferredGwGrowthCopies(
            pool_base, cap, deferred_gw_growths_,
            [](size_t off, size_t len, void* u) {
                static_cast<ParallelRecorder*>(u)->ssbo_pool_.FlushCpuRangeNoFence(off, len);
            },
            this);
        if (flushed) ssbo_pool_.FlushCpuFence();
    }
    deferred_gw_growths_.clear();
}

void ParallelRecorder::CommitStagedSsboDeltas() {
    CommitDeferredGwGrowths();
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    bool flushed = false;
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        auto& sc = worker_ssbo_scratch_[w];
        if (sc.entry_count > 0u && sc.bytes != nullptr && pool_base != nullptr) {
            for (uint32_t i = 0; i < sc.entry_count; ++i) {
                const auto& d = sc.entries[i];
                if (d.host_off + d.size <= cap) {
                    std::memcpy(pool_base + d.host_off, sc.bytes + d.data_off, d.size);
                    ssbo_pool_.FlushCpuRangeNoFence(d.host_off, d.size);
                    flushed = true;
                }
            }
        }
        sc.entry_count = 0u;
        sc.byte_count = 0u;
    }
    if (flushed) ssbo_pool_.FlushCpuFence();
}

void ParallelRecorder::FinalizeOccQuerySlots() {
    if (total_occ_qslots_ == 0u || occ_query_pool_ == VK_NULL_HANDLE) return;
    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
        if (chunk_submitted_[ci] == 0u || chunk_occ_cnt_[ci] == 0u) continue;
        const uint32_t f0 = chunk_occ_first_[ci];
        const uint32_t cnt = chunk_occ_cnt_[ci];
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t qs = chunk_occ_spans_[f0 + k].qslot;
            if (qs >= total_occ_qslots_) continue;
            const uint8_t st = occ_qslot_state_[qs].load(std::memory_order_acquire);
            if ((st & 1u) != 0u) {
                occ_qslot_valid_[cur_slot_][qs] = ((st & 2u) == 0u) ? 1u : 0u;
            }
        }
    }
}

bool ParallelRecorder::EmitOccQueryResultsCopy() {
    if (total_occ_qslots_ == 0u || occ_query_pool_ == VK_NULL_HANDLE ||
        ctx_->CmdCopyQueryPoolResults == nullptr || occ_readback_buf_.Handle() == VK_NULL_HANDLE) {
        return false;
    }
    uint8_t qexec[kMaxOccQueries]{};
    uint32_t exec_cnt = 0u;
    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
        if (chunk_submitted_[ci] == 0u || chunk_occ_cnt_[ci] == 0u) continue;
        const uint32_t f0 = chunk_occ_first_[ci];
        const uint32_t cnt = chunk_occ_cnt_[ci];
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t qs = chunk_occ_spans_[f0 + k].qslot;
            if (qs >= total_occ_qslots_) continue;
            const uint8_t st = occ_qslot_state_[qs].load(std::memory_order_acquire);
            if ((st & 1u) != 0u) {
                qexec[qs] = 1u;
                ++exec_cnt;
                // Mark valid for exact 0-pixel culling only when zero draws in the span were skipped.
                occ_qslot_valid_[cur_slot_][qs] = ((st & 2u) == 0u) ? 1u : 0u;
            }
        }
    }
    if (exec_cnt == 0u) return false;
    VkMemoryBarrier omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &omb, 0, nullptr, 0, nullptr);
    const VkDeviceSize slot_off = static_cast<VkDeviceSize>(cur_slot_) * kOccReadbackSlotBytes;
    uint32_t qs = 0u;
    while (qs < total_occ_qslots_) {
        if (qexec[qs] == 0u) { ++qs; continue; }
        uint32_t qe = qs + 1u;
        while (qe < total_occ_qslots_ && qexec[qe] != 0u) ++qe;
        ctx_->CmdCopyQueryPoolResults(
            primary_cb_, occ_query_pool_, qs, qe - qs,
            occ_readback_buf_.Handle(),
            slot_off + static_cast<VkDeviceSize>(qs) * 16u,
            16u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        qs = qe;
    }
    VkMemoryBarrier post_omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_HOST_READ_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &post_omb, 0, nullptr, 0, nullptr);
    return true;
}

void ParallelRecorder::TrimIdleUboChunks() {
    ubo_ring_.ReapCompletedChunks();
    if (!deferred_ubo_trim_pending_) return;
    deferred_ubo_trim_pending_ = false;
    const size_t ubo_slice = UboSliceSize();
    auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
        const size_t sl = *static_cast<const size_t*>(u);
        for (uint32_t k = 1u; k < kUboSlots; ++k) {
            const size_t base = static_cast<size_t>(k) * sl;
            if (base >= off && base < off + sz) return false;
        }
        return true;
    };
    (void)ubo_ring_.TrimIdleChunks(completed_submit_serial_, deferred_ubo_trim_idle_ms_, 1u,
                                   can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
}


} // namespace mariachii::gpu
