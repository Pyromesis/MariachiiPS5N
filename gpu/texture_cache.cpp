// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/texture_format_internal.h"
#include "memory/scene_residency.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/memory_account.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/memory.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>
#include <sys/mman.h>

namespace mariachii::gpu {

using texture_internal::MapTicFormat;

void TextureCache::FreeCpuShadow(CachedTexture& e) {
    if (e.cpu_shadow_ptr != nullptr) {
        if (e.shadow_is_mmap) munmap(e.cpu_shadow_ptr, e.cpu_shadow_bytes);
        else std::free(e.cpu_shadow_ptr);
        e.cpu_shadow_ptr = nullptr;
        e.cpu_shadow_bytes = 0;
        e.shadow_is_mmap = false;
        e.shadow_is_stripe_hash = false;
    }
}

void TextureCache::SourceHints::Add(uint64_t cpu, uint64_t contig, uint32_t width, uint32_t height,
                                    uint32_t format, uint32_t component, bool srgb) {
    constexpr uint64_t kLimit = 1ull << 38;
    constexpr uint32_t kMinHint = 128u << 10;
    if (remaining < kMinHint || count == 8u || cpu < 0x100000ull || cpu >= kLimit ||
        contig < kMinHint || width > 65536u || height > 65536u) return;
    for (uint32_t i = 0; i < count; ++i)
        if (spans[i].cpu == cpu) return;
    const auto info = MapTicFormat(format, component, srgb);
    if (info.vk_fmt == VK_FORMAT_UNDEFINED) return;
    // Request only the first layer's dense footprint, excluding mip chains,
    // block-linear padding and all bytes beyond the contiguous mapping.
    const uint64_t cols = (width + info.block_w - 1u) / info.block_w;
    const uint64_t rows = (height + info.block_h - 1u) / info.block_h;
    const uint64_t bytes = std::min<uint64_t>({cols * rows * info.bpb, contig, kLimit - cpu,
                                               remaining, 1u << 20});
    if (bytes < kMinHint) return;
    spans[count++] = {cpu, static_cast<uint32_t>(bytes)};
    remaining -= static_cast<uint32_t>(bytes);
}

const CachedTexture* TextureCache::Find(uint64_t gpu_va, uint32_t width, uint32_t height, uint64_t view_key) const {
    if (hash_slots_.empty()) return nullptr;
    size_t slot = HashKey(gpu_va, width, height, view_key);
    for (size_t probe = 0; probe < kHashBuckets; ++probe) {
        const int32_t idx = hash_slots_[slot];
        if (idx < 0) return nullptr;
        const auto& e = entries_[static_cast<size_t>(idx)];
        if (e.gpu_va == gpu_va && e.width == width && e.height == height &&
            (view_key == 0 || e.view_key == view_key)) {
            if (__atomic_load_n(&e.last_frame, __ATOMIC_RELAXED) != cur_frame_)
                __atomic_store_n(&e.last_frame, cur_frame_, __ATOMIC_RELAXED);
            return &e;
        }
        slot = (slot + 1u) & (kHashBuckets - 1u);
    }
    return nullptr;
}

const CachedTexture* TextureCache::InsertEntry(const CachedTexture& tex, const VkImageCreateInfo* image,
                                               const VkImageViewCreateInfo* view) {
    int32_t idx = -1;
    if (!free_slots_.empty()) {
        idx = static_cast<int32_t>(free_slots_.back());
        free_slots_.pop_back();
        entries_[static_cast<size_t>(idx)] = tex;
    } else if (entries_.size() < kMaxTextures) {
        idx = static_cast<int32_t>(entries_.size());
        entries_.push_back(tex);
        views_.emplace_back();
    } else {
        return nullptr;
    }
    auto& v = views_[static_cast<size_t>(idx)];
    v = {};
    if (image && view) {
        entries_[static_cast<size_t>(idx)].view_is_2d = (view->viewType == VK_IMAGE_VIEW_TYPE_2D);
        const auto& range = view->subresourceRange;
        const auto& swizzle = view->components;
        v = {image->format,
             static_cast<uint16_t>(image->extent.width), static_cast<uint16_t>(image->extent.height),
             static_cast<uint16_t>(image->extent.depth), static_cast<uint16_t>(image->arrayLayers),
             static_cast<uint8_t>(range.aspectMask), static_cast<uint8_t>(view->viewType),
             static_cast<uint8_t>(image->mipLevels), static_cast<uint8_t>(range.baseMipLevel),
             static_cast<uint8_t>(range.levelCount), static_cast<uint8_t>(swizzle.r),
             static_cast<uint8_t>(swizzle.g), static_cast<uint8_t>(swizzle.b), static_cast<uint8_t>(swizzle.a)};
    }
    if (tex.track_cpu_dirty) {
        const uint32_t uidx = static_cast<uint32_t>(idx);
        bool already = false;
        for (uint32_t s : dirty_pitch_slots_) {
            if (s == uidx) { already = true; break; }
        }
        if (!already) dirty_pitch_slots_.push_back(uidx);
    }
    ++active_count_;
    size_t slot = HashKey(tex.gpu_va, tex.width, tex.height, tex.view_key);
    LearnReuse(entries_[static_cast<size_t>(idx)], slot);
    while (hash_slots_[slot] >= 0) {
        slot = (slot + 1u) & (kHashBuckets - 1u);
    }
    hash_slots_[slot] = idx;
    return &entries_[static_cast<size_t>(idx)];
}

// An eviction hint only. Never accept pixels or suppress an upload based on
// this tag. Reuse existing full-span hashes and leave partial spans unknown.
static uint32_t ReuseTag(const CachedTexture& e) {
    if (!e.has_content_hash || !e.hash_bytes || e.hash_bytes != e.guest_bytes) return 0;
    const uint64_t h = e.content_hash ^ (e.guest_bytes * 0x9e3779b97f4a7c15ull);
    const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    return tag ? tag : 1u;
}

void TextureCache::RememberEviction(const CachedTexture& e) {
    ++frame_evictions_;
    evicted_views_[HashKey(e.gpu_va, e.width, e.height, e.view_key)] =
        {e.gpu_va, e.view_key, e.width, e.height, e.last_frame, ReuseTag(e)};
}

void TextureCache::LearnReuse(CachedTexture& e, size_t slot) {
    auto& prior = evicted_views_[slot];
    if (!e.image || !e.gpu_va || prior.va != e.gpu_va || prior.key != e.view_key ||
        prior.width != e.width || prior.height != e.height) return;
    ++frame_reuploads_;
    const uint32_t tag = ReuseTag(e);
    if (prior.tag && tag && tag != prior.tag) {
        ++frame_changed_;
        e.reuse_age = 0;
    } else {
        if (prior.tag && tag) ++frame_matching_;
        e.reuse_age = ReuseAge(cur_frame_, prior.last_use);
    }
    prior = {};
}

void TextureCache::SyncMemoryAccount() const {
    const uint64_t slab_free = (slab_total_bytes_ > slab_used_bytes_)
                                   ? (slab_total_bytes_ - slab_used_bytes_)
                                   : 0ull;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexSlabsUsed, slab_used_bytes_);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexSlabsFree, slab_free);
    platform::MemoryAccount::SetPoolBytes(
        platform::MemPool::TexDedicated,
        dedicated_vram_bytes_ + sparse_vram_bytes_ + astc_scratch_bytes_);
}

void TextureCache::ReleaseEmptySlabs(bool keep_one_per_class, uint32_t max_free) {
    if (!ctx_ || !ctx_->device || slabs_.empty() || max_free == 0u) return;
    uint32_t kept[kSlabClasses]{};
    uint32_t freed = 0u;
    for (auto& sl : slabs_) {
        if (freed >= max_free) break;
        if (sl.memory == VK_NULL_HANDLE || sl.used_blocks != 0u) continue;
        if (keep_one_per_class && sl.size_class < kSlabClasses && kept[sl.size_class] == 0u) {
            kept[sl.size_class] = 1u;
            continue;
        }
        ctx_->FreeMemory(ctx_->device, sl.memory, nullptr);
        if (slab_total_bytes_ >= sl.slab_bytes) slab_total_bytes_ -= sl.slab_bytes;
        else slab_total_bytes_ = 0;
        sl.memory = VK_NULL_HANDLE;
        sl.slab_bytes = 0;
        sl.total_blocks = 0;
        sl.used_blocks = 0;
        sl.free_mask[0] = 0;
        sl.free_mask[1] = 0;
        sl.draining = false;
        ++freed;
    }
    if (freed > 0u) {
        ++generation_;
        SyncMemoryAccount();
    }
}

uint32_t TextureCache::DefragSparseSlabs(DefragCmdBufFn get_cb, void* cb_user,
                                         uint32_t max_textures, uint64_t max_bytes,
                                         uint64_t min_free_bytes) {
    if (!ctx_ || !ctx_->device || !ctx_->CmdCopyImage || !get_cb ||
        slabs_.empty() || entries_.size() <= kReservedTextures ||
        entries_.size() != views_.size() || max_textures == 0u || max_bytes == 0u) {
        return 0u;
    }
    if (SlabFreeBytes() < min_free_bytes) return 0u;
    if (min_free_bytes > 0u && frame_uploads_ >= 8u) return 0u;

    const size_t nslabs = slabs_.size();
    std::vector<uint32_t> live_cnt(nslabs, 0u);
    std::vector<uint8_t> non_migratable(nslabs, 0u);
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (!e.gpu_va || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= nslabs) continue;
        const size_t si = static_cast<size_t>(e.slab_id);
        ++live_cnt[si];
        const auto& v = views_[i];
        const bool ok_type =
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_3D);
        if (!e.image || !e.view || !e.memory || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0 || !ok_type ||
            v.format == VK_FORMAT_UNDEFINED || v.aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
            v.width == 0u || v.height == 0u || v.depth == 0u || v.layers == 0u ||
            v.mips == 0u || v.mips > 16u || v.view_mips == 0u ||
            v.base_mip >= v.mips || v.base_mip + v.view_mips > v.mips) {
            non_migratable[si] = 1u;
        }
    }

    // Clear stale draining flags on slabs that contain non-migratable entries so they can be reused.
    for (size_t si = 0; si < nslabs; ++si) {
        if (slabs_[si].draining && non_migratable[si]) {
            slabs_[si].draining = false;
        }
    }

    // Compute available free blocks across non-draining slabs per (size_class, mem_type).
    auto count_other_free = [&](size_t skip_si, uint32_t cls, uint32_t mt) -> uint32_t {
        uint32_t free_blks = 0u;
        for (size_t si = 0; si < nslabs; ++si) {
            if (si == skip_si) continue;
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.size_class != cls || sl.mem_type != mt) continue;
            // Right-sized single-image slabs may be too small for a class peer.
            if (sl.block_bytes >= SlabBlockBytes(cls) && sl.total_blocks > sl.used_blocks)
                free_blks += (sl.total_blocks - sl.used_blocks);
        }
        return free_blks;
    };

    // Prioritize slabs already draining with remaining live entries, then the sparsest <= 50%-occupied
    // multi-block slab whose entire live set fits into existing free blocks of other same-class slabs.
    struct Cand {
        bool already_draining;
        uint32_t occ_permille;
        uint32_t live;
        size_t si;
    };
    std::vector<Cand> cands;
    for (size_t si = 0; si < nslabs; ++si) {
        const auto& sl = slabs_[si];
        if (sl.memory == VK_NULL_HANDLE || sl.total_blocks < 2u || live_cnt[si] == 0u || non_migratable[si]) {
            continue;
        }
        const bool eligible = sl.draining || (live_cnt[si] * 2u <= sl.total_blocks);
        if (!eligible) continue;
        if (count_other_free(si, sl.size_class, sl.mem_type) < live_cnt[si]) {
            if (sl.draining) slabs_[si].draining = false;
            continue;
        }
        const uint32_t occ = static_cast<uint32_t>((live_cnt[si] * 1000ull) / sl.total_blocks);
        cands.push_back({sl.draining, occ, live_cnt[si], si});
    }
    if (cands.empty()) return 0u;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.already_draining != b.already_draining) return a.already_draining;
        if (a.occ_permille != b.occ_permille) return a.occ_permille < b.occ_permille;
        if (a.live != b.live) return a.live < b.live;
        return a.si > b.si;
    });

    auto alloc_in_other_slab = [&](size_t skip_si, uint32_t cls, uint32_t mt,
                                   const VkMemoryRequirements& ireq,
                                   VkDeviceMemory* out_mem, uint64_t* out_off,
                                   int32_t* out_sid, uint64_t* out_alloc) -> bool {
        size_t best_si = slabs_.size();
        uint32_t best_used = 0u;
        for (size_t si = 0; si < slabs_.size(); ++si) {
            if (si == skip_si) continue;
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.size_class != cls || sl.mem_type != mt ||
                sl.used_blocks >= sl.total_blocks || sl.block_bytes < ireq.size ||
                (ireq.alignment && sl.block_bytes % ireq.alignment != 0) || !(sl.free_mask[0] | sl.free_mask[1])) {
                continue;
            }
            if (best_si == slabs_.size() || sl.used_blocks > best_used ||
                (sl.used_blocks == best_used && si < best_si)) {
                best_si = si;
                best_used = sl.used_blocks;
            }
        }
        if (best_si == slabs_.size()) return false;
        auto& dst = slabs_[best_si];
        uint32_t blk = UINT32_MAX;
        if (dst.free_mask[0] != 0ull) {
            blk = static_cast<uint32_t>(__builtin_ctzll(dst.free_mask[0]));
            dst.free_mask[0] &= ~(1ull << blk);
        } else if (dst.free_mask[1] != 0ull) {
            const uint32_t b1 = static_cast<uint32_t>(__builtin_ctzll(dst.free_mask[1]));
            dst.free_mask[1] &= ~(1ull << b1);
            blk = 64u + b1;
        }
        if (blk >= dst.total_blocks) return false;
        ++dst.used_blocks;
        slab_used_bytes_ += dst.block_bytes;
        *out_mem = dst.memory;
        *out_off = static_cast<uint64_t>(blk) * dst.block_bytes;
        *out_sid = static_cast<int32_t>(best_si);
        *out_alloc = dst.block_bytes;
        return true;
    };

    uint32_t migrated = 0u;
    uint64_t copied_bytes = 0u;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    for (const auto& cand : cands) {
        if (migrated >= max_textures || copied_bytes >= max_bytes) break;
        const size_t src_si = cand.si;
        const uint32_t src_cls = slabs_[src_si].size_class;
        const uint32_t src_mt = slabs_[src_si].mem_type;
        if (count_other_free(src_si, src_cls, src_mt) < live_cnt[src_si]) continue;
        slabs_[src_si].draining = true;

        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            if (migrated >= max_textures || copied_bytes >= max_bytes) break;
            auto& e = entries_[i];
            if (!e.gpu_va || e.slab_id != static_cast<int32_t>(src_si)) continue;
            const auto& v = views_[i];
            const bool is_3d = (v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_3D));
            const bool is_1d = (v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_1D) ||
                                v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_1D_ARRAY));
            const bool is_cube = (v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE) ||
                                  v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE_ARRAY));

            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = is_cube ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u;
            ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : (is_1d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D);
            ici.format = v.format;
            ici.extent = {v.width, v.height, is_3d ? static_cast<uint32_t>(v.depth) : 1u};
            ici.mipLevels = v.mips;
            ici.arrayLayers = is_3d ? 1u : static_cast<uint32_t>(v.layers);
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VkImage new_img = VK_NULL_HANDLE;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &new_img) != VK_SUCCESS || !new_img) {
                continue;
            }
            VkMemoryRequirements ireq{};
            ctx_->GetImageMemoryRequirements(ctx_->device, new_img, &ireq);
            VkDeviceMemory new_mem = VK_NULL_HANDLE;
            uint64_t new_off = 0;
            int32_t new_sid = -1;
            uint64_t new_alloc = 0;
            if ((ireq.memoryTypeBits & (1u << src_mt)) == 0u ||
                !alloc_in_other_slab(src_si, src_cls, src_mt, ireq, &new_mem, &new_off, &new_sid, &new_alloc)) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                slabs_[src_si].draining = false;
                break;
            }
            if (ctx_->BindImageMemory(ctx_->device, new_img, new_mem, new_off) != VK_SUCCESS) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                continue;
            }
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = new_img;
            ivci.viewType = static_cast<VkImageViewType>(v.type);
            ivci.format = v.format;
            ivci.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                               static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
            ivci.subresourceRange = {v.aspect, v.base_mip, v.view_mips, 0u, ici.arrayLayers};
            VkImageView new_view = VK_NULL_HANDLE;
            if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &new_view) != VK_SUCCESS || !new_view) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                continue;
            }
            VkImageView new_view_arr = VK_NULL_HANDLE;
            if (e.view_2d_array != VK_NULL_HANDLE) {
                VkImageViewCreateInfo avci = ivci;
                avci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                if (ctx_->CreateImageView(ctx_->device, &avci, nullptr, &new_view_arr) != VK_SUCCESS ||
                    !new_view_arr) {
                    ctx_->DestroyImageView(ctx_->device, new_view, nullptr);
                    ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                    ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                    continue;
                }
            }
            if (cb == VK_NULL_HANDLE) {
                cb = get_cb(cb_user);
                if (cb == VK_NULL_HANDLE) {
                    if (new_view_arr) ctx_->DestroyImageView(ctx_->device, new_view_arr, nullptr);
                    ctx_->DestroyImageView(ctx_->device, new_view, nullptr);
                    ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                    ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                    return migrated;
                }
            }

            VkImageMemoryBarrier pre[2]{};
            pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                   VK_ACCESS_SHADER_WRITE_BIT;
            pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[0].image = e.image;
            pre[0].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[1].srcAccessMask = 0u;
            pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[1].image = new_img;
            pre[1].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            ctx_->CmdPipelineBarrier(
                cb,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2u, pre);

            VkImageCopy regions[16]{};
            for (uint32_t m = 0u; m < v.mips; ++m) {
                const uint32_t mw = std::max(1u, static_cast<uint32_t>(v.width) >> m);
                const uint32_t mh = std::max(1u, static_cast<uint32_t>(v.height) >> m);
                const uint32_t md = is_3d ? std::max(1u, static_cast<uint32_t>(v.depth) >> m) : 1u;
                regions[m].srcSubresource = {v.aspect, m, 0u, ici.arrayLayers};
                regions[m].srcOffset = {0, 0, 0};
                regions[m].dstSubresource = {v.aspect, m, 0u, ici.arrayLayers};
                regions[m].dstOffset = {0, 0, 0};
                regions[m].extent = {mw, mh, md};
            }
            ctx_->CmdCopyImage(cb, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               new_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               v.mips, regions);

            VkImageMemoryBarrier post[2]{};
            post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[0].image = new_img;
            post[0].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[1].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[1].image = e.image;
            post[1].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            ctx_->CmdPipelineBarrier(
                cb,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 2u, post);

            // Retire old handles strictly at cur_frame_ because upload_cb_ reads old_img on cur_frame_.
            retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
            if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
            else vram_bytes_ = 0;
            vram_bytes_ += new_alloc;

            e.image = new_img;
            e.memory = new_mem;
            e.mem_offset = new_off;
            e.slab_id = new_sid;
            e.alloc_bytes = new_alloc;
            e.view = new_view;
            e.view_2d_array = new_view_arr;

            ++migrated;
            ++defrag_migrated_total_;
            copied_bytes += new_alloc;
            if (live_cnt[src_si] > 0u) --live_cnt[src_si];
        }
    }

    if (migrated > 0u) {
        ++generation_;
        ++evict_epoch_;
        SyncMemoryAccount();
    }
    return migrated;
}

bool TextureCache::AllocImageMem(const VkMemoryRequirements& ireq, VkDeviceMemory* out_mem,
                                 uint64_t* out_offset, int32_t* out_slab_id,
                                 uint64_t* out_alloc_bytes, uint32_t* out_mem_type) {
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) return false;
    const uint32_t cls = SlabClassForReq(ireq.size, ireq.alignment);

    auto try_take_from_slab = [&](bool allow_larger = false) -> bool {
        if (cls >= kSlabClasses) return false;
        // Fullest-box-first selection: pack into the fullest non-full slab so sparse slabs
        // drain monotonically to 0 and ReleaseEmptySlabs returns whole contiguous chunks.
        size_t best_si = slabs_.size();
        uint32_t best_used = 0u;
        for (size_t si = 0; si < slabs_.size(); ++si) {
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.mem_type != mt || sl.used_blocks >= sl.total_blocks ||
                (!allow_larger && sl.size_class != cls) || sl.block_bytes < ireq.size ||
                (ireq.alignment && sl.block_bytes % ireq.alignment != 0) || !(sl.free_mask[0] | sl.free_mask[1])) {
                continue;
            }
            if (best_si == slabs_.size() || sl.block_bytes < slabs_[best_si].block_bytes ||
                (sl.block_bytes == slabs_[best_si].block_bytes && sl.used_blocks > best_used)) {
                best_si = si;
                best_used = sl.used_blocks;
            }
        }
        if (best_si == slabs_.size()) return false;
        auto& sl = slabs_[best_si];
        uint32_t blk = UINT32_MAX;
        if (sl.free_mask[0] != 0ull) {
            blk = static_cast<uint32_t>(__builtin_ctzll(sl.free_mask[0]));
            sl.free_mask[0] &= ~(1ull << blk);
        } else if (sl.free_mask[1] != 0ull) {
            const uint32_t b1 = static_cast<uint32_t>(__builtin_ctzll(sl.free_mask[1]));
            sl.free_mask[1] &= ~(1ull << b1);
            blk = 64u + b1;
        }
        if (blk < sl.total_blocks) {
            ++sl.used_blocks;
            slab_used_bytes_ += sl.block_bytes;
            SyncMemoryAccount();
            *out_mem = sl.memory;
            *out_offset = static_cast<uint64_t>(blk) * sl.block_bytes;
            *out_slab_id = static_cast<int32_t>(best_si);
            *out_alloc_bytes = sl.block_bytes;
            *out_mem_type = mt;
            return true;
        }
        return false;
    };

    auto reap_safe_retired = [&]() {
        if (retired_.empty()) return;
        size_t rw = 0;
        for (size_t ri = 0; ri < retired_.size(); ++ri) {
            const auto& r = retired_[ri];
            if (r.retire_frame + 4u <= cur_frame_) {
                if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
                if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
                if (r.view || r.view2) ++view_destroy_epoch_;
                if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
                if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
            } else {
                retired_[rw++] = r;
            }
        }
        if (rw != retired_.size()) {
            retired_.resize(rw);
            ++generation_;
        }
    };

    if (cls < kSlabClasses) {
        if (try_take_from_slab()) return true;
        uint64_t dm_largest = 0;
#ifndef MARIACHII_HOST_BUILD
        uint64_t free = 0, largest = 0;
        const bool have_dm = platform::MemoryAccount::QueryImageHeadroom(free, &largest);
        if (have_dm) dm_largest = largest;
        if (have_dm && free < (960ull << 20)) {
            const uint64_t start = platform::NowNs();
            auto finish = [&](bool denied) {
                platform::MemoryAccount::RecordImageReclaim(platform::NowNs() - start, denied);
            };
            // Repeat the scan only if the frame, retirement set or slab occupancy
            // changed. Always retry compatible blocks and check current physical DM.
            const bool scan = last_slab_reap_frame_ != cur_frame_ ||
                              last_slab_reap_generation_ != generation_ ||
                              last_slab_reap_used_ != slab_used_bytes_;
            if (scan) reap_safe_retired();
            if (try_take_from_slab(largest < SlabTotalBytes(cls) || free < (256ull << 20))) {
                finish(false);
                return true;
            }
            if (scan) {
                const auto old_total = slab_total_bytes_;
                ReleaseEmptySlabs(false, 16u);
                // A capped release can leave more empty slabs for the next retry.
                last_slab_reap_frame_ = old_total == slab_total_bytes_ ? cur_frame_ : UINT32_MAX;
                last_slab_reap_generation_ = generation_;
                last_slab_reap_used_ = slab_used_bytes_;
                if (platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
            }
            if (free < (256ull << 20) && ReleaseUnusedAstcWorkspace() &&
                platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
            if (free < (256ull << 20)) {
                const bool hard_dm_low = free < (144ull << 20);
                const uint64_t evict_floor = hard_dm_low ? (512ull << 20) : (1152ull << 20);
                const uint32_t evict_cd = hard_dm_low ? 4u : 90u;
                if (vram_bytes_ > evict_floor &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + evict_cd)) {
                    EvictStale(hard_dm_low ? 180u : 600u, /*emergency_lru=*/hard_dm_low);
                    reap_safe_retired();
                    if (try_take_from_slab(true)) {
                        finish(false);
                        return true;
                    }
                    ReleaseEmptySlabs(false, 16u);
                    if (platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
                }
            }
            const bool denied = free < platform::MemoryAccount::GpuRequest::kCommandReserve;
            finish(denied);
            if (denied) {
                dm_reserve_hit_frame_ = cur_frame_;
                return false;
            }
        }
#endif
        // Allocate a fresh homogeneous slab for this size class (tightened <= 2 MiB / 1x exact-fit
        // below 10 GiB DM Free and capped to largest contiguous Direct Memory extent when fragmented).
        uint64_t slab_dm_free = UINT64_MAX;
#ifndef MARIACHII_HOST_BUILD
        if (have_dm) {
            slab_dm_free = free;
        } else {
            uint64_t cf = UINT64_MAX;
            if (platform::GetCachedDmStats(&cf)) slab_dm_free = cf;
        }
#endif
        uint64_t slab_sz = EffectiveSlabBytes(cls, slab_dm_free);
        uint64_t blk_sz = SlabBlockBytes(cls);
        uint32_t total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
        if (dm_largest >= blk_sz && dm_largest < slab_sz && total_blks > 1u) {
            const uint32_t fit_blks = static_cast<uint32_t>(dm_largest / blk_sz);
            if (fit_blks >= 1u && fit_blks < total_blks) {
                total_blks = fit_blks;
                slab_sz = blk_sz * total_blks;
            }
        }
        if (total_blks == 1u)
            slab_sz = blk_sz = ImageStride(cls, total_blks, ireq.size, ireq.alignment);
        VkMemoryAllocateInfo sai{};
        sai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        sai.allocationSize = slab_sz;
        sai.memoryTypeIndex = mt;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkResult sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
        if (sr != VK_SUCCESS) {
            reap_safe_retired();
            if (try_take_from_slab(true)) return true;
            ReleaseEmptySlabs(false);
            sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
            if (sr != VK_SUCCESS && total_blks > 1u) {
                // Retry with an integral number of blocks, even for small or non-power-of-two bins.
                slab_sz = blk_sz * std::max<uint64_t>(1u, std::min<uint64_t>(total_blks / 2u, 1048576u / blk_sz));
                total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
                if (total_blks == 1u)
                    slab_sz = blk_sz = ImageStride(cls, total_blks, ireq.size, ireq.alignment);
                sai.allocationSize = slab_sz;
                sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
            }
        }
        if (sr == VK_SUCCESS && smem != VK_NULL_HANDLE) {
            size_t si = slabs_.size();
            for (size_t k = 0; k < slabs_.size(); ++k) {
                if (slabs_[k].memory == VK_NULL_HANDLE) {
                    si = k;
                    break;
                }
            }
            if (si == slabs_.size()) slabs_.push_back({});
            auto& sl = slabs_[si];
            sl.memory = smem;
            sl.slab_bytes = slab_sz;
            sl.block_bytes = blk_sz;
            sl.mem_type = mt;
            sl.size_class = cls;
            sl.total_blocks = total_blks;
            sl.used_blocks = 1u; // reserve block 0 immediately
            sl.free_mask[0] = (total_blks >= 64u) ? ~1ull : (((1ull << total_blks) - 1ull) & ~1ull);
            sl.free_mask[1] = (total_blks > 64u)
                                  ? ((total_blks >= 128u) ? ~0ull : ((1ull << (total_blks - 64u)) - 1ull))
                                  : 0ull;
            sl.draining = false;
            slab_total_bytes_ += slab_sz;
            slab_used_bytes_ += blk_sz;
            SyncMemoryAccount();
            *out_mem = smem;
            *out_offset = 0ull;
            *out_slab_id = static_cast<int32_t>(si);
            *out_alloc_bytes = blk_sz;
            *out_mem_type = mt;
            return true;
        }
        // Slab allocation failed under tight Direct Memory: fall through to exact-size direct alloc
    }

    VkMemoryAllocateInfo iai{};
    iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    iai.allocationSize = ireq.size;
    iai.memoryTypeIndex = mt;
#ifndef MARIACHII_HOST_BUILD
    {
        uint64_t cached_free = 0;
        if (platform::MemoryAccount::QueryImageHeadroom(cached_free) &&
            cached_free < 192ull * 1024 * 1024) {
            reap_safe_retired();
            ReleaseEmptySlabs(false);
            if (cls < kSlabClasses && try_take_from_slab(true)) return true;
            platform::MemoryAccount::QueryImageHeadroom(cached_free);
            if (ReleaseUnusedAstcWorkspace()) platform::MemoryAccount::QueryImageHeadroom(cached_free);
            if (cached_free < 160ull * 1024 * 1024) {
                const bool hard_dm_low = cached_free < (144ull << 20);
                const uint64_t evict_floor = hard_dm_low ? (512ull << 20) : (1152ull << 20);
                const uint32_t evict_cd = hard_dm_low ? 4u : 90u;
                if (vram_bytes_ > evict_floor &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + evict_cd)) {
                    EvictStale(hard_dm_low ? 180u : 300u, /*emergency_lru=*/hard_dm_low);
                    reap_safe_retired();
                    if (cls < kSlabClasses && try_take_from_slab(true)) return true;
                    ReleaseEmptySlabs(false);
                    platform::MemoryAccount::QueryImageHeadroom(cached_free);
                }
            }
            if (cached_free < platform::MemoryAccount::GpuRequest::kCommandReserve) {
                dm_reserve_hit_frame_ = cur_frame_;
                return false;
            }
        }
    }
#endif
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) != VK_SUCCESS) {
        reap_safe_retired();
        ReleaseEmptySlabs(false);
        if (cls < kSlabClasses && try_take_from_slab()) return true;
        (void)ReleaseUnusedAstcWorkspace();
        if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) != VK_SUCCESS) {
            if (oom_wait_idle_frame_ != cur_frame_) {
                oom_wait_idle_frame_ = cur_frame_;
                if (retired_.empty()) {
                    EvictStale(45u, /*emergency_lru=*/true);
                }
                if (!retired_.empty()) {
                    ctx_->LockQueue();
                    ctx_->WaitDevice();
                    ctx_->UnlockQueue();
                    ReapAllRetired();
                    ReleaseEmptySlabs(false);
                    if (cls < kSlabClasses && try_take_from_slab()) return true;
                    if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) == VK_SUCCESS) {
                        dedicated_vram_bytes_ += ireq.size;
                        SyncMemoryAccount();
                        *out_mem = mem;
                        *out_offset = 0ull;
                        *out_slab_id = -1;
                        *out_alloc_bytes = ireq.size;
                        *out_mem_type = mt;
                        return true;
                    }
                }
            }
            return false;
        }
    }
    dedicated_vram_bytes_ += ireq.size;
    SyncMemoryAccount();
    *out_mem = mem;
    *out_offset = 0ull;
    *out_slab_id = -1;
    *out_alloc_bytes = ireq.size;
    *out_mem_type = mt;
    return true;
}

void TextureCache::ReturnImageMem(VkDeviceMemory mem, uint64_t mem_offset, int32_t slab_id,
                                  uint64_t alloc_bytes, uint32_t /*mem_type*/) {
    if (!mem) return;
    if (slab_id >= 0 && static_cast<size_t>(slab_id) < slabs_.size()) {
        auto& sl = slabs_[static_cast<size_t>(slab_id)];
        if (sl.memory == mem && sl.block_bytes > 0u) {
            const uint32_t blk = static_cast<uint32_t>(mem_offset / sl.block_bytes);
            if (blk < sl.total_blocks) {
                const uint64_t bit = 1ull << (blk & 63u);
                if ((sl.free_mask[blk >> 6] & bit) == 0ull) {
                    sl.free_mask[blk >> 6] |= bit;
                    if (sl.used_blocks > 0u) --sl.used_blocks;
                    if (slab_used_bytes_ >= sl.block_bytes) slab_used_bytes_ -= sl.block_bytes;
                    else slab_used_bytes_ = 0;
                    SyncMemoryAccount();
                }
            }
        }
        return;
    }
    if (dedicated_vram_bytes_ >= alloc_bytes) dedicated_vram_bytes_ -= alloc_bytes;
    else dedicated_vram_bytes_ = 0;
    ctx_->FreeMemory(ctx_->device, mem, nullptr);
    SyncMemoryAccount();
}

void TextureCache::ReapAllRetired() {
    if (!ctx_ || !ctx_->device) return;
    if (!retired_.empty()) {
        ++generation_;
        ++view_destroy_epoch_;
        ++evict_epoch_;
    }
    for (auto& r : retired_) {
        if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
        if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
        if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
        if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
    }
    retired_.clear();
    for (auto& rs : retired_staging_) {
        if (rs.buf) rs.buf->Shutdown();
    }
    retired_staging_.clear();
    ReleaseEmptySlabs(false);
}

void TextureCache::ReapRetired() {
    if (!ctx_ || !ctx_->device) return;
    bool dm_tight = false;
    bool dm_want_headroom = false;
#ifndef MARIACHII_HOST_BUILD
    uint64_t dm_free = 0, dm_largest = 0;
    if (platform::GetCachedDmStats(&dm_free, &dm_largest)) {
        const uint64_t now_ns = platform::NowNs();
        const uint64_t elapsed_sec =
            (init_ns_ != 0ull && now_ns > init_ns_) ? ((now_ns - init_ns_) / 1'000'000'000ull) : 0ull;
        const auto policy = HOT_PARAM(scene_residency);
        const bool gameplay_active = (cur_frame_ > adaptive_grace_until_frame_) &&
            (elapsed_sec >= 85ull || memory::SceneResidency::Early(steady_rendering_, dm_free, dm_largest, policy));
        const uint64_t dm_low_bytes = memory::SceneResidency::TextureLimits(
            steady_rendering_, gameplay_active, dm_largest, vram_bytes_, soft_vram_budget_bytes_,
            HOT_PARAM(dm_pressure_low_mib), HOT_PARAM(dm_pressure_high_mib), policy).low;
        dm_tight = (dm_free < 512ull * 1024 * 1024 || dm_largest < 32ull * 1024 * 1024);
        dm_want_headroom = gameplay_active ? (dm_free < dm_low_bytes) : (dm_free < 5632ull * 1024 * 1024);
    }
#endif
    if (!retired_staging_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_staging_.size(); ++i) {
            if (retired_staging_[i].retire_frame + 4u <= cur_frame_) {
                if (retired_staging_[i].buf) retired_staging_[i].buf->Shutdown();
            } else {
                if (w != i) retired_staging_[w] = std::move(retired_staging_[i]);
                ++w;
            }
        }
        retired_staging_.resize(w);
    }
    if (!retired_.empty()) {
        // Returning slab-backed blocks flips 1 bit (zero syscalls), so drain them immediately
        // once GPU-quiescent so area transitions never stall with hundreds of MiB pinned in retired_.
        const uint32_t reap_pace = HOT_PARAM(tex_reap_pace);
        const uint32_t kMaxDirectReaps = (dm_tight || retired_.size() > 64u) ? reap_pace : std::min<uint32_t>(8u, reap_pace);
        const uint32_t kMaxSlabReaps = 2048u;
        const uint32_t safe_delay = dm_tight ? 3u : 4u;
        uint32_t direct_reaped = 0;
        uint32_t slab_reaped = 0;
        size_t write = 0;
        for (size_t i = 0; i < retired_.size(); ++i) {
            const auto& r = retired_[i];
            const bool is_slab = (r.slab_id >= 0);
            const bool can_reap = is_slab ? (slab_reaped < kMaxSlabReaps) : (direct_reaped < kMaxDirectReaps);
            if (can_reap && r.retire_frame + safe_delay <= cur_frame_) {
                if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
                if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
                if (r.view || r.view2) ++view_destroy_epoch_;
                if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
                if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
                if (is_slab) ++slab_reaped;
                else ++direct_reaped;
            } else {
                retired_[write++] = r;
            }
        }
        // Eviction/migration/invalidation already bumped generation_ when removing live entries,
        // and destroying VkImageView handles above already bumped view_destroy_epoch_ for cis_epoch.
        // Avoid flushing DrawBindingPlan caches again 4 frames later during deferred reaping.
        (void)slab_reaped;
        (void)direct_reaped;
        retired_.resize(write);
    }
    if ((dm_tight || dm_want_headroom) && SlabFreeBytes() >= 16ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/false, /*max_free=*/64u);
    } else if (SlabFreeBytes() >= 128ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/32u);
    } else if (SlabFreeBytes() >= 32ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/2u);
    } else if (SlabFreeBytes() >= 16ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/1u);
    }
}

uint32_t TextureCache::InvalidateRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                                        bool keep_dirty_pitch_r8) {
    if (!ctx_ || !ctx_->device || !ranges || count == 0) return 0u;
    if (!sparse_arrays_.empty() || !sparse_volumes_.empty()) {
        NotifySparseRangesMapped(ranges, count);
    }
    if (entries_.size() <= kReservedTextures) return 0u;
    uint64_t min_r0 = UINT64_MAX;
    uint64_t max_r1 = 0ull;
    for (size_t r = 0; r < count; ++r) {
        const uint64_t r0 = ranges[r].first;
        const uint64_t r1 = r0 + ranges[r].second;
        if (r0 < min_r0) min_r0 = r0;
        if (r1 > max_r1) max_r1 = r1;
    }
    uint32_t inv = 0;
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.gpu_va == 0 || e.gpu_va >= max_r1 || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0) continue;
        const uint64_t span = (e.guest_bytes > 0) ? e.guest_bytes : (e.alloc_bytes > 0 ? e.alloc_bytes : 4096ull);
        const uint64_t e_end = e.gpu_va + span;
        if (e_end <= min_r0) continue;
        bool hit = false;
        for (size_t r = 0; r < count; ++r) {
            const uint64_t r0 = ranges[r].first;
            const uint64_t r1 = r0 + ranges[r].second;
            if (e.gpu_va < r1 && e_end > r0) {
                hit = true;
                break;
            }
        }
        if (hit) {
            if (keep_dirty_pitch_r8 && e.image != VK_NULL_HANDLE && e.view != VK_NULL_HANDLE &&
                ((e.track_cpu_dirty && e.cpu_shadow_ptr != nullptr) ||
                 (e.has_content_hash && e.hash_bytes > 0u && e.hash_bytes == e.guest_bytes))) {
                e.cpu_dirty_pending = 1u;
                e.clean_dirty_streak = 0u;
                continue;
            }
            if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
                if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                else vram_bytes_ = 0;
            }
            FreeCpuShadow(e);
            e = {};
            pending_free_slots_.push_back(static_cast<uint32_t>(i));
            if (active_count_ > 0) --active_count_;
            ++inv;
        }
    }
    if (inv > 0) {
        ++generation_;
        ++evict_epoch_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return inv;
}

void TextureCache::NotifySparseRangesMapped(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ranges || count == 0 || (sparse_arrays_.empty() && sparse_volumes_.empty())) return;
    uint64_t min_r0 = UINT64_MAX;
    uint64_t max_r1 = 0ull;
    for (size_t r = 0; r < count; ++r) {
        const uint64_t r0 = ranges[r].first;
        const uint64_t r1 = r0 + ranges[r].second;
        if (r0 < min_r0) min_r0 = r0;
        if (r1 > max_r1) max_r1 = r1;
    }
    for (auto& sa : sparse_arrays_) {
        if (sa.image == VK_NULL_HANDLE || sa.src_layer_stride == 0 || sa.eff_layers == 0) continue;
        const uint64_t sa_end = sa.gpu_va + static_cast<uint64_t>(sa.eff_layers) * sa.src_layer_stride;
        if (sa.gpu_va >= max_r1 || sa_end <= min_r0) continue;
        for (size_t r = 0; r < count; ++r) {
            const uint64_t r0 = ranges[r].first;
            const uint64_t r1 = r0 + ranges[r].second;
            if (sa.gpu_va < r1 && sa_end > r0) {
                const uint64_t lo = (r0 > sa.gpu_va) ? (r0 - sa.gpu_va) : 0ull;
                const uint64_t hi = ((r1 < sa_end ? r1 : sa_end) - sa.gpu_va);
                const uint32_t l0 = static_cast<uint32_t>(lo / sa.src_layer_stride);
                uint32_t l1 = static_cast<uint32_t>((hi > 0 ? (hi - 1ull) : 0ull) / sa.src_layer_stride);
                if (l1 >= sa.eff_layers) l1 = sa.eff_layers - 1u;
                for (uint32_t l = l0; l <= l1 && l < sa.layer_dirty.size(); ++l) {
                    sa.layer_dirty[l] = 1u;
                }
                sa.needs_refresh = true;
                has_pending_sparse_ = true;
            }
        }
    }
    for (auto& sv : sparse_volumes_) {
        if (sv.image == VK_NULL_HANDLE || sv.total_src_bytes == 0ull) continue;
        const uint64_t sv_end = sv.gpu_va + sv.total_src_bytes;
        if (sv.gpu_va >= max_r1 || sv_end <= min_r0) continue;
        for (size_t r = 0; r < count; ++r) {
            MarkSparseVolumeRangeDirty(sv, ranges[r].first, ranges[r].first + ranges[r].second);
        }
    }
}

void TextureCache::EvictIfNeeded() {
    const uint32_t hot_soft_mib = HOT_PARAM(tex_vram_soft_mib);
    const uint64_t eff_soft_budget =
        (hot_soft_mib != hot::kDefaultHotConfig.tex_vram_soft_mib)
            ? (static_cast<uint64_t>(hot_soft_mib) << 20)
            : soft_vram_budget_bytes_;
    const uint64_t eff_hard_budget = std::max<uint64_t>(
        eff_soft_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_hard_mib)) << 20);
    const uint64_t eff_cap_budget = std::max<uint64_t>(
        eff_hard_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_cap_mib)) << 20);
#ifndef MARIACHII_HOST_BUILD
    uint64_t retired_bytes = 0;
    for (const auto& r : retired_) retired_bytes += r.alloc_bytes;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexRetired, retired_bytes);
    const uint64_t total_vram = vram_bytes_ + retired_bytes;
    // Dynamic PS5 Direct Memory headroom guard: keep >= 768-896 MiB of physical DM free at all times
    // so GuestMemory, A64 JIT, RADV pipeline compiles, and jumbo depth slots never starve when guest
    // heap working sets grow across large multi-save sessions.
    if (ReusePressure() >= 4u && cold_slab_drain_age_ < 3600u) {
        cold_slab_drain_age_ = std::min<uint32_t>(3600u, cold_slab_drain_age_ * 2u);
    } else if ((cur_frame_ & 255u) == 0u && ReusePressure() == 0u && cold_slab_drain_age_ > 360u) {
        cold_slab_drain_age_ = std::max<uint32_t>(360u, cold_slab_drain_age_ - 120u);
    }
    if (total_vram > 384ull * 1024 * 1024 || SlabFreeBytes() > 64ull * 1024 * 1024) {
        const auto budget = platform::MemoryAccount::QueryDmBudget(cur_frame_);
        uint64_t dm_free = budget.free_bytes, dm_largest = budget.largest_free_bytes;
        if (budget.valid || platform::GetCachedDmStats(&dm_free, &dm_largest)) {
            if (dm_free < 144ull * 1024 * 1024) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                (void)ReleaseUnusedAstcWorkspace();
                if (vram_bytes_ > 512ull * 1024 * 1024 &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 4u)) {
                    EvictStale(180u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                }
                return;
            } else if ((cur_frame_ & 15u) == 0u && dm_free < 1024ull * 1024 * 1024) {
                ReapRetired();
                ReleaseEmptySlabs(false, 32u);
                if (dm_free < 384ull * 1024 * 1024) {
                    (void)ReleaseUnusedAstcWorkspace();
                }
                const bool thrashing_low_dm =
                    dm_free >= (640ull * 1024 * 1024) && vram_bytes_ < (1600ull * 1024 * 1024) &&
                    (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
                // Keep low-DM trim floor monotonically tighter than the 1024..1536 MiB band (768 MiB)
                // and allow ColdSlabDrain on 32-frame boundaries so fragmented slabs return to DM.
                const uint64_t trim_floor = (dm_free < 512ull * 1024 * 1024)
                                                ? (512ull * 1024 * 1024)
                                                : (768ull * 1024 * 1024);
                const uint32_t low_dm_cd = (dm_free < 512ull * 1024 * 1024) ? 15u : (thrashing_low_dm ? 60u : 30u);
                const uint32_t low_dm_age = (dm_free < 512ull * 1024 * 1024) ? 180u : (thrashing_low_dm ? 480u : 300u);
                if (vram_bytes_ > trim_floor &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + low_dm_cd)) {
                    EvictStale(low_dm_age, /*emergency_lru=*/false);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 32u);
                }
                if ((cur_frame_ & 31u) != 0u) return;
            }
            if ((cur_frame_ & 31u) == 0u) {
                const uint64_t now_ns = platform::NowNs();
                const uint64_t elapsed_sec =
                    (init_ns_ != 0ull && now_ns > init_ns_) ? ((now_ns - init_ns_) / 1'000'000'000ull) : 0ull;
                const auto policy = HOT_PARAM(scene_residency);
                const bool gameplay_active = (cur_frame_ > adaptive_grace_until_frame_) &&
                    (elapsed_sec >= 85ull || memory::SceneResidency::Early(steady_rendering_, dm_free, dm_largest, policy));
                const auto [dm_low_bytes, dm_high_bytes] = memory::SceneResidency::TextureLimits(
                    steady_rendering_, gameplay_active, dm_largest, total_vram, eff_soft_budget,
                    HOT_PARAM(dm_pressure_low_mib), HOT_PARAM(dm_pressure_high_mib), policy);
                const bool soft_pressure = gameplay_wm_.Update(dm_free, gameplay_active, dm_low_bytes, dm_high_bytes);
                const uint64_t slab_free_bytes = SlabFreeBytes();
                if (soft_pressure) {
                    ReapRetired();
                    if (slab_free_bytes > 16ull * 1024 * 1024) {
                        ReleaseEmptySlabs(/*keep_one_per_class=*/false, /*max_free=*/48u);
                    }
                    // In steady 3D rendering before elapsed_sec >= 85s, avoid boot-mode 768 MiB floor
                    // thrashing when DM still has ample headroom above dm_high_bytes and VRAM is below budget.
                    const bool steady_headroom =
                        !gameplay_active && steady_rendering_ && dm_free >= dm_high_bytes &&
                        dm_largest >= (192ull * 1024 * 1024) && vram_bytes_ < eff_soft_budget;
                    const uint64_t trim_vram_floor =
                        gameplay_active
                            ? ((dm_free < (1536ull * 1024 * 1024))
                                   ? (768ull * 1024 * 1024)
                                   : ((dm_free < (2048ull * 1024 * 1024)) ? (1024ull * 1024 * 1024)
                                                                          : (1536ull * 1024 * 1024)))
                            : (steady_headroom
                                   ? std::max<uint64_t>(2048ull * 1024 * 1024, (eff_soft_budget * 3ull) / 4ull)
                                   : ((dm_free < (5632ull * 1024 * 1024)) ? (768ull * 1024 * 1024)
                                                                          : (1024ull * 1024 * 1024)));
                    const bool reup_thrashing =
                        gameplay_active && dm_free >= (768ull * 1024 * 1024) &&
                        (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
                    const uint32_t trim_cd = (reup_thrashing || steady_headroom)
                                                 ? 120u
                                                 : ((vram_bytes_ > 1536ull * 1024 * 1024) ? 30u : 60u);
                    const bool relaxed_working_set =
                        (dm_free >= 4096ull * 1024 * 1024) ||
                        (vram_bytes_ < 1280ull * 1024 * 1024 && dm_free >= 3584ull * 1024 * 1024);
                    const uint32_t base_age = gameplay_wm_.EffectiveStaleAge(
                        dm_free, vram_bytes_, eff_soft_budget, adaptive_stale_.stale_age, gameplay_active, dm_low_bytes);
                    const bool steady = steady_rendering_ && (policy & 4u);
                    const bool allow_reuse = AllowReuse(gameplay_active, dm_free, dm_largest,
                                                        SlabFreeBytes(), total_vram, eff_soft_budget,
                                                        active_count_, steady);
                    const uint32_t cam_age = CameraReturnAge(base_age, allow_reuse, steady, dm_free,
                                                             dm_largest, total_vram, eff_soft_budget);
                    const uint32_t capped_age = (dm_free < (768ull * 1024 * 1024))
                                                    ? std::min<uint32_t>(cam_age, 300u)
                                                    : cam_age;
                    const uint32_t eff_stale_age = reup_thrashing
                                                       ? std::max<uint32_t>(capped_age, 1200u)
                                                       : (steady_headroom ? std::max<uint32_t>(capped_age, 900u) : capped_age);
                    const bool pause_proactive_for_thrash =
                        reup_thrashing && dm_free >= (768ull * 1024 * 1024) && vram_bytes_ < eff_soft_budget;
                    if (!pause_proactive_for_thrash &&
                        vram_bytes_ > trim_vram_floor && cur_frame_ >= adaptive_stale_.backoff_until &&
                        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + trim_cd)) {
                        EvictStale(eff_stale_age, /*emergency_lru=*/false, allow_reuse);
                        ReapRetired();
                        ReleaseEmptySlabs(false, 48u);
                    }
                    const bool slab_fragmented = (SlabFreeBytes() > 160ull * 1024 * 1024);
                    const uint32_t eff_drain_age = relaxed_working_set
                                                       ? std::max<uint32_t>(cold_slab_drain_age_, 600u)
                                                       : std::min<uint32_t>(cold_slab_drain_age_, eff_stale_age);
                    if (!reup_thrashing &&
                        gameplay_wm_.AllowColdSlabDrain(dm_free, vram_bytes_, eff_soft_budget,
                                                        SlabFreeBytes(), gameplay_active, dm_low_bytes) &&
                        !slabs_.empty() &&
                        cur_frame_ >= adaptive_stale_.backoff_until &&
                        cur_frame_ >= last_cold_slab_drain_frame_ + 60u &&
                        cur_frame_ > 240u) {
                        struct ColdSlabInfo {
                            uint32_t max_frame = 0;
                            uint32_t live_cnt = 0;
                            uint32_t min_age = 300u;
                            bool sparse = false;
                            bool blocked = false;
                        };
                        std::vector<ColdSlabInfo> sinfo(slabs_.size());
                        for (size_t si = 0; si < slabs_.size(); ++si) {
                            const auto& sl = slabs_[si];
                            if (sl.memory == VK_NULL_HANDLE || sl.slab_bytes < 4ull * 1024 * 1024) {
                                sinfo[si].blocked = true;
                            } else {
                                const bool is_sparse = slab_fragmented && sl.total_blocks > 0u &&
                                                       sl.used_blocks * 2u <= sl.total_blocks;
                                sinfo[si].sparse = is_sparse;
                                sinfo[si].min_age = is_sparse ? std::min<uint32_t>(eff_drain_age, 360u)
                                                              : eff_drain_age;
                                if (cur_frame_ <= sinfo[si].min_age) sinfo[si].blocked = true;
                            }
                        }
                        for (const auto& r : retired_) {
                            if (r.slab_id >= 0 && static_cast<size_t>(r.slab_id) < sinfo.size() &&
                                r.retire_frame + 4u > cur_frame_) {
                                sinfo[static_cast<size_t>(r.slab_id)].blocked = true;
                            }
                        }
                        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                            const auto& e = entries_[i];
                            if (e.gpu_va == 0 || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= sinfo.size()) continue;
                            auto& inf = sinfo[static_cast<size_t>(e.slab_id)];
                            if (inf.blocked) continue;
                            if (e.last_frame + inf.min_age >= cur_frame_ ||
                                (allow_reuse && KeepReused(e, cur_frame_))) {
                                inf.blocked = true;
                            } else {
                                ++inf.live_cnt;
                                if (e.last_frame > inf.max_frame) inf.max_frame = e.last_frame;
                            }
                        }
                        struct DrainCand {
                            uint32_t occ_permille;
                            uint32_t max_frame;
                            size_t slab_id;
                        };
                        std::vector<DrainCand> cold_slabs;
                        for (size_t si = 0; si < sinfo.size(); ++si) {
                            if (!sinfo[si].blocked && sinfo[si].live_cnt > 0u) {
                                const auto& sl = slabs_[si];
                                const uint32_t occ = (sl.total_blocks > 0u)
                                                         ? static_cast<uint32_t>((sl.used_blocks * 1000ull) / sl.total_blocks)
                                                         : 1000u;
                                cold_slabs.push_back({occ, sinfo[si].max_frame, si});
                            }
                        }
                        if (!cold_slabs.empty()) {
                            std::sort(cold_slabs.begin(), cold_slabs.end(),
                                      [](const DrainCand& a, const DrainCand& b) {
                                          if (a.occ_permille != b.occ_permille) return a.occ_permille < b.occ_permille;
                                          return a.max_frame < b.max_frame;
                                      });
                            const size_t max_drain = (dm_free < 3072ull * 1024 * 1024 || slab_fragmented) ? 12u : 4u;
                            const size_t drain_n = std::min<size_t>(cold_slabs.size(), max_drain);
                            std::vector<uint8_t> target_slab(slabs_.size(), 0u);
                            for (size_t k = 0; k < drain_n; ++k) target_slab[cold_slabs[k].slab_id] = 1u;
                            uint32_t drained = 0;
                            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                                auto& e = entries_[i];
                                if (e.gpu_va != 0 && e.slab_id >= 0 &&
                                    static_cast<size_t>(e.slab_id) < target_slab.size() &&
                                    target_slab[static_cast<size_t>(e.slab_id)] != 0u) {
                                    if (e.image) {
                                        RememberEviction(e);
                                    }
                                    if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                                        const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
                                        retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                                            e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
                                        if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                                        else vram_bytes_ = 0;
                                    }
                                    FreeCpuShadow(e);
                                    e = {};
                                    pending_free_slots_.push_back(static_cast<uint32_t>(i));
                                    if (active_count_ > 0) --active_count_;
                                    ++drained;
                                }
                            }
                            if (drained > 0u) {
                                last_cold_slab_drain_frame_ = cur_frame_;
                                ++generation_;
                                ++evict_epoch_;
                                hash_slots_.assign(kHashBuckets, -1);
                                for (size_t i = 0; i < entries_.size(); ++i) {
                                    const auto& e = entries_[i];
                                    if (e.gpu_va == 0) continue;
                                    uint32_t h = HashKey(e.gpu_va, e.width, e.height, e.view_key) & (kHashBuckets - 1);
                                    for (uint32_t p = 0; p < kHashBuckets; ++p) {
                                        if (hash_slots_[h] < 0) {
                                            hash_slots_[h] = static_cast<int32_t>(i);
                                            break;
                                        }
                                        h = (h + 1) & (kHashBuckets - 1);
                                    }
                                }
                                ReapRetired();
                                ReleaseEmptySlabs(false, 16u);
                            }
                        }
                    }
                } else {
                    // Steady gameplay with >= 1536 MiB DM free and VRAM within budget: avoid
                    // 300-frame eviction churn; only release empty slabs or gently prune >30s idle
                    // entries when slab slack > 192 MiB or VRAM exceeds soft budget.
                    if ((dm_largest < 32ull * 1024 * 1024 && slab_free_bytes > 64ull * 1024 * 1024) ||
                        slab_free_bytes > 192ull * 1024 * 1024) {
                        ReapRetired();
                        ReleaseEmptySlabs(/*keep_one_per_class=*/(vram_bytes_ >= 256ull * 1024 * 1024),
                                          /*max_free=*/16u);
                    }
                    const bool idle_reup_thrashing =
                        gameplay_active && dm_free >= (320ull * 1024 * 1024) && vram_bytes_ < eff_soft_budget &&
                        (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
                    if (!idle_reup_thrashing &&
                        gameplay_wm_.AllowColdSlabDrain(dm_free, vram_bytes_, eff_soft_budget,
                                                        SlabFreeBytes(), gameplay_active, dm_low_bytes) &&
                        cur_frame_ >= adaptive_stale_.backoff_until &&
                        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 120u)) {
                        const uint32_t eff_stale_age = gameplay_wm_.EffectiveStaleAge(
                            dm_free, vram_bytes_, eff_soft_budget, adaptive_stale_.stale_age, gameplay_active, dm_low_bytes);
                        EvictStale(eff_stale_age, /*emergency_lru=*/false);
                        ReapRetired();
                        ReleaseEmptySlabs(true, 16u);
                    }
                }
            }
        }
    }
    // Loading-screen / map-unload reclaim: aggressive 120-frame / 50%-stale sweep only during
    // loading screens / non-steady frames or genuine DM emergency (< 256 MiB free), never during
    // steady active gameplay with >= 256 MiB DM free (prevents camera-orbit texture wipeouts).
    if ((cur_frame_ & 31u) == 0u && vram_bytes_ > 384ull * 1024 * 1024 &&
        cur_frame_ >= adaptive_stale_.backoff_until &&
        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 60u)) {
        const auto dm_b = platform::MemoryAccount::QueryDmBudget(cur_frame_);
        uint64_t dm_f = dm_b.free_bytes, dm_l = dm_b.largest_free_bytes;
        const bool dm_known = dm_b.valid || platform::GetCachedDmStats(&dm_f, &dm_l);
        const bool active_gameplay_hold =
            steady_rendering_ && cur_frame_ > adaptive_grace_until_frame_ &&
            dm_known && dm_f >= (256ull * 1024 * 1024) && vram_bytes_ < eff_soft_budget;
        const bool dm_tight = !dm_known || dm_f < (768ull * 1024 * 1024);
        const uint32_t stale_age = dm_tight ? 120u : 360u;
        const uint64_t need_stale = dm_tight
            ? std::max<uint64_t>(384ull * 1024 * 1024, vram_bytes_ / 2ull)
            : std::max<uint64_t>(512ull * 1024 * 1024, (vram_bytes_ * 3ull) / 4ull);
        if (!active_gameplay_hold && (dm_tight || vram_bytes_ > (eff_soft_budget * 3ull) / 4ull)) {
            uint64_t stale_bytes = 0;
            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                const auto& e = entries_[i];
                if (e.gpu_va != 0 && e.last_frame + stale_age < cur_frame_) {
                    uint64_t eb = e.alloc_bytes;
                    if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
                        eb += sparse_arrays_[static_cast<size_t>(e.sparse_idx)].bound_bytes;
                    } else if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
                        eb += sparse_volumes_[static_cast<size_t>(e.sparse_vol_idx)].bound_bytes;
                    }
                    stale_bytes += eb;
                    if (stale_bytes >= need_stale) break;
                }
            }
            if (stale_bytes >= need_stale) {
                EvictStale(stale_age, /*emergency_lru=*/false);
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                return;
            }
        }
    }
#endif
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResidencyPolicy)) {
        uint64_t pol_dm_free = UINT64_MAX;
        (void)platform::GetCachedDmStats(&pol_dm_free);
        bool hot_ok = false;
        uint32_t evict_mib = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ResidencyPolicy, hot::HotResidencyOps,
                                   hot::HotReaderId::RenderThread, score_evict_budget,
                                   hot_ok, evict_mib, pol_dm_free,
                                   static_cast<uint32_t>(vram_bytes_ >> 20));
        if (hot_ok && evict_mib > 0u &&
            (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 30u)) {
            EvictStale(300u, /*emergency_lru=*/(pol_dm_free < 512ull * 1024 * 1024));
            ReapRetired();
            ReleaseEmptySlabs(false, 16u);
            return;
        }
    }
#endif
    if (vram_bytes_ > eff_cap_budget &&
        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 15u)) {
        EvictStale(60u, /*emergency_lru=*/true);
    } else if (vram_bytes_ > eff_hard_budget &&
               (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 15u)) {
        EvictStale(180u);
    } else if (vram_bytes_ > eff_soft_budget || active_count_ >= kMaxTextures - 256u) {
        EvictStale();
    }
}

void TextureCache::RankStale(bool protect_reused) {
    for (auto& slab : slabs_) {
        slab.cold_blocks = 0;
        slab.newest_cold = 0;
        slab.recently_reused = false;
    }
    for (auto& c : stale_candidates_) {
        const auto& e = entries_[c.index];
        const bool recent = protect_reused && KeepReused(e, cur_frame_);
        c.rank = recent ? 2048u : 0u;
        c.last_use = e.last_frame;
        c.group = 0;
        if (static_cast<size_t>(e.slab_id) >= slabs_.size()) continue;
        auto& slab = slabs_[e.slab_id];
        ++slab.cold_blocks;
        slab.newest_cold = std::max(slab.newest_cold, e.last_frame);
        slab.recently_reused |= recent;
    }
    for (auto& c : stale_candidates_) {
        const auto& e = entries_[c.index];
        if (static_cast<size_t>(e.slab_id) >= slabs_.size()) continue;
        const auto& slab = slabs_[e.slab_id];
        const uint32_t occupancy = slab.total_blocks ? slab.used_blocks * 1000u / slab.total_blocks : 1000u;
        if (slab.used_blocks && slab.cold_blocks == slab.used_blocks) {
            // Keep every fully cold slab together. Alternating equal occupancy
            // slabs can leave no block releasable when the target is reached.
            c.rank = (slab.recently_reused ? 2048u : 0u) + 1u + occupancy;
            c.last_use = slab.newest_cold;
            c.group = static_cast<uint32_t>(e.slab_id);
        } else {
            c.rank += 1024u + occupancy;
        }
    }
    std::sort(stale_candidates_.begin(), stale_candidates_.end(),
              [](const StaleCandidate& a, const StaleCandidate& b) {
                  if (a.rank != b.rank) return a.rank < b.rank;
                  if (a.last_use != b.last_use) return a.last_use < b.last_use;
                  if (a.group != b.group) return a.group < b.group;
                  return a.index < b.index;
              });
}

void TextureCache::EvictStale(uint32_t override_max_age, bool emergency_lru, bool allow_reuse) {
    if (!ctx_ || !ctx_->device || entries_.size() <= kReservedTextures) return;
    const bool near_slot_cap = (active_count_ >= kMaxTextures - 256u);
    const uint32_t hot_soft_mib = HOT_PARAM(tex_vram_soft_mib);
    const uint64_t eff_soft_budget =
        (hot_soft_mib != hot::kDefaultHotConfig.tex_vram_soft_mib)
            ? (static_cast<uint64_t>(hot_soft_mib) << 20)
            : soft_vram_budget_bytes_;
    const uint64_t eff_hard_budget = std::max<uint64_t>(
        eff_soft_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_hard_mib)) << 20);
    const uint64_t mid_budget = eff_soft_budget +
        ((eff_hard_budget > eff_soft_budget) ? ((eff_hard_budget - eff_soft_budget) / 2ull) : (96ull * 1024 * 1024));
    const uint64_t hi_budget = eff_hard_budget;
    const uint32_t evict_cooldown = (vram_bytes_ > mid_budget) ? 30u : 60u;
    if (override_max_age == UINT32_MAX && last_evict_frame_ != 0u &&
        cur_frame_ < last_evict_frame_ + evict_cooldown && !near_slot_cap) return;
    last_evict_frame_ = cur_frame_;
    uint32_t max_age = (override_max_age != UINT32_MAX)
                           ? override_max_age
                           : ((vram_bytes_ > hi_budget)
                                  ? 120u
                                  : ((vram_bytes_ > mid_budget)
                                         ? 240u
                                         : ((near_slot_cap || vram_bytes_ > eff_soft_budget) ? 360u : 900u)));
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResidencyPolicy)) {
        uint64_t pol_dm_free = UINT64_MAX;
        (void)platform::GetCachedDmStats(&pol_dm_free);
        bool hot_ok = false;
        uint32_t ov_age = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ResidencyPolicy, hot::HotResidencyOps,
                                   hot::HotReaderId::RenderThread, pick_stale_age,
                                   hot_ok, ov_age, pol_dm_free,
                                   static_cast<uint32_t>(vram_bytes_ >> 20), max_age);
        if (hot_ok && ov_age > 0u) {
            max_age = std::clamp(ov_age, 15u, 3600u);
        }
    }
#endif
    if (override_max_age != UINT32_MAX || vram_bytes_ > eff_soft_budget) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/(override_max_age == UINT32_MAX), /*max_free=*/2u);
    }
    uint64_t ev_dm_free = UINT64_MAX;
    const bool have_ev_dm = platform::GetCachedDmStats(&ev_dm_free);
    const bool dm_under_1g = have_ev_dm && ev_dm_free < kTexCreditFreeFloorBytes;
    const bool thrash_gentle = !emergency_lru && have_ev_dm && ev_dm_free >= (1280ull * 1024 * 1024) &&
                               (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
    const uint64_t target_free = emergency_lru
                                     ? ((override_max_age <= 45u) ? (256ull * 1024 * 1024) : (128ull * 1024 * 1024))
                                     : (thrash_gentle
                                            ? (96ull * 1024 * 1024)
                                            : ((override_max_age <= 240u)
                                                   ? (768ull * 1024 * 1024)
                                                   : ((override_max_age != UINT32_MAX)
                                                          ? (384ull * 1024 * 1024)
                                                          : ((vram_bytes_ > hi_budget) ? (384ull * 1024 * 1024)
                                                                                       : (256ull * 1024 * 1024)))));
    // Credit free bytes already sitting in slabs (above a 64 MiB working cushion) and in-flight retired
    // textures so bursty budget checks do not double-evict live scene textures.
    uint64_t retired_in_flight = 0;
    for (const auto& r : retired_) retired_in_flight += r.alloc_bytes;
    const uint64_t slab_free_now = SlabFreeBytes();
    const uint64_t slab_credit = (!near_slot_cap && !dm_under_1g && slab_free_now > 64ull * 1024 * 1024)
                                     ? (slab_free_now - 64ull * 1024 * 1024)
                                     : 0ull;
    uint64_t freed_bytes = near_slot_cap ? 0ull : (retired_in_flight + slab_credit);
    uint32_t evicted = 0;
    auto can_evict_sparse_array = [&](const CachedTexture& e, uint32_t min_age) -> bool {
        if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
            const auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
            const uint32_t eff_age = sa.use_sparse_vk ? std::max<uint32_t>(min_age, 8u) : min_age;
            return e.last_frame + eff_age < cur_frame_;
        }
        if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
            const uint32_t eff_age = std::max<uint32_t>(min_age, 8u);
            return e.last_frame + eff_age < cur_frame_;
        }
        return false;
    };
    auto evict_entry = [&](size_t i) {
        auto& e = entries_[i];
        if (e.image && e.gpu_va) {
            RememberEviction(e);
        }
        if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
            auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
            if (sa.use_sparse_vk) {
                // Guaranteed GPU-quiescent (last_frame + 8 < cur_frame_); destroy view & image strictly
                // before freeing bound sparse VkDeviceMemory blocks.
                if (e.view != VK_NULL_HANDLE) {
                    ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
                    e.view = VK_NULL_HANDLE;
                    ++view_destroy_epoch_;
                }
                if (e.image != VK_NULL_HANDLE) {
                    ctx_->DestroyImage(ctx_->device, e.image, nullptr);
                    e.image = VK_NULL_HANDLE;
                }
                for (auto& m : sa.layer_mem) {
                    if (m != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, m, nullptr);
                        m = VK_NULL_HANDLE;
                    }
                }
                sa.layer_mem.clear();
                if (sa.tail_mem != VK_NULL_HANDLE) {
                    ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                    sa.tail_mem = VK_NULL_HANDLE;
                }
                if (sa.zero_mem != VK_NULL_HANDLE) {
                    ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                    sa.zero_mem = VK_NULL_HANDLE;
                }
                if (sa.bind_fence != VK_NULL_HANDLE) {
                    ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                    sa.bind_fence = VK_NULL_HANDLE;
                }
                freed_bytes += sa.bound_bytes;
                if (vram_bytes_ >= sa.bound_bytes) vram_bytes_ -= sa.bound_bytes;
                else vram_bytes_ = 0;
                if (sparse_vram_bytes_ >= sa.bound_bytes) sparse_vram_bytes_ -= sa.bound_bytes;
                else sparse_vram_bytes_ = 0;
                sa.bound_bytes = 0;
                SyncMemoryAccount();
            } else {
                if (sparse_vram_bytes_ >= e.alloc_bytes) sparse_vram_bytes_ -= e.alloc_bytes;
                else sparse_vram_bytes_ = 0;
            }
            sa.image = VK_NULL_HANDLE;
            sa.needs_refresh = false;
            sa.layer_dirty.clear();
            sa.layer_bound.clear();
            sa.last_scan_frame = UINT32_MAX;
        }
        if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
            DestroySparseVolumeSlot(e.sparse_vol_idx, e, &freed_bytes);
            SyncMemoryAccount();
        }
        if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
            const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
            retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
            freed_bytes += e.alloc_bytes;
            if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
            else vram_bytes_ = 0;
        }
        FreeCpuShadow(e);
        e = {};
        pending_free_slots_.push_back(static_cast<uint32_t>(i));
        if (active_count_ > 0) --active_count_;
        ++evicted;
    };
    const uint32_t sparse_max_age = (override_max_age <= 240u) ? std::max<uint32_t>(override_max_age, 120u) : 360u;
    if (near_slot_cap || freed_bytes < target_free) {
        stale_candidates_.clear();
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (allow_reuse && !emergency_lru && !near_slot_cap && KeepReused(e, cur_frame_)) continue;
            if (e.gpu_va != 0 &&
                ((e.sparse_idx < 0 && e.sparse_vol_idx < 0 && e.last_frame + max_age < cur_frame_) ||
                 can_evict_sparse_array(e, sparse_max_age))) {
                stale_candidates_.push_back({static_cast<uint32_t>(i), 0, 0, 0});
            }
        }
        if (stale_candidates_.size() > 1u)
            RankStale(!emergency_lru && !near_slot_cap && have_ev_dm && !dm_under_1g);
        for (const auto& c : stale_candidates_) {
            if (!near_slot_cap && freed_bytes >= target_free) break;
            evict_entry(c.index);
        }
    }
    // Hard VRAM ceiling guard: only drop below soft_vram_budget_bytes_ (down to 896 MiB) under an
    // explicit DM emergency (emergency_lru=true); proactive stale reclaim (EvictIfNeeded) must never
    // thrash active scene textures that are below soft_vram_budget_bytes_.
    const bool dm_emergency = emergency_lru;
    const uint64_t emerg_step_floor =
        (override_max_age <= 45u)
            ? (576ull * 1024 * 1024)
            : ((vram_bytes_ > 192ull * 1024 * 1024)
                   ? std::max<uint64_t>(896ull * 1024 * 1024, vram_bytes_ - 192ull * 1024 * 1024)
                   : (896ull * 1024 * 1024));
    const uint64_t floor_budget = dm_emergency ? emerg_step_floor : eff_soft_budget;
    const uint64_t soft_target = floor_budget + 64ull * 1024 * 1024;
    const uint32_t lru_min_age =
        (override_max_age <= 16u) ? 8u : ((override_max_age <= 45u) ? 24u : (dm_emergency ? 120u : 180u));
    const uint32_t dense_lru_age =
        (override_max_age <= 16u) ? 16u : ((override_max_age <= 45u) ? 45u : (dm_emergency ? 90u : 180u));
    if (vram_bytes_ > hi_budget || (dm_emergency && vram_bytes_ > soft_target && freed_bytes < target_free)) {
        std::vector<std::pair<uint32_t, uint32_t>> lru;
        lru.reserve(entries_.size());
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va != 0 &&
                ((e.sparse_idx < 0 && e.sparse_vol_idx < 0 && e.last_frame + lru_min_age < cur_frame_) ||
                 can_evict_sparse_array(e, dense_lru_age))) {
                lru.push_back({e.last_frame, static_cast<uint32_t>(i)});
            }
        }
        std::sort(lru.begin(), lru.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : lru) {
            if (vram_bytes_ <= soft_target && freed_bytes >= target_free) break;
            if (vram_bytes_ <= floor_budget) break;
            evict_entry(kv.second);
        }
    }
    if (dm_emergency) {
        ReapRetired();
        const uint64_t total_before_drain = slab_total_bytes_;
        ReleaseEmptySlabs(false, 16u);
        // Whole-slab emergency drain: when scattered LRU evictions leave >=95% occupied slabs with 1-2 holes
        // (returning 0 bytes to PS5 Direct Memory), drain up to 4 whole cold >=4 MiB slabs whose newest
        // resident texture is >16 frames old so complete 4-32 MiB superpage slabs release immediately.
        if (total_before_drain - slab_total_bytes_ < 64ull * 1024 * 1024 &&
            vram_bytes_ > 576ull * 1024 * 1024 && !slabs_.empty()) {
            struct SlabAgeInfo {
                uint32_t max_frame = 0;
                uint32_t live_cnt = 0;
                bool blocked = false;
            };
            std::vector<SlabAgeInfo> sinfo(slabs_.size());
            for (size_t si = 0; si < slabs_.size(); ++si) {
                if (slabs_[si].memory == VK_NULL_HANDLE || slabs_[si].slab_bytes < 4ull * 1024 * 1024) {
                    sinfo[si].blocked = true;
                }
            }
            for (const auto& r : retired_) {
                if (r.slab_id >= 0 && static_cast<size_t>(r.slab_id) < sinfo.size() &&
                    r.retire_frame + 3u > cur_frame_) {
                    sinfo[static_cast<size_t>(r.slab_id)].blocked = true;
                }
            }
            const uint32_t slab_min_age = 180u;
            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                const auto& e = entries_[i];
                if (e.gpu_va == 0 || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= sinfo.size()) continue;
                auto& inf = sinfo[static_cast<size_t>(e.slab_id)];
                if (inf.blocked) continue;
                if (e.last_frame + slab_min_age >= cur_frame_) {
                    inf.blocked = true;
                } else {
                    ++inf.live_cnt;
                    if (e.last_frame > inf.max_frame) inf.max_frame = e.last_frame;
                }
            }
            std::vector<std::pair<uint32_t, size_t>> cold_slabs;
            for (size_t si = 0; si < sinfo.size(); ++si) {
                if (!sinfo[si].blocked && sinfo[si].live_cnt > 0u) {
                    cold_slabs.push_back({sinfo[si].max_frame, si});
                }
            }
            if (!cold_slabs.empty()) {
                std::sort(cold_slabs.begin(), cold_slabs.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                const size_t drain_n = std::min<size_t>(cold_slabs.size(), 6u);
                std::vector<uint8_t> target_slab(slabs_.size(), 0u);
                for (size_t k = 0; k < drain_n; ++k) target_slab[cold_slabs[k].second] = 1u;
                for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                    const auto& e = entries_[i];
                    if (e.gpu_va != 0 && e.slab_id >= 0 &&
                        static_cast<size_t>(e.slab_id) < target_slab.size() &&
                        target_slab[static_cast<size_t>(e.slab_id)] != 0u) {
                        evict_entry(i);
                    }
                }
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
            }
        }
    }
    if (evicted > 0) {
        ++generation_;
        ++evict_epoch_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
        platform::Log("tex_cache: LRU evicted %u stale textures (active=%zu vram=%zu MiB slabs=%zu/%zu MiB reup=%u/%u age=%u matching=%u changed=%u unknown=%u)",
                      evicted, active_count_, vram_bytes_ / (1024u * 1024u),
                      slab_used_bytes_ / (1024u * 1024u), slab_total_bytes_ / (1024u * 1024u),
                      frame_reuploads_, adaptive_stale_.win_sum, adaptive_stale_.stale_age,
                      frame_matching_, frame_changed_, ReusePressure() - frame_matching_);
    }
}

uint32_t TextureCache::PurgeForSceneTransition() {
    if (!ctx_ || !ctx_->device) return 0u;
    uint32_t evicted = 0u;
    uint64_t freed_bytes = 0ull;
    if (entries_.size() > kReservedTextures) {
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            auto& e = entries_[i];
            if (e.gpu_va == 0 || e.last_frame + 2u >= cur_frame_) continue;
            if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
                auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
                if (sa.use_sparse_vk) {
                    if (e.view != VK_NULL_HANDLE) {
                        ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
                        e.view = VK_NULL_HANDLE;
                        ++view_destroy_epoch_;
                    }
                    if (e.image != VK_NULL_HANDLE) {
                        ctx_->DestroyImage(ctx_->device, e.image, nullptr);
                        e.image = VK_NULL_HANDLE;
                    }
                    for (auto& m : sa.layer_mem) {
                        if (m != VK_NULL_HANDLE) {
                            ctx_->FreeMemory(ctx_->device, m, nullptr);
                            m = VK_NULL_HANDLE;
                        }
                    }
                    sa.layer_mem.clear();
                    if (sa.tail_mem != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                        sa.tail_mem = VK_NULL_HANDLE;
                    }
                    if (sa.zero_mem != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                        sa.zero_mem = VK_NULL_HANDLE;
                    }
                    if (sa.bind_fence != VK_NULL_HANDLE) {
                        ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                        sa.bind_fence = VK_NULL_HANDLE;
                    }
                    freed_bytes += sa.bound_bytes;
                    if (vram_bytes_ >= sa.bound_bytes) vram_bytes_ -= sa.bound_bytes;
                    else vram_bytes_ = 0;
                    if (sparse_vram_bytes_ >= sa.bound_bytes) sparse_vram_bytes_ -= sa.bound_bytes;
                    else sparse_vram_bytes_ = 0;
                    sa.bound_bytes = 0;
                } else {
                    if (sparse_vram_bytes_ >= e.alloc_bytes) sparse_vram_bytes_ -= e.alloc_bytes;
                    else sparse_vram_bytes_ = 0;
                }
                sa.image = VK_NULL_HANDLE;
                sa.needs_refresh = false;
                sa.layer_dirty.clear();
                sa.layer_bound.clear();
                sa.last_scan_frame = UINT32_MAX;
            }
            if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
                DestroySparseVolumeSlot(e.sparse_vol_idx, e, &freed_bytes);
            }
            if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
                retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                    e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
                freed_bytes += e.alloc_bytes;
                if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                else vram_bytes_ = 0;
            }
            FreeCpuShadow(e);
            e = {};
            pending_free_slots_.push_back(static_cast<uint32_t>(i));
            if (active_count_ > 0) --active_count_;
            ++evicted;
        }
    }
    if (evicted > 0u) {
        ++generation_;
        ++evict_epoch_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    has_pending_sparse_ = false;
    for (const auto& sa : sparse_arrays_) {
        if (sa.image != VK_NULL_HANDLE && sa.needs_refresh) {
            has_pending_sparse_ = true;
            break;
        }
    }
    if (!has_pending_sparse_) {
        for (const auto& sv : sparse_volumes_) {
            if (sv.image != VK_NULL_HANDLE && sv.needs_refresh) {
                has_pending_sparse_ = true;
                break;
            }
        }
    }
    ReapAllRetired();
    ReleaseEmptySlabs(/*keep_one_per_class=*/false);
    // Reset cross-map eviction/reupload history so recycled GPU VAs on the next map are never
    // miscounted as thrashing reuploads that ratchet stale_age up to 780-840 frames!
    evicted_views_.assign(kHashBuckets, {});
    adaptive_stale_ = {};
    adaptive_stale_.backoff_until = cur_frame_ + 180u;
    cold_slab_drain_age_ = 360u;
    last_evict_frame_ = cur_frame_;
    transition_burst_until_frame_ = cur_frame_ + 120u;
    adaptive_grace_until_frame_ = cur_frame_ + 180u;
    SyncMemoryAccount();
    platform::Log("tex_cache: scene-transition purge evicted %u textures (%.1f MiB; active=%zu vram=%zu MiB slabs=%zu/%zu MiB)",
                  evicted, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                  active_count_, vram_bytes_ / (1024u * 1024u),
                  slab_used_bytes_ / (1024u * 1024u), slab_total_bytes_ / (1024u * 1024u));
    return evicted;
}

bool TextureCache::Init(VkContext* ctx, size_t staging_bytes) {
    ctx_ = ctx;
    entries_.clear();
    entries_.reserve(kMaxTextures);
    stale_candidates_.clear();
    stale_candidates_.reserve(256);
    views_.clear();
    views_.reserve(kMaxTextures);
    evicted_views_.assign(kHashBuckets, {});
    hash_slots_.assign(kHashBuckets, -1);
    free_slots_.clear();
    pending_free_slots_.clear();
    pending_inplace_linear_.clear();
    active_count_ = 0;
    cur_frame_ = 0;
    init_ns_ = platform::NowNs();
    gameplay_wm_ = {};
    steady_rendering_ = false;
    oom_wait_idle_frame_ = UINT32_MAX;
    dm_reserve_hit_frame_ = UINT32_MAX;
    last_slab_reap_frame_ = UINT32_MAX;
    vram_bytes_ = 0;
    if (!ctx_ || !ctx_->device) return false;

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (ctx_->CreateSampler(ctx_->device, &sci, nullptr, &sampler_) != VK_SUCCESS) {
        return false;
    }
    if (!EnsureScratchLinear(kBaseScratchBytes) || !EnsureScratchAstc(kBaseScratchBytes)) {
        return false;
    }
    if (!staging_.Init(ctx_, staging_bytes,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       /*demand_sparse=*/true)) {
        return false;
    }
    staging_.SetQuietFull(true);
    if (InitGpuAstc()) {
        platform::Log("tex_cache: GPU compute ASTC decoder + BC3 encoder ready (%ux%u batched atlas, %uMiB DEVICE_LOCAL BC3, stride=%zu)",
                      kAstcAtlasW, kAstcAtlasH, kBc3ScratchBytes >> 20, astc_dset_stride_);
    } else {
        platform::Log("tex_cache: GPU compute ASTC init failed; falling back to CPU ASTC");
    }
    // Pre-warm the persistent 4 MiB pre-zeroed transfer buffer & one 64 MiB Class-8 (4 x 16 MiB)
    // slab at boot so large dense 2048x2048x3 clipmap arrays allocate in <1 us with zero mid-frame
    // vkAllocateMemory / GPU VM mapping hitches.
    constexpr size_t kPrewarmZeroBytes = 8ull * 1024 * 1024;
    if (!zero_buf_ready_ && zero_buf_.Init(ctx_, kPrewarmZeroBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
        void* zp = nullptr;
        uint64_t zva = 0;
        if (zero_buf_.Allocate(kPrewarmZeroBytes, 16, &zp, &zva) && zp != nullptr) {
            std::memset(zp, 0, kPrewarmZeroBytes);
            zero_buf_.FlushWritten();
            zero_buf_ready_ = true;
        } else {
            zero_buf_.Shutdown();
        }
    }
#ifndef MARIACHII_HOST_BUILD
    {
        VkImageCreateInfo probe_ici{};
        probe_ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        probe_ici.imageType = VK_IMAGE_TYPE_2D;
        probe_ici.format = VK_FORMAT_BC7_UNORM_BLOCK;
        probe_ici.extent = {64, 64, 1};
        probe_ici.mipLevels = 1;
        probe_ici.arrayLayers = 1;
        probe_ici.samples = VK_SAMPLE_COUNT_1_BIT;
        probe_ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        probe_ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImage probe_img = VK_NULL_HANDLE;
        if (ctx_->CreateImage(ctx_->device, &probe_ici, nullptr, &probe_img) == VK_SUCCESS) {
            VkMemoryRequirements preq{};
            ctx_->GetImageMemoryRequirements(ctx_->device, probe_img, &preq);
            ctx_->DestroyImage(ctx_->device, probe_img, nullptr);
            const uint32_t mt = ctx_->FindMemoryType(preq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt != UINT32_MAX) {
                const uint32_t cls = kSlabClasses - 1u;
                const uint64_t slab_sz = SlabTotalBytes(cls);
                const uint64_t blk_sz = SlabBlockBytes(cls);
                const uint32_t total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
                for (uint32_t pw = 0; pw < 1u; ++pw) {
                    VkMemoryAllocateInfo sai{};
                    sai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    sai.allocationSize = slab_sz;
                    sai.memoryTypeIndex = mt;
                    VkDeviceMemory smem = VK_NULL_HANDLE;
                    if (ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, true) == VK_SUCCESS && smem != VK_NULL_HANDLE) {
                        MemSlab sl{};
                        sl.memory = smem;
                        sl.slab_bytes = slab_sz;
                        sl.block_bytes = blk_sz;
                        sl.mem_type = mt;
                        sl.size_class = cls;
                        sl.total_blocks = total_blks;
                        sl.used_blocks = 0u;
                        sl.free_mask[0] = (total_blks >= 64u) ? ~0ull : ((1ull << total_blks) - 1ull);
                        sl.free_mask[1] = 0ull;
                        slabs_.push_back(sl);
                        slab_total_bytes_ += slab_sz;
                    }
                }
                SyncMemoryAccount();
            }
        }
    }
#endif
    return true;
}

void TextureCache::Shutdown() {
    ShutdownGpuAstc();
    if (zero_buf_ready_) {
        zero_buf_.Shutdown();
        zero_buf_ready_ = false;
    }
    staging_.Shutdown();
    if (ctx_ && ctx_->device) {
        for (auto& e : entries_) {
            FreeCpuShadow(e);
            if (e.view_2d_array) ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
            if (e.image) ctx_->DestroyImage(ctx_->device, e.image, nullptr);
            if (e.memory && e.slab_id < 0) ctx_->FreeMemory(ctx_->device, e.memory, nullptr);
        }
        for (auto& r : retired_) {
            if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
            if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
            if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
            if (r.memory && r.slab_id < 0) ctx_->FreeMemory(ctx_->device, r.memory, nullptr);
        }
        retired_.clear();
        DestroySparseArrays();
        DestroySparseVolumes();
        for (auto& rs : retired_staging_) {
            if (rs.buf) rs.buf->Shutdown();
        }
        retired_staging_.clear();
        for (auto& sl : slabs_) {
            if (sl.memory) ctx_->FreeMemory(ctx_->device, sl.memory, nullptr);
        }
        slabs_.clear();
        slab_total_bytes_ = 0;
        slab_used_bytes_ = 0;
        dedicated_vram_bytes_ = 0;
        SyncMemoryAccount();
        if (sampler_) {
            ctx_->DestroySampler(ctx_->device, sampler_, nullptr);
            sampler_ = VK_NULL_HANDLE;
        }
        for (auto& cs : samplers_) {
            if (cs.sampler) ctx_->DestroySampler(ctx_->device, cs.sampler, nullptr);
        }
        samplers_.clear();
        sampler_hash_.clear();
        custom_border_count_ = 0;
    }
    entries_.clear();
    views_.clear();
    hash_slots_.clear();
    free_slots_.clear();
    pending_free_slots_.clear();
    pending_inplace_linear_.clear();
    if (scratch_linear_ != nullptr) {
        if (scratch_linear_malloc_) std::free(scratch_linear_);
        else munmap(scratch_linear_, scratch_linear_cap_);
        scratch_linear_ = nullptr;
        scratch_linear_cap_ = 0;
        scratch_linear_malloc_ = false;
    }
    if (scratch_astc_ != nullptr) {
        if (scratch_astc_malloc_) std::free(scratch_astc_);
        else munmap(scratch_astc_, scratch_astc_cap_);
        scratch_astc_ = nullptr;
        scratch_astc_cap_ = 0;
        scratch_astc_malloc_ = false;
    }
    vram_bytes_ = 0;
}

} // namespace mariachii::gpu
