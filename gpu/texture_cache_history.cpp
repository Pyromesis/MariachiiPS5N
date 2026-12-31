// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/mframe.h"
#include "gpu/parallel_recorder.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/tegra_regs.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>
#include <sys/mman.h>

namespace mariachii::gpu {

bool ParallelRecorder::CaptureTextures(MframeStream& stream, std::unordered_set<uint64_t>* seen_tex_keys) {
    const auto& cache = tex_cache_;
    if (!initialized_ || fence_submitted_[0] || fence_submitted_[1] ||
        cache.entries_.size() != cache.views_.size()) return false;
    for (size_t i = TextureCache::kReservedTextures; i < cache.entries_.size(); ++i) {
        const auto& e = cache.entries_[i];
        if (!e.gpu_va || e.last_frame != cache.cur_frame_) continue;
        // Negative cache entries are represented by the resolved fallback
        // binding. A partially constructed positive entry is an error.
        if (!e.image && !e.view) continue;
        if (!e.image || !e.view) return false;
        const auto& v = cache.views_[i];
        if (seen_tex_keys != nullptr) {
            const uint64_t tkey =
                (e.gpu_va * 0x9e3779b97f4a7c15ull) ^ e.view_key ^
                (static_cast<uint64_t>(e.width) << 32) ^ (static_cast<uint64_t>(e.height) << 16) ^
                (static_cast<uint64_t>(v.format) << 4) ^ static_cast<uint64_t>(i);
            if (!seen_tex_keys->insert(tkey).second) continue;
        }
        MframeTexture desc{};
        auto& h = desc.image;
        h.kind = ImageHistory::Texture;
        h.slot = static_cast<uint32_t>(i);
        h.frame = h.last_used_frame = cache.cur_frame_;
        h.gpu_va = e.gpu_va;
        h.format = v.format;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.width = v.width;
        h.height = v.height;
        h.depth = v.depth;
        h.tex_type = (v.type == VK_IMAGE_VIEW_TYPE_3D)
                         ? 2u
                         : ((v.type == VK_IMAGE_VIEW_TYPE_1D || v.type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) ? 1u : 0u);
        h.layers = v.layers;
        h.mips = v.mips;
        h.aspect = v.aspect;
        desc.width = e.width;
        desc.height = e.height;
        desc.block_height = e.block_height;
        desc.guest_bytes = e.guest_bytes;
        desc.view_key = e.view_key;
        desc.view_type = v.type;
        desc.base_mip = v.base_mip;
        desc.view_mips = v.view_mips;
        desc.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                           static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
        const uint8_t* resident = nullptr;
        if (e.sparse_idx >= 0) {
            if (static_cast<size_t>(e.sparse_idx) >= cache.sparse_arrays_.size()) return false;
            const auto& sa = cache.sparse_arrays_[e.sparse_idx];
            if (sa.image != e.image || sa.layer_bound.size() != h.layers || !h.mips || h.mips > 16) return false;
            resident = sa.layer_bound.data();
            if (sa.mip_base > 0u) {
                h.flags |= ((sa.mip_base & 0xFu) << 8);
            }
            const uint32_t always_backed = !sa.known_hole_fill ? sa.mip_base : (sa.single_tail ? sa.tail_lod : h.mips);
            if (always_backed > h.mips) return false;
            h.mip_written_mask = (always_backed < h.mips) ? ((1u << h.mips) - (1u << always_backed)) : 0u;
        }
        if (!stream.SaveTexture(desc, resident) ||
            !TransferTextureHistory(e.image, h, MframeStream::SaveStripe, &stream, false, resident)) {
            platform::Log("gpu_rec: texture capture failed slot=%u fmt=%u", h.slot, h.format);
            return false;
        }
    }
    return true;
}

void TextureCache::ResetReplayTextures() {
    // The caller has drained both frame slots. Never reuse a texture from a
    // prior replay iteration, even if its key and generation still match.
    ReapAllRetired();
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.view_2d_array) ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
        if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        if (e.image) ctx_->DestroyImage(ctx_->device, e.image, nullptr);
        if (e.memory) ReturnImageMem(e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type);
        FreeCpuShadow(e);
    }
    ++view_destroy_epoch_;
    DestroySparseArrays();
    DestroySparseVolumes();
    ReleaseEmptySlabs(false);
    has_pending_sparse_ = false;
    dirty_pitch_slots_.clear();
    pending_inplace_linear_.clear();
    pending_free_slots_.clear();
    free_slots_.clear();
    entries_.resize(kReservedTextures);
    views_.resize(kReservedTextures);
    active_count_ = kReservedTextures;
    vram_bytes_ = 0;
    hash_slots_.assign(kHashBuckets, -1);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
        while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
        hash_slots_[slot] = static_cast<int32_t>(i);
        vram_bytes_ += e.alloc_bytes;
    }
    ++generation_;
    ++evict_epoch_;
    SyncMemoryAccount();
}

bool ParallelRecorder::RestoreTextures(const MframeData& frame, bool incremental) {
    auto& cache = tex_cache_;
    if (!initialized_ || fence_submitted_[0] || fence_submitted_[1] ||
        cache.entries_.size() < TextureCache::kReservedTextures ||
        frame.textures.size() > TextureCache::kMaxTextures - TextureCache::kReservedTextures) return false;
    if (!incremental) cache.ResetReplayTextures();
    if (!incremental) replay_has_texture_history_ = !frame.textures.empty();
    else if (!frame.textures.empty()) replay_has_texture_history_ = true;
    cache.cur_frame_ = static_cast<uint32_t>(wsi_frames_presented_);
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    uint32_t next_slot = TextureCache::kReservedTextures;
    for (const auto& texture : frame.textures) {
        const auto& desc = texture.descriptor;
        const auto& h = desc.image;
        const bool cube = desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE || desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        if (incremental && h.gpu_va != 0ull && cache.Find(h.gpu_va, desc.width, desc.height, desc.view_key)) {
            if (h.slot >= next_slot) next_slot = h.slot + 1;
            continue;
        }
        if (!desc.width || !desc.height || desc.width > 16384 || desc.height > 16384 ||
            !h.gpu_va || h.gpu_va >= (1ull << 48) || h.slot < next_slot || h.slot >= TextureCache::kMaxTextures ||
            !ValidateTextureHistoryShape(h) ||
            !desc.view_mips || desc.base_mip >= h.mips || desc.view_mips > h.mips - desc.base_mip ||
            (!texture.resident.empty() && texture.resident.size() != h.layers) ||
            (cube && (h.width != h.height || h.layers % 6 != 0)) ||
            (desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE && h.layers != 6) ||
            (desc.view_type == VK_IMAGE_VIEW_TYPE_2D && h.layers != 1) ||
            (desc.view_type == VK_IMAGE_VIEW_TYPE_1D && h.layers != 1) ||
            (h.tex_type == 2) != (desc.view_type == VK_IMAGE_VIEW_TYPE_3D) ||
            (h.tex_type == 1) != (desc.view_type == VK_IMAGE_VIEW_TYPE_1D || desc.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) ||
            (!cube && desc.view_type != VK_IMAGE_VIEW_TYPE_1D && desc.view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
             desc.view_type != VK_IMAGE_VIEW_TYPE_2D && desc.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
             desc.view_type != VK_IMAGE_VIEW_TYPE_3D) ||
            cache.Find(h.gpu_va, desc.width, desc.height, desc.view_key)) return false;
        next_slot = h.slot + 1;
        const uint8_t* resident = texture.resident.empty() ? nullptr : texture.resident.data();

        const uint32_t min_res_mip = TextureHistoryMinMip(h);
        const bool restore_sparse =
            (min_res_mip > 0u) && ctx_->has_sparse_image_2d && ctx_->has_sparse_aliased &&
            ctx_->GetImageSparseMemoryRequirements != nullptr && ctx_->QueueBindSparse != nullptr;
        CachedTexture e{};
        e.gpu_va = h.gpu_va;
        e.view_key = desc.view_key;
        e.guest_bytes = desc.guest_bytes;
        e.width = desc.width;
        e.height = desc.height;
        e.block_height = desc.block_height;
        e.last_frame = cache.cur_frame_;
        if (restore_sparse && min_res_mip > desc.base_mip) {
            e.min_lod_clamp = static_cast<uint8_t>(min_res_mip - desc.base_mip);
        }
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        if (cube) ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        if (restore_sparse) {
            ici.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
        }
        ici.imageType = (h.tex_type == 2) ? VK_IMAGE_TYPE_3D : ((h.tex_type == 1) ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D);
        ici.format = static_cast<VkFormat>(h.format);
        ici.extent = {h.width, h.height, h.depth};
        ici.mipLevels = h.mips;
        ici.arrayLayers = h.layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &e.image) != VK_SUCCESS) return false;
        auto fail = [&]() {
            platform::Log("gpu_rec: texture restore failed slot=%u fmt=%u", h.slot, h.format);
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
            ctx_->DestroyImage(ctx_->device, e.image, nullptr);
            if (e.memory) cache.ReturnImageMem(e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type);
            return false;
        };
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, e.image, &req);
        if (restore_sparse) {
            uint32_t sreq_cnt = 0;
            ctx_->GetImageSparseMemoryRequirements(ctx_->device, e.image, &sreq_cnt, nullptr);
            std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
            if (sreq_cnt > 0u) {
                ctx_->GetImageSparseMemoryRequirements(ctx_->device, e.image, &sreq_cnt, sreqs.data());
            }
            VkSparseImageMemoryRequirements csreq{};
            bool found_c = false;
            for (const auto& sr : sreqs) {
                if ((sr.formatProperties.aspectMask & h.aspect) != 0) {
                    csreq = sr;
                    found_c = true;
                    break;
                }
            }
            if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
                csreq.formatProperties.imageGranularity.height == 0u) return fail();
            const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) return fail();
            const uint64_t tile_bytes = req.alignment ? req.alignment : 65536ull;
            const uint32_t tw = csreq.formatProperties.imageGranularity.width;
            const uint32_t th = csreq.formatProperties.imageGranularity.height;
            const uint32_t tail_lod = (csreq.imageMipTailFirstLod < h.mips) ? csreq.imageMipTailFirstLod : h.mips;
            const bool single_tail = (csreq.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;
            const bool has_tail = (tail_lod < h.mips && csreq.imageMipTailSize > 0);
            uint64_t per_layer_bytes = 0;
            for (uint32_t m = min_res_mip; m < tail_lod; ++m) {
                const uint32_t mw = std::max(1u, h.width >> m);
                const uint32_t mh = std::max(1u, h.height >> m);
                per_layer_bytes += static_cast<uint64_t>((mw + tw - 1u) / tw) * ((mh + th - 1u) / th) * tile_bytes;
            }
            if (has_tail && !single_tail) {
                per_layer_bytes += ((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes;
            }
            const uint64_t single_tail_bytes =
                (has_tail && single_tail) ? (((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes) : 0ull;
            const uint64_t total_sparse_bytes = per_layer_bytes * h.layers + single_tail_bytes;
            if (total_sparse_bytes == 0ull) return fail();
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, total_sparse_bytes, mt};
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &e.memory) != VK_SUCCESS) return fail();
            e.mem_offset = 0;
            e.slab_id = -1;
            e.alloc_bytes = total_sparse_bytes;
            e.mem_type = mt;
            std::vector<VkSparseImageMemoryBind> ibinds;
            std::vector<VkSparseMemoryBind> obinds;
            VkDeviceSize off = 0;
            for (uint32_t l = 0; l < h.layers; ++l) {
                for (uint32_t m = min_res_mip; m < tail_lod; ++m) {
                    const uint32_t mw = std::max(1u, h.width >> m);
                    const uint32_t mh = std::max(1u, h.height >> m);
                    VkSparseImageMemoryBind sb{};
                    sb.subresource = {h.aspect, m, l};
                    sb.offset = {0, 0, 0};
                    sb.extent = {mw, mh, 1u};
                    sb.memory = e.memory;
                    sb.memoryOffset = off;
                    ibinds.push_back(sb);
                    off += static_cast<uint64_t>((mw + tw - 1u) / tw) * ((mh + th - 1u) / th) * tile_bytes;
                }
                if (has_tail && !single_tail) {
                    VkSparseMemoryBind ob{};
                    ob.resourceOffset = csreq.imageMipTailOffset + static_cast<uint64_t>(l) * csreq.imageMipTailStride;
                    ob.size = csreq.imageMipTailSize;
                    ob.memory = e.memory;
                    ob.memoryOffset = off;
                    obinds.push_back(ob);
                    off += ((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes;
                }
            }
            if (has_tail && single_tail) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = csreq.imageMipTailOffset;
                ob.size = csreq.imageMipTailSize;
                ob.memory = e.memory;
                ob.memoryOffset = off;
                obinds.push_back(ob);
            }
            VkSparseImageMemoryBindInfo ibi{e.image, static_cast<uint32_t>(ibinds.size()), ibinds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{e.image, static_cast<uint32_t>(obinds.size()), obinds.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = ibinds.empty() ? 0u : 1u;
            bsi.pImageBinds = ibinds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = obinds.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = obinds.empty() ? nullptr : &obi;
            ctx_->ResetFence(fence_);
            ctx_->LockQueue();
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, fence_);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) return fail();
            ctx_->WaitFence(fence_);
        } else if (!cache.AllocImageMem(req, &e.memory, &e.mem_offset, &e.slab_id, &e.alloc_bytes, &e.mem_type) ||
                   ctx_->BindImageMemory(ctx_->device, e.image, e.memory, e.mem_offset) != VK_SUCCESS) {
            return fail();
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = e.image;
        ivci.format = ici.format;
        ivci.viewType = static_cast<VkImageViewType>(desc.view_type);
        ivci.components = desc.components;
        ivci.subresourceRange = {h.aspect, desc.base_mip, desc.view_mips, 0, h.layers};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &e.view) != VK_SUCCESS) return fail();
        struct Source {
            const std::vector<ImageHistoryRecord>& stripes;
            size_t index;
        } source{texture.stripes, 0};
        auto upload = [](void* user, const ImageHistory& expected, uint8_t* dst, size_t bytes) {
            auto& src = *static_cast<Source*>(user);
            if (src.index >= src.stripes.size()) return false;
            const auto& stripe = src.stripes[src.index++];
            if (stripe.data.size() != bytes || std::memcmp(&stripe.header, &expected, sizeof(expected))) return false;
            std::memcpy(dst, stripe.data.data(), bytes);
            return true;
        };
        if (!TransferTextureHistory(e.image, h, upload, &source, true, resident) ||
            source.index != source.stripes.size() || !cache.InsertEntry(e, &ici, &ivci)) return fail();
        cache.vram_bytes_ += e.alloc_bytes;
    }
    return true;
}

} // namespace mariachii::gpu
