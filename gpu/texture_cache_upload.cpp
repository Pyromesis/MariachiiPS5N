// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/texture_format_internal.h"
#include "gpu/texture_hash_internal.h"
#include "gpu/texture_codec.h"
#include "gpu/astc_tiles.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/memory_account.h"
#include "memory/scene_residency.h"
#include "platform/hot_config.h"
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
using texture_internal::TicFormatInfo;
using texture_internal::StreamHash64;
using texture_internal::ComputeFastProbeHash64;

namespace {

bool BufferHasNonZero(const uint8_t* p, size_t len) {
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        if (w != 0ull) return true;
    }
    for (; i < len; ++i) {
        if (p[i] != 0u) return true;
    }
    return false;
}

} // namespace

bool TextureCache::EnsureScratchLinear(size_t need_bytes) {
    if (need_bytes > kMaxScratchBytes) return false;
    if (scratch_linear_ != nullptr && need_bytes <= scratch_linear_cap_) return true;
    const size_t base = (need_bytes > kBaseScratchBytes)
                            ? ((need_bytes + (4ull << 20) - 1ull) & ~((4ull << 20) - 1ull))
                            : kBaseScratchBytes;
    const size_t target = (base > kMaxScratchBytes) ? kMaxScratchBytes : base;
    uint8_t* np = nullptr;
    bool use_malloc = false;
    void* mp = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp != MAP_FAILED && mp != nullptr) {
        np = static_cast<uint8_t*>(mp);
    } else {
        np = static_cast<uint8_t*>(std::malloc(target));
        if (!np) return false;
        use_malloc = true;
    }
    if (scratch_linear_ != nullptr) {
        if (scratch_linear_malloc_) std::free(scratch_linear_);
        else munmap(scratch_linear_, scratch_linear_cap_);
    }
    scratch_linear_ = np;
    scratch_linear_cap_ = target;
    scratch_linear_malloc_ = use_malloc;
    if (target > kBaseScratchBytes) last_big_scratch_frame_ = cur_frame_;
    return true;
}

bool TextureCache::EnsureScratchAstc(size_t need_bytes) {
    if (need_bytes > kMaxScratchBytes) return false;
    if (scratch_astc_ != nullptr && need_bytes <= scratch_astc_cap_) return true;
    const size_t base = (need_bytes > kBaseScratchBytes)
                            ? ((need_bytes + (4ull << 20) - 1ull) & ~((4ull << 20) - 1ull))
                            : kBaseScratchBytes;
    const size_t target = (base > kMaxScratchBytes) ? kMaxScratchBytes : base;
    uint8_t* np = nullptr;
    bool use_malloc = false;
    void* mp = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp != MAP_FAILED && mp != nullptr) {
        np = static_cast<uint8_t*>(mp);
    } else {
        np = static_cast<uint8_t*>(std::malloc(target));
        if (!np) return false;
        use_malloc = true;
    }
    if (scratch_astc_ != nullptr) {
        if (scratch_astc_malloc_) std::free(scratch_astc_);
        else munmap(scratch_astc_, scratch_astc_cap_);
    }
    scratch_astc_ = np;
    scratch_astc_cap_ = target;
    scratch_astc_malloc_ = use_malloc;
    if (target > kBaseScratchBytes) last_big_scratch_frame_ = cur_frame_;
    return true;
}

void TextureCache::ReleaseIdleCpuScratch() {
    auto shrink_or_recycle = [&](uint8_t*& ptr, size_t& cap, bool& is_malloc, bool force_shrink) {
        if (ptr == nullptr) return;
        const size_t target = force_shrink ? kBaseScratchBytes : cap;
        void* fresh = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (fresh != MAP_FAILED && fresh != nullptr) {
            if (is_malloc) std::free(ptr);
            else munmap(ptr, cap);
            ptr = static_cast<uint8_t*>(fresh);
            cap = target;
            is_malloc = false;
        }
    };
    const bool has_big = (scratch_linear_cap_ > kBaseScratchBytes || scratch_astc_cap_ > kBaseScratchBytes ||
                          scratch_linear_malloc_ || scratch_astc_malloc_);
    if (has_big && cur_frame_ >= last_big_scratch_frame_ + 60u) {
        if (scratch_linear_cap_ > kBaseScratchBytes || scratch_linear_malloc_) {
            shrink_or_recycle(scratch_linear_, scratch_linear_cap_, scratch_linear_malloc_, true);
        }
        if (scratch_astc_cap_ > kBaseScratchBytes || scratch_astc_malloc_) {
            shrink_or_recycle(scratch_astc_, scratch_astc_cap_, scratch_astc_malloc_, true);
        }
        last_scratch_release_frame_ = cur_frame_;
        return;
    }
    if (cur_frame_ < last_scratch_release_frame_ + 600u) return;
    last_scratch_release_frame_ = cur_frame_;
    shrink_or_recycle(scratch_linear_, scratch_linear_cap_, scratch_linear_malloc_, true);
    shrink_or_recycle(scratch_astc_, scratch_astc_cap_, scratch_astc_malloc_, true);
}

bool TextureCache::BindUploadedImage(CachedTexture& tex, const VkImageViewCreateInfo& view) {
    if (ctx_->BindImageMemory(ctx_->device, tex.image, tex.memory, tex.mem_offset) != VK_SUCCESS ||
        ctx_->CreateImageView(ctx_->device, &view, nullptr, &tex.view) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
        ReturnImageMem(tex.memory, tex.mem_offset, tex.slab_id, tex.alloc_bytes, tex.mem_type);
        return false;
    }
    vram_bytes_ += tex.alloc_bytes;
    return true;
}

const CachedTexture* TextureCache::UploadBlockLinearRgba8(VkCommandBuffer cb, uint64_t gpu_va,
                                                          const uint8_t* swizzled_src,
                                                          uint32_t width, uint32_t height,
                                                          uint32_t block_height_gobs) {
    if (!ctx_ || !swizzled_src || width == 0 || height == 0) return nullptr;
    if (const auto* existing = Find(gpu_va, width, height)) return existing;
    if (entries_.size() >= kMaxTextures) return nullptr;

    const size_t linear_bytes = static_cast<size_t>(width) * height * 4;
    if (!EnsureScratchLinear(linear_bytes)) return nullptr;
    DeswizzleBlockLinear(scratch_linear_, swizzled_src, width, height, 4, block_height_gobs);
    staging_.Reset();
    if (!staging_.PushCopy(scratch_linear_, linear_bytes, 16, nullptr)) return nullptr;
    staging_.FlushWritten();

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return ImageFailure();

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
    if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
        ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
        return ImageFailure();
    }
    tex.last_frame = cur_frame_;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (!BindUploadedImage(tex, ivci)) return ImageFailure();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageExtent = {width, height, 1};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_samp{};
    b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_samp.image = tex.image;
    b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_samp);

    return InsertEntry(tex, &ici, &ivci);
}

const CachedTexture* TextureCache::UploadFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                 const uint8_t* src, uint32_t width, uint32_t height,
                                                 uint32_t tic_format, bool srgb, bool block_linear,
                                                 uint32_t block_height_gobs, uint32_t pitch_bytes,
                                                 uint32_t swizzle_bits, bool* out_staging_full,
                                                 uint32_t depth, uint32_t block_depth_gobs,
                                                 uint32_t tex_type, uint32_t comp_type,
                                                 uint32_t max_mip_level, uint32_t min_mip_level,
                                                 uint32_t tile_width_spacing, uint32_t res_max_mip_level,
                                                 size_t src_contig_bytes, bool maxwell_gob, TextureMapping mapping) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || (!src && (!mapping.translate || !mapping.fastmem)) ||
        width == 0 || height == 0 || width > 16384u || height > 16384u) return nullptr;
    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);
    if (const auto* existing = Find(gpu_va, width, height, view_key)) return existing;
    // A failed image has no Vulkan bytes for the history stream. Retain
    // the original layout, including discontiguous layers and mip tails.
    const auto source_extent = [&]() -> uint64_t {
        auto info = MapTicFormat(tic_format, comp_type, srgb);
        if (tic_format == 0x3au) info = {VK_FORMAT_D16_UNORM, 1, 1, 2, false};
        if (info.vk_fmt == VK_FORMAT_UNDEFINED) return 0;
        const bool volume = tex_type == 2u;
        const uint32_t layers = tex_type == 8u ? depth * 6u : tex_type == 3u ? 6u :
                                (tex_type == 5u || tex_type == 4u) ? depth : 1u;
        const uint32_t slices = volume ? depth : 1u;
        const uint32_t max_slices = (ctx_->max_image_dim_3d > 2048u) ? ctx_->max_image_dim_3d : 2048u;
        if (!layers || !slices || layers > 2048 || slices > max_slices) return 0;
        if (!block_linear) {
            const uint32_t row = (width + info.block_w - 1u) / info.block_w * info.bpb;
            const uint32_t rows = (height + info.block_h - 1u) / info.block_h;
            return uint64_t{std::max(pitch_bytes, row)} * rows * slices * layers;
        }
        if (!block_height_gobs || !block_depth_gobs || tile_width_spacing > 7u) return 0;
        uint32_t count = 1;
        for (auto dim = std::max({width, height, slices}); dim > 1 && tex_type != 7u &&
             count <= max_mip_level && count < 16; dim >>= 1) ++count;
        TegraMipLevelInfo levels[16]{};
        size_t stride = 0;
        ComputeTegraMipLayout(width, height, slices, info.block_w, info.block_h, info.bpb,
                              block_height_gobs, volume ? block_depth_gobs : 1u, tile_width_spacing,
                              count, volume, levels, &stride);
        const auto& last = levels[count - 1];
        return (layers - 1u) * stride + last.src_offset + last.src_bytes;
    };
    const auto remember_missing = [&] {
        if (mapping.capture) mapping.capture->MissingTexture(gpu_va, source_extent());
    };
    const auto image_failure = [&] {
        remember_missing();
        return ImageFailure();
    };
    if (active_count_ >= kMaxTextures) {
        remember_missing();
        return nullptr;
    }

    // Only deterministic unsupported layouts are negative-cached. A failed
    // image creation, memory bind, or view must be retried after pressure falls.
    auto cache_fallback = [&](const char* why) -> const CachedTexture* {
        ++frame_unsupported_;
#ifdef MARIACHII_HOST_BUILD
        if (std::getenv("MARIACHII_TRACE_TEXTURES"))
            platform::Log("tex_cache: unsupported %s %ux%ux%u type=%u fmt=%u", why, width, height,
                          depth, tex_type, tic_format);
#else
        (void)why;
#endif
        if (active_count_ < kMaxTextures) {
            CachedTexture fb{};
            fb.gpu_va = gpu_va;
            fb.view_key = view_key;
            fb.guest_bytes = source_extent();
            fb.width = width;
            fb.height = height;
            fb.last_frame = cur_frame_;
            return InsertEntry(fb); // view == VK_NULL_HANDLE marks unsupported/negative-cached
        }
        return nullptr;
    };

    // Handle depth/shadow map TIC formats (Z16=0x3A, S8Z24=0x2B, Z24S8=0x29, X8Z24=0x2A, Z32=0x2F, Z32_X24S8=0x30).
    // For Z16 (0x3A, e.g. 512x512x6 static world shadow maps), untile real 16-bit depth from guest RAM into
    // VK_FORMAT_D16_UNORM whenever guest memory holds non-zero depth data; fall back to 1x1 1.0f D32_SFLOAT otherwise.
    if (tic_format == 0x29u || tic_format == 0x2Au || tic_format == 0x2Bu ||
        tic_format == 0x2Fu || tic_format == 0x30u || tic_format == 0x3Au) {
        const bool is_arr = (tex_type == 5u);
        const uint32_t layers = is_arr ? (depth >= 1u && depth <= 128u ? depth : 1u) : 1u;
        if (tic_format == 0x3Au && scratch_linear_ != nullptr && width <= 4096u && height <= 4096u) {
            const size_t z_slice_bytes = static_cast<size_t>(width) * height * 2u;
            const size_t z_total_bytes = z_slice_bytes * layers;
            if (z_total_bytes > 0u && EnsureScratchLinear(z_total_bytes) &&
                z_total_bytes + 4096u <= staging_.Capacity()) {
                bool z_ok = false;
                size_t z_layer_stride = z_slice_bytes;
                TegraMipLevelInfo zmips[16]{};
                if (block_linear) {
                    const uint32_t gm_cnt = (max_mip_level + 1u <= 16u) ? (max_mip_level + 1u) : 16u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, 2u, block_height_gobs, 1u,
                                          tile_width_spacing, gm_cnt, false, zmips, &z_layer_stride);
                    const size_t need_end = static_cast<size_t>(layers - 1u) * z_layer_stride + zmips[0].src_bytes;
                    if (src_contig_bytes == 0u || need_end <= src_contig_bytes) {
                        for (uint32_t l = 0; l < layers; ++l) {
                            DeswizzleBlockLinearAligned(
                                scratch_linear_ + static_cast<size_t>(l) * z_slice_bytes,
                                src + static_cast<size_t>(l) * z_layer_stride,
                                zmips[0].blocks_w, zmips[0].blocks_h, 2u, zmips[0].bh_gobs, zmips[0].gobs_x,
                                maxwell_gob);
                        }
                        z_ok = true;
                    }
                } else {
                    const size_t row_bytes = static_cast<size_t>(width) * 2u;
                    const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
                    const size_t need_end = static_cast<size_t>(layers) * height * stride;
                    if (src_contig_bytes == 0u || need_end <= src_contig_bytes) {
                        for (uint32_t l = 0; l < layers; ++l) {
                            uint8_t* dst_l = scratch_linear_ + static_cast<size_t>(l) * z_slice_bytes;
                            const uint8_t* src_l = src + static_cast<size_t>(l) * height * stride;
                            for (uint32_t y = 0; y < height; ++y) {
                                std::memcpy(dst_l + static_cast<size_t>(y) * row_bytes,
                                            src_l + static_cast<size_t>(y) * stride, row_bytes);
                            }
                        }
                        z_ok = true;
                    }
                }
                if (z_ok) {
                    const auto* z16 = reinterpret_cast<const uint16_t*>(scratch_linear_);
                    const size_t total_px = static_cast<size_t>(width) * height * layers;
                    uint16_t max_z = 0u;
                    for (size_t i = 0; i < total_px; ++i) {
                        if (z16[i] > max_z) { max_z = z16[i]; break; }
                    }
                    if (max_z > 0u) {
                        uint64_t stage_va = 0;
                        if (!staging_.PushCopy(scratch_linear_, z_total_bytes, 16, &stage_va)) {
                            if (out_staging_full) *out_staging_full = true;
                            return nullptr;
                        }
                        const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
                        staging_.FlushWritten();

                        CachedTexture tex{};
                        tex.gpu_va = gpu_va;
                        tex.view_key = view_key;
                        tex.width = width;
                        tex.height = height;
                        tex.block_height = block_height_gobs;
                        VkImageCreateInfo ici{};
                        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                        ici.imageType = VK_IMAGE_TYPE_2D;
                        ici.format = VK_FORMAT_D16_UNORM;
                        ici.extent = {width, height, 1u};
                        ici.mipLevels = 1;
                        ici.arrayLayers = layers;
                        ici.samples = VK_SAMPLE_COUNT_1_BIT;
                        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
                        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();
                        VkMemoryRequirements ireq{};
                        ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
                        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
                            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
                            if (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 60u) {
                                EvictStale(240u);
                            }
                            return image_failure();
                        }
                        tex.last_frame = cur_frame_;
                        VkImageViewCreateInfo ivci{};
                        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                        ivci.image = tex.image;
                        ivci.viewType = is_arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        ivci.format = VK_FORMAT_D16_UNORM;
                        ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        if (!BindUploadedImage(tex, ivci)) return image_failure();

                        VkImageMemoryBarrier b_dst{};
                        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        b_dst.image = tex.image;
                        b_dst.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = stage_off;
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers};
                        b2i.imageExtent = {width, height, 1u};
                        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
                        VkImageMemoryBarrier b_samp{};
                        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        b_samp.image = tex.image;
                        b_samp.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
                        return InsertEntry(tex, &ici, &ivci);
                    }
                }
            }
        }
        float ones[128];
        for (uint32_t i = 0; i < layers; ++i) ones[i] = 1.0f;
        uint64_t stage_va = 0;
        if (!staging_.PushCopy(ones, static_cast<size_t>(layers) * sizeof(float), 16, &stage_va)) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
        staging_.FlushWritten();

        CachedTexture tex{};
        tex.gpu_va = gpu_va;
        tex.view_key = view_key;
        tex.width = width;
        tex.height = height;
        tex.block_height = block_height_gobs;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_D32_SFLOAT;
        ici.extent = {1u, 1u, 1u};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();
        VkMemoryRequirements ireq{};
        ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
            return image_failure();
        }
        tex.last_frame = cur_frame_;
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = tex.image;
        ivci.viewType = is_arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_D32_SFLOAT;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        if (!BindUploadedImage(tex, ivci)) return image_failure();

        VkImageMemoryBarrier b_dst{};
        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_dst.image = tex.image;
        b_dst.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
        VkBufferImageCopy b2i{};
        b2i.bufferOffset = stage_off;
        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers};
        b2i.imageExtent = {1u, 1u, 1u};
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
        return InsertEntry(tex, &ici, &ivci);
    }

    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED) {
        return cache_fallback("unk_fmt");
    }

    const uint32_t max_3d = (ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
    const uint32_t max_1d = (ctx_->props.limits.maxImageDimension1D > 0u) ? ctx_->props.limits.maxImageDimension1D : 16384u;
    const bool is_1d = (tex_type == 0u && height == 1u && width <= max_1d &&
                        !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u);
    const bool is_1d_array = (tex_type == 4u && height == 1u && width <= max_1d && depth >= 1u && depth <= 2048u &&
                              !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u);
    const bool is_3d = (tex_type == 2u && depth > 1u &&
                        width <= max_3d && height <= max_3d && depth <= max_3d && !fi.is_astc);
    const bool is_cube = (tex_type == 3u && width == height);
    const bool is_cube_array = (tex_type == 8u && width == height && depth >= 1u && depth <= 32u);
    const bool is_2d_array = (tex_type == 5u && depth >= 1u && depth <= 2048u);
    const uint32_t eff_depth = is_3d ? depth : 1u;
    const uint32_t eff_layers = is_cube_array ? (depth * 6u) : (is_cube ? 6u : ((is_2d_array || is_1d_array) ? depth : 1u));
    const uint32_t bw = (width + fi.block_w - 1u) / fi.block_w;
    const uint32_t bh = (height + fi.block_h - 1u) / fi.block_h;
    const size_t slice_bytes = static_cast<size_t>(bw) * bh * fi.bpb;
    const size_t linear_bytes = slice_bytes * eff_depth * eff_layers;
    uint32_t max_dim_mips = 1u;
    {
        uint32_t md = std::max(std::max(width, height), eff_depth);
        while (md > 1u && max_dim_mips < 16u) {
            md >>= 1;
            ++max_dim_mips;
        }
    }
    TegraMipLevelInfo mips[16]{};
    size_t src_layer_stride = 0;
    size_t mip_dst_off[16]{};
    size_t mip_dst_slice[16]{};
    uint32_t mip_levels = 1u;
    size_t total_dst_bytes = linear_bytes;

    bool stream_volume = is_3d && block_linear && linear_bytes > kMaxScratchBytes;
    const uint32_t guest_3d_mips = (is_3d && block_linear) ? std::min(max_mip_level + 1u, max_dim_mips) : 1u;
    if (is_3d && block_linear) {
        ComputeTegraMipLayout(width, height, eff_depth, fi.block_w, fi.block_h, fi.bpb,
                              block_height_gobs, block_depth_gobs, tile_width_spacing, guest_3d_mips,
                              true, mips, &src_layer_stride);
        if (mips[0].src_bytes > kMaxScratchBytes) stream_volume = true;
    }
    const bool use_gpu_astc = fi.is_astc && !is_3d && ClaimAstcWorkspace();
    const bool stream_astc = use_gpu_astc && (width > AstcTiles::kExtent || height > AstcTiles::kExtent ||
                                              linear_bytes > kMaxScratchBytes);
    const bool stream_linear = !is_3d && !is_1d && !is_1d_array && !block_linear && !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u &&
                               linear_bytes > kMaxScratchBytes && linear_bytes <= (256ull << 20) &&
                               width <= ctx_->props.limits.maxImageDimension2D &&
                               height <= ctx_->props.limits.maxImageDimension2D;
    const bool stream_bl_2d = !is_3d && !is_1d && !is_1d_array && block_linear && !fi.is_astc &&
                              linear_bytes > kMaxScratchBytes && linear_bytes <= (256ull << 20) &&
                              width <= ctx_->props.limits.maxImageDimension2D &&
                              height <= ctx_->props.limits.maxImageDimension2D &&
                              scratch_astc_ != nullptr;
    const bool streamed = stream_volume || stream_astc || stream_linear || stream_bl_2d;
    if (!linear_bytes || (!streamed && linear_bytes > kMaxScratchBytes)) {
        return cache_fallback("lin_32m");
    }

    // Tegra block-linear mipmap & per-layer layout math (supports full mip chains + Cube_Array + tile_width_spacing!)
    const uint32_t max_2d_mips = (max_dim_mips < 12u) ? max_dim_mips : 12u;
    const bool allow_mips = block_linear && !is_3d && (tex_type != 7u) && (max_mip_level > 0u) &&
                            (!fi.is_astc || use_gpu_astc);
    const uint32_t guest_mips_raw = (block_linear && !is_3d && tex_type != 7u)
                                        ? ((max_mip_level + 1u < max_2d_mips) ? (max_mip_level + 1u) : max_2d_mips)
                                        : 1u;

    if (stream_volume) {
        mip_levels = guest_3d_mips;
        total_dst_bytes = 0;
        for (uint32_t m = 0; m < mip_levels; ++m) {
            const auto& mip = mips[m];
            mip_dst_off[m] = (total_dst_bytes + 15u) & ~size_t{15};
            total_dst_bytes = mip_dst_off[m] + size_t(mip.blocks_w) * mip.blocks_h * mip.depth * fi.bpb;
        }
    } else if (is_3d && block_linear) {
        const size_t max_stage = (staging_.Capacity() / 2u < kMaxScratchBytes)
                                     ? (staging_.Capacity() / 2u) : kMaxScratchBytes;
        size_t dst_cursor = 0;
        mip_levels = 0;
        for (uint32_t m = 0; m < guest_3d_mips; ++m) {
            const size_t m_bytes = static_cast<size_t>(mips[m].blocks_w) * mips[m].blocks_h * mips[m].depth * fi.bpb;
            const size_t aligned_off = (dst_cursor + 15u) & ~size_t{15};
            const size_t src_end = mips[m].src_offset + mips[m].src_bytes;
            if (m > 0u && (aligned_off + m_bytes > max_stage || src_end > kMaxScratchBytes)) break;
            if (m > 0u && !mapping.translate && src_contig_bytes > 0u && src_end > src_contig_bytes) break;
            mip_dst_off[m] = aligned_off;
            mip_dst_slice[m] = m_bytes;
            dst_cursor = aligned_off + m_bytes;
            ++mip_levels;
        }
        if (mip_levels == 0u) {
            mip_levels = 1u;
            mip_dst_off[0] = 0;
            mip_dst_slice[0] = linear_bytes;
            total_dst_bytes = linear_bytes;
        } else {
            total_dst_bytes = dst_cursor;
        }
    } else if (block_linear && !is_3d) {
        ComputeTegraMipLayout(width, height, 1u, fi.block_w, fi.block_h, fi.bpb,
                              block_height_gobs, 1u, tile_width_spacing, guest_mips_raw,
                              false, mips, &src_layer_stride);
        const uint32_t want_mips = (allow_mips && !stream_bl_2d) ? guest_mips_raw : 1u;
        const size_t max_stage = (staging_.Capacity() / 2u < kMaxScratchBytes)
                                     ? (staging_.Capacity() / 2u) : kMaxScratchBytes;
        size_t dst_cursor = 0;
        mip_levels = 0;
        for (uint32_t m = 0; m < want_mips; ++m) {
            const size_t m_slice = static_cast<size_t>(mips[m].blocks_w) * mips[m].blocks_h * fi.bpb;
            const size_t m_all_layers = m_slice * eff_layers;
            const size_t aligned_off = (dst_cursor + 15u) & ~size_t{15};
            if (!stream_astc && m > 0u && aligned_off + m_all_layers > max_stage) break;
            if (src_contig_bytes > 0u) {
                const size_t need_end = static_cast<size_t>(eff_layers - 1u) * src_layer_stride +
                                        mips[m].src_offset + mips[m].src_bytes;
                if (!stream_astc && m > 0u && need_end > src_contig_bytes) break;
            }
            mip_dst_off[m] = aligned_off;
            mip_dst_slice[m] = m_slice;
            dst_cursor = aligned_off + m_all_layers;
            ++mip_levels;
        }
        if (mip_levels == 0u) {
            mip_levels = 1u;
            mip_dst_off[0] = 0;
            mip_dst_slice[0] = slice_bytes;
            total_dst_bytes = linear_bytes;
        } else {
            total_dst_bytes = dst_cursor;
        }
    } else {
        mips[0].width = width;
        mips[0].height = height;
        mips[0].depth = eff_depth;
        mips[0].blocks_w = bw;
        mips[0].blocks_h = bh;
        mips[0].bh_gobs = block_height_gobs;
        mips[0].bd_gobs = block_depth_gobs;
        mip_dst_off[0] = 0;
        mip_dst_slice[0] = slice_bytes;
    }

    // Rebase the first visible mip of a 2D view to level zero in its own image.
    // Keep the full guest layout for address translation, dirty checks and hashes.
    const uint32_t base_mip = (min_mip_level < mip_levels) ? min_mip_level : 0u;
    const uint32_t max_v_mip = (res_max_mip_level < mip_levels && res_max_mip_level >= base_mip)
                                   ? res_max_mip_level : (mip_levels - 1u);
    const bool subchain = base_mip && tex_type == 1u && depth == 1u && block_linear && !streamed &&
                          !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u &&
                          res_max_mip_level == max_v_mip;
    const uint32_t first_upload_mip = subchain ? base_mip : 0u;
    const uint32_t upload_levels = subchain ? max_v_mip - first_upload_mip + 1u : mip_levels;
    if (subchain) {
        const size_t prefix = mip_dst_off[first_upload_mip];
        for (uint32_t m = first_upload_mip; m <= max_v_mip; ++m) mip_dst_off[m] -= prefix;
        total_dst_bytes = mip_dst_off[max_v_mip] + mip_dst_slice[max_v_mip];
    }
    if (stream_volume || stream_astc) {
        if (total_dst_bytes > staging_.Capacity()) return image_failure();
        const size_t offset = (staging_.UsedBytes() + 15u) & ~size_t{15};
        if (offset > staging_.Limit() || total_dst_bytes > staging_.Limit() - offset) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
    }
    if (!EnsureScratchLinear(streamed ? kBaseScratchBytes : total_dst_bytes)) {
        return cache_fallback("dst_32m");
    }
#ifndef MARIACHII_HOST_BUILD
    // Fast pre-untile guard: if recent frames already exhausted physical Direct Memory (< 192 MiB reserve),
    // no retired texture is GPU-quiescent yet, and no existing slab has a free block large enough for
    // this texture, bail out before unpacking or CPU-deswizzling guest pages.
    if ((oom_wait_idle_frame_ != 0u && cur_frame_ <= oom_wait_idle_frame_ + 2u) ||
        (dm_reserve_hit_frame_ != 0u && cur_frame_ <= dm_reserve_hit_frame_ + 2u)) {
        bool has_reapable_retired = false;
        for (const auto& r : retired_) {
            if (r.retire_frame + 4u <= cur_frame_) {
                has_reapable_retired = true;
                break;
            }
        }
        uint64_t cached_free = 0;
        if (!has_reapable_retired &&
            platform::MemoryAccount::QueryImageHeadroom(cached_free) &&
            cached_free < 192ull * 1024 * 1024) {
            bool has_slab_room = false;
            for (const auto& sl : slabs_) {
                if (sl.memory != VK_NULL_HANDLE && sl.used_blocks < sl.total_blocks &&
                    sl.block_bytes >= total_dst_bytes) {
                    has_slab_room = true;
                    break;
                }
            }
            if (!has_slab_room) {
                remember_missing();
                return nullptr;
            }
        }
    }
#endif
    const uint8_t* orig_guest_src = src;
    size_t uploaded_guest_src_bytes = 0u;
    if (!streamed && scratch_astc_ != nullptr && (!fi.is_astc || use_gpu_astc)) {
        size_t total_src_bytes = 0u;
        if (is_3d) {
            if (block_linear) {
                total_src_bytes = mips[mip_levels - 1u].src_offset + mips[mip_levels - 1u].src_bytes;
            } else {
                total_src_bytes = linear_bytes;
            }
        } else if (block_linear) {
            size_t max_mip_end = 0u;
            for (uint32_t m = 0; m < mip_levels; ++m) {
                const size_t me = mips[m].src_offset + mips[m].src_bytes;
                if (me > max_mip_end) max_mip_end = me;
            }
            total_src_bytes = static_cast<size_t>(eff_layers - 1u) * src_layer_stride + max_mip_end;
        } else {
            const size_t row_bytes = static_cast<size_t>(bw) * fi.bpb;
            const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
            total_src_bytes = static_cast<size_t>(eff_layers) * bh * stride;
        }
        uploaded_guest_src_bytes = total_src_bytes;
        if (!EnsureScratchAstc(total_src_bytes)) {
            return cache_fallback("src_32m");
        }
        if (total_src_bytes > 0u) {
            if (total_src_bytes >= 128ull * 1024u && src != nullptr) {
                platform::PrefetchGuestRange(src, total_src_bytes, /*priority=*/0u);
            }
            const bool use_gmmu_walk =
                (mapping.translate != nullptr && mapping.fastmem != nullptr) &&
                (src == nullptr || (src_contig_bytes > 0u && src_contig_bytes < total_src_bytes));
            if (use_gmmu_walk) {
                size_t done = 0u;
                while (done < total_src_bytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cpu = mapping.translate(gpu_va + done, &contig, mapping.user);
                    const size_t rem = total_src_bytes - done;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                        const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                            mapping.fastmem + cpu, take, scratch_astc_ + done, take);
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
                src = scratch_astc_;
            } else if (src != nullptr) {
                src = platform::ReadGuestRangeNoUnpack(src, total_src_bytes, scratch_astc_,
                                                       scratch_astc_cap_, pfor_fn_, pfor_ctx_);
            } else {
                std::memset(scratch_astc_, 0, total_src_bytes);
                src = scratch_astc_;
            }
        }
    }
    uint8_t* linear_tmp = scratch_linear_;
    if (streamed) {
        // Read bounded windows directly into the frame's staging slot after
        // reserving the image. Never substitute a smaller base mip.
        if (block_linear) {
            const auto& last = mips[mip_levels - 1];
            uploaded_guest_src_bytes = size_t(eff_layers - 1) * src_layer_stride + last.src_offset + last.src_bytes;
        } else {
            src_layer_stride = size_t(bh) * std::max(pitch_bytes, bw * fi.bpb);
            uploaded_guest_src_bytes = eff_layers * src_layer_stride;
        }
        if (uploaded_guest_src_bytes >= 128ull * 1024u && orig_guest_src != nullptr) {
            platform::PrefetchGuestRange(orig_guest_src, uploaded_guest_src_bytes, /*priority=*/0u);
        }
    } else if (is_3d) {
        if (block_linear) {
            for (uint32_t m = 0; m < mip_levels; ++m) {
                const size_t blk_bytes = static_cast<size_t>(mips[m].bh_gobs) * mips[m].bd_gobs * 512u;
                const uint32_t total_blks = (blk_bytes > 0u) ? static_cast<uint32_t>(mips[m].src_bytes / blk_bytes) : 0u;
                if (total_blks > 0u) {
                    DeswizzleVolumeTiles(linear_tmp + mip_dst_off[m], src + mips[m].src_offset,
                                         mips[m], fi.bpb, 0u, total_blks, maxwell_gob);
                }
            }
        } else {
            std::memcpy(linear_tmp, src, linear_bytes);
        }
        bool all_zero = true;
        for (size_t i = 0; i < linear_bytes; ++i) {
            if (linear_tmp[i] != 0) { all_zero = false; break; }
        }
        if (all_zero && fi.vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
            width == 8u && height == 8u && eff_depth == 8u) {
            auto f32_to_f16 = [](float v) -> uint32_t {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
                uint32_t mant = (bits >> 13) & 0x3FFu;
                if (exp <= 0) return 0u;
                if (exp >= 31) return 0x7C00u;
                return (static_cast<uint32_t>(exp) << 10) | mant;
            };
            auto* dst32 = reinterpret_cast<uint32_t*>(linear_tmp);
            for (uint32_t z = 0; z < eff_depth; ++z) {
                const uint32_t b10 = (f32_to_f16(static_cast<float>(z) / 7.0f) >> 5) & 0x3FFu;
                for (uint32_t y = 0; y < height; ++y) {
                    const uint32_t g11 = (f32_to_f16(static_cast<float>(y) / 7.0f) >> 4) & 0x7FFu;
                    for (uint32_t x = 0; x < width; ++x) {
                        const uint32_t r11 = (f32_to_f16(static_cast<float>(x) / 7.0f) >> 4) & 0x7FFu;
                        const size_t idx = (static_cast<size_t>(z) * height + y) * width + x;
                        dst32[idx] = r11 | (g11 << 11) | (b10 << 22);
                    }
                }
            }
        }
        if (all_zero && fi.vk_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            auto* dst16 = reinterpret_cast<uint16_t*>(linear_tmp);
            if (width == 32u && height == 32u && eff_depth == 32u) {
                auto f32_to_f16 = [](float v) -> uint16_t {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, 4);
                    const uint32_t sign = (bits >> 16) & 0x8000u;
                    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
                    uint32_t mant = (bits >> 13) & 0x3FFu;
                    if (exp <= 0) return static_cast<uint16_t>(sign);
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
                };
                for (uint32_t z = 0; z < eff_depth; ++z) {
                    const uint16_t hb = f32_to_f16(static_cast<float>(z) / 31.0f);
                    for (uint32_t y = 0; y < height; ++y) {
                        const uint16_t hg = f32_to_f16(static_cast<float>(y) / 31.0f);
                        for (uint32_t x = 0; x < width; ++x) {
                            const uint16_t hr = f32_to_f16(static_cast<float>(x) / 31.0f);
                            const size_t idx = (static_cast<size_t>(z) * height + y) * width + x;
                            dst16[idx * 4 + 0] = hr;
                            dst16[idx * 4 + 1] = hg;
                            dst16[idx * 4 + 2] = hb;
                            dst16[idx * 4 + 3] = 0x3C00u; // 1.0f
                        }
                    }
                }
            } else {
                // Volumetric froxel/atmosphere LUT: neutral {0, 0, 0, 1.0} (zero inscattering, full transmittance)
                const size_t total_px = static_cast<size_t>(width) * height * eff_depth;
                for (size_t i = 0; i < total_px; ++i) {
                    dst16[i * 4 + 3] = 0x3C00u;
                }
            }
        }
        static std::atomic<uint32_t> s_3d_tex_logs{0u};
        if (s_3d_tex_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
            platform::Log("tex_cache: 3D tex gpu=0x%llx %ux%ux%u fmt=0x%02x bl=%u bh=%u bd=%u seeded=%u",
                          static_cast<unsigned long long>(gpu_va), width, height, eff_depth,
                          tic_format, block_linear ? 1u : 0u, block_height_gobs, block_depth_gobs,
                          all_zero ? 1u : 0u);
        }
    } else if (block_linear) {
        struct DeswizzleWork {
            uint8_t* dst;
            const uint8_t* src;
            uint32_t bw, bh, bpb, bh_gobs, gobs_x;
            bool maxwell;
        };
        const auto run_tiles = [](uint32_t begin, uint32_t end, uint32_t, void* u) {
            const auto& w = *static_cast<const DeswizzleWork*>(u);
            DeswizzleBlockLinearAlignedTiles(w.dst, w.src, w.bw, w.bh, w.bpb, w.bh_gobs, w.gobs_x,
                                             begin, end, w.maxwell);
        };
        for (uint32_t m = first_upload_mip; m < first_upload_mip + upload_levels; ++m) {
            const uint32_t tile_cnt = BlockLinearTileCount(mips[m].blocks_w, mips[m].blocks_h, fi.bpb, mips[m].bh_gobs);
            const bool use_par = (pfor_fn_ != nullptr && mip_dst_slice[m] >= 128u * 1024u && tile_cnt >= 16u);
            for (uint32_t l = 0; l < eff_layers; ++l) {
                uint8_t* dst_p = linear_tmp + mip_dst_off[m] + static_cast<size_t>(l) * mip_dst_slice[m];
                const uint8_t* src_p = src + static_cast<size_t>(l) * src_layer_stride + mips[m].src_offset;
                if (use_par) {
                    DeswizzleWork w{dst_p, src_p, mips[m].blocks_w, mips[m].blocks_h, fi.bpb,
                                    mips[m].bh_gobs, mips[m].gobs_x, maxwell_gob};
                    pfor_fn_(tile_cnt, run_tiles, &w, pfor_ctx_);
                } else {
                    DeswizzleBlockLinearAligned(dst_p, src_p, mips[m].blocks_w, mips[m].blocks_h, fi.bpb,
                                                mips[m].bh_gobs, mips[m].gobs_x, maxwell_gob);
                }
            }
        }
    } else {
        const size_t row_bytes = static_cast<size_t>(bw) * fi.bpb;
        const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
        for (uint32_t l = 0; l < eff_layers; ++l) {
            uint8_t* dst_l = linear_tmp + static_cast<size_t>(l) * slice_bytes;
            const uint8_t* src_l = src + static_cast<size_t>(l) * bh * stride;
            for (uint32_t y = 0; y < bh; ++y) {
                std::memcpy(dst_l + static_cast<size_t>(y) * row_bytes,
                            src_l + static_cast<size_t>(y) * stride, row_bytes);
            }
        }
    }

    // Neutral 1.0f seed for all-zero 1x1 float LUT/exposure textures (written by unexecuted compute shaders)
    if (!streamed && width == 1u && height == 1u && (tic_format == 0x01u || tic_format == 0x0Fu)) {
        bool all_zero = true;
        for (size_t i = 0; i < linear_bytes; ++i) {
            if (linear_tmp[i] != 0) { all_zero = false; break; }
        }
        if (all_zero) {
            const float one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            std::memcpy(linear_tmp, one, linear_bytes <= 16 ? linear_bytes : 16);
            static uint32_t s_seed1x1_logs = 0;
            if (s_seed1x1_logs < 16u) {
                ++s_seed1x1_logs;
                platform::Log("tex_cache: seeded all-zero 1x1 float tex gpu=0x%llx fmt=0x%02x with 1.0f",
                              static_cast<unsigned long long>(gpu_va), tic_format);
            }
        }
    }

    const uint8_t* upload_ptr = linear_tmp;
    size_t upload_bytes = total_dst_bytes;
    VkFormat upload_vk_fmt = fi.vk_fmt;
    const auto target = fi.is_astc ? codec::Storage({fi.block_w, fi.block_h}, width, height, eff_layers, srgb)
                                   : codec::Target{};
    const VkFormat decoded_format = target.wide ? VK_FORMAT_R16G16B16A16_UNORM :
                                    srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    bool astc_as_bc3 = false;
    if (use_gpu_astc) {
        astc_as_bc3 = target.bc3;
        size_t need_jobs = astc_jobs_.size();
        for (uint32_t m = 0; m < mip_levels; ++m) {
            if (stream_astc) {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                if (!tiles.Rows()) return cache_fallback("astc_block_height");
                need_jobs += size_t(eff_layers) * tiles.Count();
                continue;
            }
            uint32_t tw = ((mips[m].blocks_w * fi.block_w) + 15u) & ~15u;
            uint32_t th = ((mips[m].blocks_h * fi.block_h) + 15u) & ~15u;
            if (tw == 0u) tw = 16u;
            if (th == 0u) th = 16u;
            if (tw > kAstcAtlasW) tw = kAstcAtlasW;
            if (th > kAstcAtlasH) th = kAstcAtlasH;
            uint32_t mc = (kAstcAtlasW / tw > 0u) ? (kAstcAtlasW / tw) : 1u;
            uint32_t mr = (kAstcAtlasH / th > 0u) ? (kAstcAtlasH / th) : 1u;
            uint32_t max_ch = mc * mr;
            if (astc_as_bc3 || target.wide) {
                const size_t bcs = target.wide ? size_t(mips[m].width)*mips[m].height*8u :
                    size_t((mips[m].width + 3u) >> 2) * ((mips[m].height + 3u) >> 2) * 16u;
                const uint32_t mbc = (bcs > 0u) ? static_cast<uint32_t>(kBc3ScratchBytes / bcs) : UINT32_MAX;
                if (mbc < max_ch) max_ch = mbc;
            }
            if (max_ch == 0u) max_ch = 1u;
            need_jobs += (eff_layers + max_ch - 1u) / max_ch;
        }
        if (astc_desc_buf_.UsedBytes() + (need_jobs + 4u) * astc_dset_stride_ > astc_desc_buf_.Limit()) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        upload_vk_fmt = astc_as_bc3 ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK)
                                    : decoded_format;
        upload_ptr = linear_tmp;
        upload_bytes = total_dst_bytes;
    } else if (fi.is_astc) {
        const size_t rgba_slice = size_t(width)*height*(target.wide ? 8u : 4u);
        upload_vk_fmt = decoded_format;
        const size_t rgba_bytes = rgba_slice * eff_layers;
        if (!EnsureScratchAstc(rgba_bytes)) return cache_fallback("astc_32m");
        const uint64_t ta0 = platform::NowNs();
        for (uint32_t l = 0; l < eff_layers; ++l) {
            const std::span<const uint8_t> input{linear_tmp + size_t(l)*slice_bytes, slice_bytes};
            const std::span<uint8_t> output{scratch_astc_ + size_t(l)*rgba_slice, rgba_slice};
            const codec::AstcFootprint fp{fi.block_w, fi.block_h};
            const bool ok = target.wide ? codec::DecodeAstc16(input, fp, width, height, output) :
                                          codec::DecodeAstc(input, fp, width, height, srgb, output);
            if (!ok) return cache_fallback("astc_input");
        }
        const uint64_t ta1 = platform::NowNs();
        frame_astc_ns_ += (ta1 - ta0);
        if (target.bc3) {
            const size_t bc3_slice = static_cast<size_t>((width + 3u) >> 2) * ((height + 3u) >> 2) * 16u;
            const size_t bc3_bytes = bc3_slice * eff_layers;
            if (EnsureScratchLinear(bc3_bytes)) {
                for (uint32_t l = 0; l < eff_layers; ++l) {
                    if (!codec::EncodeBc3({scratch_astc_ + size_t(l)*rgba_slice, rgba_slice}, width, height,
                                          {scratch_linear_ + size_t(l)*bc3_slice, bc3_slice}))
                        return cache_fallback("astc_output");
                }
                frame_bc3_ns_ += (platform::NowNs() - ta1);
                upload_ptr = scratch_linear_;
                upload_bytes = bc3_bytes;
                upload_vk_fmt = srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
                astc_as_bc3 = true;
            }
        }
        if (!astc_as_bc3) {
            upload_ptr = scratch_astc_;
            upload_bytes = rgba_bytes;
        }
    }

    uint64_t stage_va = 0;
    if (!streamed) {
        if (!staging_.PushCopy(upload_ptr, upload_bytes, 16, &stage_va)) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    const size_t pitch_row_bytes = static_cast<size_t>(bw) * fi.bpb;
    const size_t pitch_stride = (pitch_bytes >= pitch_row_bytes) ? pitch_bytes : pitch_row_bytes;
    tex.guest_bytes = (streamed || (is_3d && block_linear)) ? uploaded_guest_src_bytes :
                      (block_linear && !is_3d && src_layer_stride > 0)
                          ? (src_layer_stride * eff_layers)
                          : (!block_linear ? (static_cast<size_t>(eff_layers) * bh * pitch_stride) : linear_bytes);
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.created_frame = cur_frame_;
    const bool pitch_r8_contig = (src_contig_bytes == 0u || src_contig_bytes >= tex.guest_bytes);
    const bool want_pitch_r8_shadow =
        !streamed && !block_linear && tic_format == 0x1Du && !is_3d && eff_layers == 1u &&
        pitch_r8_contig && total_dst_bytes > 0u && total_dst_bytes <= kMaxScratchBytes;
    if (!want_pitch_r8_shadow && !streamed && orig_guest_src != nullptr) {
        const size_t hbytes = (uploaded_guest_src_bytes > 0u)
                                  ? uploaded_guest_src_bytes
                                  : static_cast<size_t>(tex.guest_bytes);
        // Track dynamic uncompressed and block-compressed textures up to 32 MiB (including
        // streamed 2048x2048+ BC5/BC7/ASTC mip chains >= 5.34 MiB).
        const size_t max_hash_bytes = kMaxScratchBytes;
        if (hbytes > 0u && hbytes <= max_hash_bytes) {
            const bool is_static_bc_astc = block_linear && (fi.block_w > 1u || fi.block_h > 1u);
            if (src == scratch_astc_ || src_contig_bytes == 0u || src_contig_bytes >= hbytes) {
                StreamHash64 sh{};
                sh.Update(src, hbytes);
                tex.content_hash = sh.Final();
                tex.fast_probe_hash = is_static_bc_astc ? ComputeFastProbeHash64(src, hbytes) : 0ull;
                tex.hash_bytes = hbytes;
                tex.last_dirty_check_frame = cur_frame_;
                tex.has_content_hash = true;
                tex.is_static_compressed = is_static_bc_astc;
                tex.clean_dirty_streak = 0u;
            } else if (mapping.fastmem != nullptr && mapping.translate != nullptr) {
                static const uint8_t kZeroPage[4096]{};
                StreamHash64 sh{};
                size_t hdone = 0u;
                bool any_mapped = false;
                while (hdone < hbytes) {
                    uint64_t hc = 0ull;
                    const uint64_t cur_gva = gpu_va + hdone;
                    const uint64_t hcpu = mapping.translate(cur_gva, &hc, mapping.user);
                    if (hcpu < 0x100000ull || hcpu >= 0x4000000000ull || hc == 0ull) {
                        const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
                        const size_t ztake = (hbytes - hdone < page_rem) ? (hbytes - hdone) : page_rem;
                        sh.Update(kZeroPage, ztake);
                        hdone += ztake;
                        continue;
                    }
                    any_mapped = true;
                    const size_t take = (hbytes - hdone < hc) ? (hbytes - hdone) : static_cast<size_t>(hc);
                    sh.Update(mapping.fastmem + hcpu, take);
                    hdone += take;
                }
                if (any_mapped) {
                    tex.content_hash = sh.Final();
                    tex.fast_probe_hash = 0ull;
                    tex.hash_bytes = hbytes;
                    tex.last_dirty_check_frame = cur_frame_;
                    tex.has_content_hash = true;
                    tex.is_static_compressed = is_static_bc_astc;
                    tex.clean_dirty_streak = 0u;
                }
            }
        }
    }
    const bool is_1x1_seed_fmt =
        (width == 1u && height == 1u && (tic_format == 0x01u || tic_format == 0x0Fu));
    const bool want_in_place_linear =
        !streamed && !block_linear && !want_pitch_r8_shadow && !is_3d && !is_cube && !is_cube_array &&
        eff_layers == 1u && upload_levels == 1u && first_upload_mip == 0u && !subchain &&
        !fi.is_astc && !use_gpu_astc && fi.block_w == 1u && fi.block_h == 1u &&
        !is_1x1_seed_fmt && orig_guest_src != nullptr && upload_ptr == linear_tmp &&
        total_dst_bytes > 0u && total_dst_bytes <= (256u * 1024u) && tex.has_content_hash;
    if (want_in_place_linear) {
        tex.in_place_linear = true;
        tex.pitch_row_bytes = static_cast<uint32_t>(pitch_row_bytes);
        tex.pitch_bytes = static_cast<uint32_t>(pitch_stride);
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = (is_cube || is_cube_array) ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u;
    ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : ((is_1d || is_1d_array) ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D);
    ici.format = upload_vk_fmt;
    ici.extent = {subchain ? mips[first_upload_mip].width : width,
                  subchain ? mips[first_upload_mip].height : height, eff_depth};
    ici.mipLevels = upload_levels;
    ici.arrayLayers = eff_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
    if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
        // Reap all GPU-safe retired allocations and release empty slabs before evicting live textures!
        if (!retired_.empty()) {
            size_t rw = 0;
            for (size_t ri = 0; ri < retired_.size(); ++ri) {
                const auto& r = retired_[ri];
                if (r.retire_frame + 4u <= cur_frame_) {
                    if (r.view2) { ctx_->DestroyImageView(ctx_->device, r.view2, nullptr); ++view_destroy_epoch_; }
                    if (r.view) { ctx_->DestroyImageView(ctx_->device, r.view, nullptr); ++view_destroy_epoch_; }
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
        }
        ReleaseEmptySlabs(false);
        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
            // A reserve rejection is not a driver OOM. Respect the paced eviction
            // policy instead of draining the device again on every frame.
            if (dm_reserve_hit_frame_ != cur_frame_ && oom_wait_idle_frame_ != cur_frame_) {
                oom_wait_idle_frame_ = cur_frame_;
                EvictStale(120u);
                if (!retired_.empty()) {
                    ctx_->LockQueue();
                    ctx_->WaitDevice();
                    ctx_->UnlockQueue();
                    ReapAllRetired();
                    ReleaseEmptySlabs(false);
                }
            }
            if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
                ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
                return image_failure();
            }
        }
    }
    tex.last_frame = cur_frame_;

    auto map_swiz = [](uint32_t s) -> VkComponentSwizzle {
        switch (s & 7u) {
        case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
        case 2u: return VK_COMPONENT_SWIZZLE_R;
        case 3u: return VK_COMPONENT_SWIZZLE_G;
        case 4u: return VK_COMPONENT_SWIZZLE_B;
        case 5u: return VK_COMPONENT_SWIZZLE_A;
        case 6u:
        case 7u: return VK_COMPONENT_SWIZZLE_ONE;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
        }
    };
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                          : (is_cube_array ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                                           : (is_cube ? VK_IMAGE_VIEW_TYPE_CUBE
                                                      : (is_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                     : (is_1d_array ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                                                                    : (is_1d ? VK_IMAGE_VIEW_TYPE_1D
                                                                                             : VK_IMAGE_VIEW_TYPE_2D)))));
    ivci.format = upload_vk_fmt;
    if (swizzle_bits != 0) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip - first_upload_mip, max_v_mip - base_mip + 1u, 0, eff_layers};
    if (!BindUploadedImage(tex, ivci)) return image_failure();

    if (want_pitch_r8_shadow) {
        const bool use_mmap = (total_dst_bytes >= 256u * 1024u);
        void* mp = use_mmap
                       ? mmap(nullptr, total_dst_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
                       : std::malloc(total_dst_bytes);
        if (mp != nullptr && (!use_mmap || mp != MAP_FAILED)) {
            std::memcpy(mp, linear_tmp, total_dst_bytes);
            tex.track_cpu_dirty = true;
            tex.shadow_is_mmap = use_mmap;
            tex.pitch_bytes = (pitch_bytes >= width) ? pitch_bytes : width;
            tex.last_dirty_check_frame = cur_frame_;
            tex.cpu_shadow_ptr = static_cast<uint8_t*>(mp);
            tex.cpu_shadow_bytes = total_dst_bytes;
        }
    }

    if (stream_linear || stream_bl_2d) {
        constexpr uint32_t kStripe = 64u;
        const size_t row_bytes = stream_bl_2d ? (static_cast<size_t>(bw) * fi.bpb) : pitch_row_bytes;
        const size_t stride = pitch_stride;
        const uint32_t bl_bh = (stream_bl_2d && mips[0].bh_gobs > 0u) ? mips[0].bh_gobs : 1u;
        const uint32_t bl_gx = (stream_bl_2d && mips[0].gobs_x > 0u)
                                   ? mips[0].gobs_x
                                   : static_cast<uint32_t>((row_bytes + 63u) / 64u);
        const size_t bl_band_src = static_cast<size_t>(bl_gx) * bl_bh * 512u;
        uint32_t band_rows = stream_bl_2d ? (8u * bl_bh) : kStripe;
        if (!stream_bl_2d && static_cast<size_t>(band_rows) * row_bytes > kBaseScratchBytes) {
            band_rows = static_cast<uint32_t>(std::max<size_t>(1u, kBaseScratchBytes / std::max<size_t>(1u, row_bytes)));
        }
        if (!EnsureScratchLinear(static_cast<size_t>(band_rows) * row_bytes)) {
            return cache_fallback("band_32m");
        }
        const bool can_span_stripe_hash =
            (!pitch_r8_contig && mapping.translate != nullptr && mapping.fastmem != nullptr);
        const bool want_stripe_hash =
            (!stream_bl_2d && (tic_format == 0x1Du || tic_format == 0x1Bu || tic_format == 0x08u) &&
             fi.block_w == 1u && fi.block_h == 1u && fi.bpb >= 1u && fi.bpb <= 4u &&
             eff_layers == 1u && (pitch_r8_contig || can_span_stripe_hash) &&
             band_rows == kStripe && stride >= row_bytes);
        const uint32_t num_stripes = (height + kStripe - 1u) / kStripe;
        uint64_t* stripe_hashes = want_stripe_hash
            ? static_cast<uint64_t*>(std::malloc(static_cast<size_t>(num_stripes) * sizeof(uint64_t)))
            : nullptr;

        auto read_span = [&](uint64_t off, size_t len, uint8_t* out_p) {
            if (mapping.translate != nullptr && mapping.fastmem != nullptr) {
                size_t done = 0;
                while (done < len) {
                    uint64_t contig = 0;
                    const uint64_t gva = gpu_va + off + done;
                    const uint64_t cpu = mapping.translate(gva, &contig, mapping.user);
                    const size_t rem = len - done;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                        if (mapping.capture != nullptr) mapping.capture->Observe(cpu, static_cast<uint32_t>(take));
                        const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                            mapping.fastmem + cpu, take, out_p + done, take, pfor_fn_, pfor_ctx_);
                        if (rp != out_p + done) std::memcpy(out_p + done, rp, take);
                        done += take;
                    } else {
                        size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                        if (step > rem) step = rem;
                        std::memset(out_p + done, 0, step);
                        done += step;
                    }
                }
            } else if (orig_guest_src != nullptr) {
                if (src_contig_bytes > 0u && off >= src_contig_bytes) {
                    std::memset(out_p, 0, len);
                } else {
                    const size_t avail = (src_contig_bytes > 0u && off + len > src_contig_bytes)
                                             ? (src_contig_bytes - off) : len;
                    const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                        orig_guest_src + off, avail, out_p, avail, pfor_fn_, pfor_ctx_);
                    if (rp != out_p) std::memcpy(out_p, rp, avail);
                    if (avail < len) std::memset(out_p + avail, 0, len - avail);
                }
            } else {
                std::memset(out_p, 0, len);
            }
        };
        auto read_guest_band = [&](uint64_t base_off, uint32_t rows, uint8_t* dst_packed) {
            if (stream_bl_2d) {
                if (EnsureScratchAstc(bl_band_src) && static_cast<size_t>(rows) * row_bytes <= scratch_linear_cap_) {
                    read_span(base_off, bl_band_src, scratch_astc_);
                    DeswizzleBlockLinearAligned(dst_packed, scratch_astc_, bw, rows, fi.bpb, bl_bh, bl_gx, maxwell_gob);
                } else {
                    std::memset(dst_packed, 0, static_cast<size_t>(rows) * row_bytes);
                }
                return;
            }
            const size_t band_src_bytes = static_cast<size_t>(rows) * stride;
            if (stride == row_bytes) {
                read_span(base_off, band_src_bytes, dst_packed);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    read_span(base_off + static_cast<size_t>(r) * stride, row_bytes,
                              dst_packed + static_cast<size_t>(r) * row_bytes);
                }
            }
        };

        VkImageMemoryBarrier b_dst{};
        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_dst.image = tex.image;
        b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
        const bool is_uncompressed = (fi.block_w == 1u && fi.block_h == 1u);
        if (is_uncompressed && ctx_->CmdClearColorImage != nullptr) {
            VkClearColorValue zc{};
            VkImageSubresourceRange zr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
            ctx_->CmdClearColorImage(cb, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1, &zr);
        }

        const uint32_t row_count = stream_bl_2d ? bh : height;
        std::vector<VkBufferImageCopy> stage_copies;
        std::vector<VkBufferImageCopy> trans_copies;
        std::unique_ptr<DeviceBumpBuffer> trans_buf;
        size_t nz_bytes = 0;
        for (uint32_t l = 0; l < eff_layers; ++l) {
            for (uint32_t y = 0; y < row_count; y += band_rows) {
                const uint32_t rows = (y + band_rows <= row_count) ? band_rows : (row_count - y);
                const size_t band_bytes = static_cast<size_t>(rows) * row_bytes;
                const uint64_t band_off = stream_bl_2d
                    ? (static_cast<uint64_t>(l) * src_layer_stride +
                       static_cast<uint64_t>(y / band_rows) * bl_band_src)
                    : (static_cast<uint64_t>(l) * src_layer_stride +
                       static_cast<uint64_t>(y) * stride);
                read_guest_band(band_off, rows, scratch_linear_);
                if (stripe_hashes != nullptr) {
                    StreamHash64 sh{};
                    sh.Update(scratch_linear_, band_bytes);
                    stripe_hashes[y / kStripe] = sh.Final();
                }
                if (is_uncompressed && !BufferHasNonZero(scratch_linear_, band_bytes)) continue;
                nz_bytes += band_bytes;
                const uint32_t px_y = y * fi.block_h;
                const uint32_t px_h = std::min(rows * fi.block_h, height - px_y);
                uint64_t bva = 0;
                if (!trans_buf && staging_.PushCopy(scratch_linear_, band_bytes, 16, &bva)) {
                    VkBufferImageCopy b2i{};
                    b2i.bufferOffset = bva - staging_.GpuBase();
                    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1u};
                    b2i.imageOffset = {0, static_cast<int32_t>(px_y), 0};
                    b2i.imageExtent = {width, px_h, 1u};
                    stage_copies.push_back(b2i);
                } else {
                    if (!trans_buf) {
                        const size_t rem_layers_bytes = static_cast<size_t>(eff_layers - l) * slice_bytes -
                                                        static_cast<size_t>(y) * row_bytes;
                        const size_t cap = std::max(band_bytes, rem_layers_bytes) + 4096u;
                        trans_buf = std::make_unique<DeviceBumpBuffer>();
                        if (!trans_buf->Init(ctx_, cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
                            trans_buf.reset();
                            break;
                        }
                    }
                    if (trans_buf->PushCopy(scratch_linear_, band_bytes, 16, &bva)) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = bva - trans_buf->GpuBase();
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1u};
                        b2i.imageOffset = {0, static_cast<int32_t>(px_y), 0};
                        b2i.imageExtent = {width, px_h, 1u};
                        trans_copies.push_back(b2i);
                    }
                }
            }
        }
        if (!stage_copies.empty() || !trans_copies.empty()) {
            VkImageMemoryBarrier b_w2w{};
            b_w2w.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_w2w.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_w2w.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_w2w.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_w2w.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_w2w.image = tex.image;
            b_w2w.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_w2w);
            if (!stage_copies.empty()) {
                staging_.FlushWritten();
                ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(stage_copies.size()), stage_copies.data());
            }
            if (!trans_copies.empty() && trans_buf) {
                trans_buf->FlushWritten();
                ctx_->CmdCopyBufferToImage(cb, trans_buf->Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(trans_copies.size()), trans_copies.data());
                retired_staging_.push_back({std::move(trans_buf), cur_frame_});
            }
        }
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
        if (stripe_hashes != nullptr) {
            tex.track_cpu_dirty = true;
            tex.shadow_is_mmap = false;
            tex.shadow_is_stripe_hash = true;
            tex.pitch_non_contig = !pitch_r8_contig;
            tex.pitch_bytes = static_cast<uint32_t>(stride);
            tex.pitch_row_bytes = static_cast<uint32_t>(row_bytes);
            tex.last_dirty_check_frame = cur_frame_;
            tex.cpu_shadow_ptr = reinterpret_cast<uint8_t*>(stripe_hashes);
            tex.cpu_shadow_bytes = static_cast<size_t>(num_stripes) * sizeof(uint64_t);
        }
        const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
        ++frame_uploads_;
        NoteFrameUpload(gpu_va, width, height, eff_layers, 1u, tic_format, 0u);
        platform::Log("tex_cache: streamed linear gpu=0x%llx %ux%ux%u fmt=0x%02x pitch=%zu total=%.1fMiB nz=%.1fMiB bands=%zu+%zu track=%u",
                      static_cast<unsigned long long>(gpu_va), width, height, eff_layers, tic_format, stride,
                      static_cast<double>(total_dst_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(nz_bytes) / (1024.0 * 1024.0),
                      stage_copies.size(), trans_copies.size(), tex.track_cpu_dirty ? 1u : 0u);
        return inserted;
    }

    if (streamed) {
        auto discard = [&]() {
            if (tex.view != VK_NULL_HANDLE) {
                ctx_->DestroyImageView(ctx_->device, tex.view, nullptr);
                ++view_destroy_epoch_;
            }
            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
            ReturnImageMem(tex.memory, tex.mem_offset, tex.slab_id, tex.alloc_bytes, tex.mem_type);
            vram_bytes_ -= tex.alloc_bytes;
        };
        void* mapped = nullptr;
        if (!staging_.Allocate(upload_bytes, 16, &mapped, &stage_va) || !mapped) {
            discard();
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        const VolumeSource source{mapping, gpu_va, src, src_contig_bytes, pfor_fn_, pfor_ctx_};
        for (uint32_t m = 0; m < mip_levels; ++m) {
            auto* dst = static_cast<uint8_t*>(mapped) + mip_dst_off[m];
            bool ok = true;
            if (stream_volume) {
                ok = EnsureScratchLinear(kBaseScratchBytes) &&
                     source.Stage(dst, mips[m], fi.bpb, maxwell_gob, scratch_linear_, scratch_linear_cap_);
            } else {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                for (uint32_t l = 0; l < eff_layers && ok; ++l) {
                    ok = EnsureScratchLinear(kBaseScratchBytes) &&
                         tiles.Stage(source, l * src_layer_stride, pitch_stride, dst + l * mip_dst_slice[m],
                                     maxwell_gob, scratch_linear_, scratch_linear_cap_);
                }
            }
            if (!ok) {
                staging_.ResetRange(stage_va - staging_.GpuBase(), staging_.Limit());
                discard();
                return image_failure();
            }
        }
        staging_.FlushWritten();
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, upload_levels, 0, eff_layers};
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    if (use_gpu_astc) {
        for (uint32_t m = 0; m < mip_levels; ++m) {
            if (stream_astc) {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                for (uint32_t l = 0; l < eff_layers; ++l) {
                    const uint64_t va = stage_va + mip_dst_off[m] + l * mip_dst_slice[m];
                    tiles.Visit([&](const AstcTiles::Tile& t) {
                        QueueAstcMipLayers(cb, va + t.offset, size_t(t.cols) * t.rows * 16,
                                           fi.block_w, fi.block_h, t.width, t.height, t.cols, t.rows,
                                           tex.image, m, l, 1u, astc_as_bc3, srgb, target.wide,
                                           {static_cast<int32_t>(t.x), static_cast<int32_t>(t.y), 0});
                        return true;
                    });
                }
                continue;
            }
            QueueAstcMipLayers(cb, stage_va + mip_dst_off[m], mip_dst_slice[m],
                               fi.block_w, fi.block_h,
                               mips[m].width, mips[m].height,
                               mips[m].blocks_w, mips[m].blocks_h,
                               tex.image, m, 0u, eff_layers, astc_as_bc3, srgb, target.wide);
        }
        astc_pending_finalize_.push_back({tex.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_levels, 0u, eff_layers});
    } else if (mip_levels > 1u && block_linear) {
        VkBufferImageCopy copies[16]{};
        for (uint32_t m = 0; m < upload_levels; ++m) {
            const auto& mip = mips[first_upload_mip + m];
            copies[m].bufferOffset = stage_off + mip_dst_off[first_upload_mip + m];
            copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, eff_layers};
            copies[m].imageExtent = {mip.width, mip.height, mip.depth};
        }
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   upload_levels, copies);
    } else {
        VkBufferImageCopy b2i{};
        b2i.bufferOffset = stage_off;
        b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, eff_layers};
        b2i.imageExtent = {width, height, eff_depth};
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
    }

    if (!use_gpu_astc) {
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, upload_levels, 0, eff_layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
    }

    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    const bool active_reupload = (inserted != nullptr && inserted->reuse_age > 0u);
    if (!tex.track_cpu_dirty && uploaded_guest_src_bytes >= 48u * 1024u) {
        if (orig_guest_src != nullptr &&
            (src_contig_bytes == 0u || uploaded_guest_src_bytes <= src_contig_bytes)) {
            if (active_reupload) {
                if (mapping.fastmem != nullptr && orig_guest_src >= mapping.fastmem) {
                    const uint64_t cva = static_cast<uint64_t>(orig_guest_src - mapping.fastmem);
                    if (cva < 0x4000000000ull) platform::MarkGuestGpuActiveRange(cva, uploaded_guest_src_bytes);
                }
            } else {
                platform::HintGuestRangeCold(orig_guest_src, uploaded_guest_src_bytes);
            }
        } else if (mapping.translate != nullptr && mapping.fastmem != nullptr) {
            size_t done = 0u;
            while (done < uploaded_guest_src_bytes) {
                uint64_t contig = 0ull;
                const uint64_t gva = gpu_va + done;
                const uint64_t cpu = mapping.translate(gva, &contig, mapping.user);
                const size_t rem = uploaded_guest_src_bytes - done;
                if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                    const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                    if (take >= 48u * 1024u) {
                        if (active_reupload) {
                            platform::MarkGuestGpuActiveRange(cpu, take);
                        } else {
                            platform::HintGuestRangeCold(mapping.fastmem + cpu, take);
                        }
                    }
                    done += take;
                } else {
                    size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                    if (step > rem) step = rem;
                    done += step;
                }
            }
        }
    }
    ++frame_uploads_;
    NoteFrameUpload(gpu_va, width, height, eff_layers, mip_levels, tic_format,
                    static_cast<uint8_t>((use_gpu_astc ? 1u : 0u) | (astc_as_bc3 ? 2u : 0u)));
    const uint64_t px = static_cast<uint64_t>(width) * height * eff_layers;
    if (px >= frame_max_pixels_) {
        frame_max_pixels_ = px;
        frame_max_w_ = width;
        frame_max_h_ = height;
        frame_max_fmt_ = tic_format;
    }
    static uint32_t s_up_log_seq = 0u;
    ++s_up_log_seq;
    if (s_up_log_seq <= 16u || (s_up_log_seq % 256u) == 0u) {
        platform::Log("tex_cache: uploaded #%u (active=%zu) gpu=0x%llx %ux%u tic_fmt=0x%02x bl=%u bh=%u bc3=%u vram=%zuMiB",
                      s_up_log_seq, entries_.size(), static_cast<unsigned long long>(gpu_va),
                      width, height, tic_format, block_linear ? 1u : 0u, block_height_gobs,
                      astc_as_bc3 ? 1u : 0u, vram_bytes_ / (1024u * 1024u));
    }
    return inserted;
}

} // namespace mariachii::gpu
