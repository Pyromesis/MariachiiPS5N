// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/texture_format_internal.h"
#include "gpu/texture_codec.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/astc_tiles.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/memory.h>
#include <immintrin.h>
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

bool TextureCache::IsAstcTicFormat(uint32_t tic_format) {
    return (tic_format >= 0x40u && tic_format <= 0x46u) ||
           (tic_format >= 0x50u && tic_format <= 0x57u);
}

bool TextureCache::EstimateVolumeBytes(uint32_t width, uint32_t height, uint32_t depth,
                                       uint32_t tic_format, uint32_t comp_type, bool srgb,
                                       uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                       uint32_t tile_width_spacing, uint32_t max_mip_level,
                                       uint64_t* out_linear_bytes, uint64_t* out_src_bytes) {
    if (width == 0u || height == 0u || depth < 2u) return false;
    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED || fi.is_astc) return false;
    const uint32_t bw = (width + fi.block_w - 1u) / fi.block_w;
    const uint32_t bh = (height + fi.block_h - 1u) / fi.block_h;
    const uint64_t lin = static_cast<uint64_t>(bw) * bh * depth * fi.bpb;
    uint32_t max_dim_mips = 1u;
    for (uint32_t md = std::max({width, height, depth}); md > 1u && max_dim_mips < 16u; md >>= 1) {
        ++max_dim_mips;
    }
    const uint32_t num_mips = std::min(max_mip_level + 1u, max_dim_mips);
    TegraMipLevelInfo mips[16]{};
    size_t stride = 0u;
    ComputeTegraMipLayout(width, height, depth, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs > 0u ? block_height_gobs : 1u,
                          block_depth_gobs > 0u ? block_depth_gobs : 1u,
                          tile_width_spacing, num_mips, true, mips, &stride);
    const uint64_t src_bytes = mips[num_mips - 1u].src_offset + mips[num_mips - 1u].src_bytes;
    if (out_linear_bytes) *out_linear_bytes = lin;
    if (out_src_bytes) *out_src_bytes = src_bytes;
    return src_bytes > 0ull;
}

bool TextureCache::ProbeGuestRangeMapped(uint64_t base_va, uint64_t bytes,
                                         TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0ull) return false;
    uint64_t off = 0ull;
    while (off < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cur_va = base_va + off;
        const uint64_t cpu = translate_span(cur_va, &contig, user);
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
            return true;
        }
        uint64_t step = (contig > 0ull && cpu < 0x100000ull)
                            ? contig
                            : (65536ull - (cur_va & 65535ull));
        if (step == 0ull) step = 65536ull;
        if (step >= bytes - off) break;
        off += step;
    }
    return false;
}

bool TextureCache::ProbeGuestRangeHasHole(uint64_t base_va, uint64_t bytes, uint64_t first_contig,
                                          TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0ull) return false;
    if (first_contig >= bytes) return false;
    uint64_t off = first_contig;
    while (off < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cpu = translate_span(base_va + off, &contig, user);
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            return true;
        }
        if (contig >= bytes - off) return false;
        off += contig;
    }
    return false;
}

namespace {
bool UntileVolumeSubBox(uint8_t* dst, const TegraMipLevelInfo& level,
                        uint64_t gpu_va, const TextureMapping& mapping,
                        uint32_t ox, uint32_t oy, uint32_t oz,
                        uint32_t ew, uint32_t eh, uint32_t ed,
                        uint32_t block_w, uint32_t block_h, uint32_t bpb, bool maxwell_gob,
                        uint8_t* scratch, size_t scratch_cap) {
    const uint32_t bx0 = ox / block_w;
    const uint32_t by0 = oy / block_h;
    const uint32_t bz0 = oz;
    const uint32_t sub_bw = (ew + block_w - 1u) / block_w;
    const uint32_t sub_bh = (eh + block_h - 1u) / block_h;
    const uint32_t sub_d = ed;
    if (sub_bw == 0u || sub_bh == 0u || sub_d == 0u) return true;

    const uint32_t x_byte0 = bx0 * bpb;
    const uint32_t x_byte1 = (bx0 + sub_bw) * bpb;
    const uint32_t gx0 = x_byte0 / 64u;
    const uint32_t gx1 = std::min(level.gobs_x, (x_byte1 + 63u) / 64u);
    const uint32_t rows_per_blk = level.bh_gobs * 8u;
    const uint32_t tiles_y = (level.blocks_h + rows_per_blk - 1u) / rows_per_blk;
    const uint32_t blk_y0 = by0 / rows_per_blk;
    const uint32_t blk_y1 = (by0 + sub_bh + rows_per_blk - 1u) / rows_per_blk;
    const uint32_t blk_z0 = bz0 / level.bd_gobs;
    const uint32_t blk_z1 = (bz0 + sub_d + level.bd_gobs - 1u) / level.bd_gobs;
    const size_t gob_block_bytes = static_cast<size_t>(level.bh_gobs) * level.bd_gobs * 512u;
    const uint32_t run_gobs = (gx1 > gx0) ? (gx1 - gx0) : 0u;
    const size_t run_bytes = static_cast<size_t>(run_gobs) * gob_block_bytes;
    if (run_bytes == 0u || run_bytes > scratch_cap || !dst || !scratch) return false;

    const VolumeSource source{mapping, gpu_va, nullptr, 0u, nullptr, nullptr};

    // Fast 1:1 path (exact match on PS5 RADV 64x64x16 BC6H / 128x64x16 BC1 with bh=2, bd=16):
    if ((x_byte0 & 63u) == 0u && (by0 % rows_per_blk) == 0u && (bz0 % level.bd_gobs) == 0u &&
        (blk_y1 - blk_y0) == 1u && (blk_z1 - blk_z0) == 1u) {
        const size_t run_off = level.src_offset +
                               (static_cast<size_t>(blk_z0) * tiles_y + blk_y0) * level.gobs_x * gob_block_bytes +
                               static_cast<size_t>(gx0) * gob_block_bytes;
        const uint8_t* raw = source.Read(run_off, run_bytes, scratch);
        if (!raw) return false;
        TegraMipLevelInfo sub_lvl{};
        sub_lvl.width = ew;
        sub_lvl.height = eh;
        sub_lvl.depth = ed;
        sub_lvl.blocks_w = sub_bw;
        sub_lvl.blocks_h = sub_bh;
        sub_lvl.bh_gobs = level.bh_gobs;
        sub_lvl.bd_gobs = level.bd_gobs;
        sub_lvl.gobs_x = run_gobs;
        DeswizzleVolumeTiles(dst, raw, sub_lvl, bpb, 0u, run_gobs, maxwell_gob);
        return true;
    }

    // General exact path for arbitrary Vulkan 3D tile granularity / Tegra bh,bd combinations:
    const uint32_t dst_pitch = sub_bw * bpb;
    const size_t dst_slice = static_cast<size_t>(dst_pitch) * sub_bh;
    auto intra_gob = [maxwell_gob](uint32_t x, uint32_t y) -> uint32_t {
        const uint32_t off = ((x & 32u) << 3) | ((y & 6u) << 5) | ((x & 16u) << 1) | ((y & 1u) << 4) | (x & 15u);
        if (maxwell_gob) return off;
        const uint32_t diff = ((off >> 5) ^ (off >> 6)) & 1u;
        return off ^ (diff << 5) ^ (diff << 6);
    };
    for (uint32_t bz = blk_z0; bz < blk_z1; ++bz) {
        const uint32_t z_blk_start = bz * level.bd_gobs;
        const uint32_t lz0 = (bz0 > z_blk_start) ? (bz0 - z_blk_start) : 0u;
        const uint32_t lz1 = std::min(level.bd_gobs, (bz0 + sub_d) - z_blk_start);
        for (uint32_t by = blk_y0; by < blk_y1; ++by) {
            const size_t run_off = level.src_offset +
                                   (static_cast<size_t>(bz) * tiles_y + by) * level.gobs_x * gob_block_bytes +
                                   static_cast<size_t>(gx0) * gob_block_bytes;
            const uint8_t* raw = source.Read(run_off, run_bytes, scratch);
            if (!raw) return false;
            for (uint32_t igx = 0u; igx < run_gobs; ++igx) {
                const uint32_t gob_x_byte0 = (gx0 + igx) * 64u;
                const uint32_t copy_x0 = std::max(gob_x_byte0, x_byte0);
                const uint32_t copy_x1 = std::min(gob_x_byte0 + 64u, x_byte1);
                if (copy_x0 >= copy_x1) continue;
                const uint8_t* tile_src = raw + static_cast<size_t>(igx) * gob_block_bytes;
                for (uint32_t lz = lz0; lz < lz1; ++lz) {
                    const uint32_t dst_z = (z_blk_start + lz) - bz0;
                    uint8_t* dst_z_ptr = dst + static_cast<size_t>(dst_z) * dst_slice;
                    for (uint32_t gy = 0u; gy < level.bh_gobs; ++gy) {
                        const uint32_t gob_y0 = by * rows_per_blk + gy * 8u;
                        const uint32_t copy_y0 = std::max(gob_y0, by0);
                        const uint32_t copy_y1 = std::min(gob_y0 + 8u, by0 + sub_bh);
                        if (copy_y0 >= copy_y1) continue;
                        const uint8_t* gob = tile_src + (static_cast<size_t>(lz) * level.bh_gobs + gy) * 512u;
                        for (uint32_t y = copy_y0; y < copy_y1; ++y) {
                            const uint32_t in_y = y - gob_y0;
                            uint8_t* dst_row = dst_z_ptr + static_cast<size_t>(y - by0) * dst_pitch;
                            uint32_t x = copy_x0;
                            while (x < copy_x1) {
                                const uint32_t in_x = x - gob_x_byte0;
                                const uint32_t chunk = std::min(16u - (in_x & 15u), copy_x1 - x);
                                std::memcpy(dst_row + (x - x_byte0), gob + intra_gob(in_x, in_y), chunk);
                                x += chunk;
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

void ZeroDeviceMemoryOnce(VkContext* ctx, VkDeviceMemory mem, uint64_t bytes, uint32_t mem_type) {
    if (!ctx || !ctx->device || mem == VK_NULL_HANDLE || bytes == 0ull) return;
    const VkMemoryPropertyFlags flags = ctx->mem_props.memoryTypes[mem_type].propertyFlags;
    if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
        void* p = nullptr;
        if (ctx->MapMemory(ctx->device, mem, 0, bytes, 0, &p) == VK_SUCCESS && p != nullptr) {
            std::memset(p, 0, static_cast<size_t>(bytes));
            if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u && ctx->FlushMappedMemoryRanges != nullptr) {
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0, VK_WHOLE_SIZE};
                ctx->FlushMappedMemoryRanges(ctx->device, 1u, &mr);
            }
#ifndef MARIACHII_HOST_BUILD
            auto* b = static_cast<uint8_t*>(p);
            for (size_t off = 0u; off < bytes; off += 64u) _mm_clflushopt(b + off);
            _mm_mfence();
#endif
            ctx->UnmapMemory(ctx->device, mem);
        }
        return;
    }
    // Discrete GPU DEVICE_LOCAL memory: zero once via temporary TRANSFER_DST VkBuffer + vkCmdFillBuffer,
    // wait for completion, and destroy the temporary buffer before binding any sparse image.
    if (!ctx->CreateBuffer || !ctx->DestroyBuffer || !ctx->GetBufferMemoryRequirements ||
        !ctx->BindBufferMemory || !ctx->CreateCommandPool || !ctx->DestroyCommandPool ||
        !ctx->AllocateCommandBuffers || !ctx->BeginCommandBuffer || !ctx->EndCommandBuffer ||
        !ctx->CmdFillBuffer || !ctx->CreateFence || !ctx->DestroyFence || !ctx->QueueSubmit) {
        return;
    }
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer zbuf = VK_NULL_HANDLE;
    if (ctx->CreateBuffer(ctx->device, &bci, nullptr, &zbuf) != VK_SUCCESS) return;
    VkMemoryRequirements breq{};
    ctx->GetBufferMemoryRequirements(ctx->device, zbuf, &breq);
    if (breq.size > bytes || (breq.memoryTypeBits & (1u << mem_type)) == 0u ||
        ctx->BindBufferMemory(ctx->device, zbuf, mem, 0) != VK_SUCCESS) {
        ctx->DestroyBuffer(ctx->device, zbuf, nullptr);
        return;
    }
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = ctx->graphics_queue_family;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (ctx->CreateCommandPool(ctx->device, &cpci, nullptr, &cpool) == VK_SUCCESS &&
        ctx->CreateFence(ctx->device, &fci, nullptr, &fence) == VK_SUCCESS) {
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (ctx->AllocateCommandBuffers(ctx->device, &cbai, &cmd) == VK_SUCCESS) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (ctx->BeginCommandBuffer(cmd, &bi) == VK_SUCCESS) {
                ctx->CmdFillBuffer(cmd, zbuf, 0, bytes, 0u);
                if (ctx->EndCommandBuffer(cmd) == VK_SUCCESS) {
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1u;
                    si.pCommandBuffers = &cmd;
                    ctx->LockQueue();
                    const VkResult sr = ctx->QueueSubmit(ctx->graphics_queue, 1u, &si, fence);
                    ctx->UnlockQueue();
                    if (sr == VK_SUCCESS) {
                        ctx->WaitFence(fence);
                    }
                }
            }
        }
    }
    if (fence != VK_NULL_HANDLE) ctx->DestroyFence(ctx->device, fence, nullptr);
    if (cpool != VK_NULL_HANDLE) ctx->DestroyCommandPool(ctx->device, cpool, nullptr);
    ctx->DestroyBuffer(ctx->device, zbuf, nullptr);
}
} // namespace

VkDeviceMemory TextureCache::EnsureSparseVolZeroMem(uint32_t mem_type, uint64_t tile_bytes) {
    if (!ctx_ || !ctx_->device || mem_type == UINT32_MAX) return VK_NULL_HANDLE;
    const uint64_t need = (tile_bytes > 65536ull) ? tile_bytes : 65536ull;
    for (const auto& z : sparse_vol_zero_mems_) {
        if (z.memory != VK_NULL_HANDLE && z.mem_type == mem_type && z.bytes >= need) {
            return z.memory;
        }
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, need, mem_type};
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &mem) != VK_SUCCESS || mem == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    ZeroDeviceMemoryOnce(ctx_, mem, need, mem_type);
    sparse_vol_zero_mems_.push_back({mem, need, mem_type});
    vram_bytes_ += need;
    sparse_vram_bytes_ += need;
    SyncMemoryAccount();
    return mem;
}

void TextureCache::MarkSparseVolumeRangeDirty(SparseVolumeState& sv, uint64_t r0, uint64_t r1) {
    if (sv.image == VK_NULL_HANDLE || sv.total_src_bytes == 0ull || r1 <= r0) return;
    const uint64_t sv_end = sv.gpu_va + sv.total_src_bytes;
    if (r1 <= sv.gpu_va || r0 >= sv_end) return;
    bool marked_any = false;
    for (uint32_t m = 0u; m < sv.mip_levels; ++m) {
        const auto& lvl = sv.mips[m];
        const uint64_t mip_start = sv.gpu_va + lvl.src_offset;
        const uint64_t mip_end = mip_start + lvl.src_bytes;
        if (r1 <= mip_start || r0 >= mip_end) continue;
        if (m >= sv.tail_lod) {
            sv.tail_dirty = 1u;
            marked_any = true;
            continue;
        }
        const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
        const uint32_t rows_per_blk = lvl.bh_gobs * 8u;
        const uint32_t tiles_y = (lvl.blocks_h + rows_per_blk - 1u) / rows_per_blk;
        if (gob_block_bytes == 0u || lvl.gobs_x == 0u || tiles_y == 0u) continue;
        const uint64_t lo = (r0 > mip_start) ? (r0 - mip_start) : 0ull;
        const uint64_t hi = ((r1 < mip_end) ? r1 : mip_end) - mip_start;
        const uint64_t idx0 = lo / gob_block_bytes;
        const uint64_t idx1 = (hi > 0ull ? (hi - 1ull) : 0ull) / gob_block_bytes;
        const uint64_t slice_gobs = static_cast<uint64_t>(lvl.gobs_x) * tiles_y;
        const uint32_t bz0 = static_cast<uint32_t>(idx0 / slice_gobs);
        const uint32_t bz1 = static_cast<uint32_t>(idx1 / slice_gobs);
        uint32_t by0 = 0u, by1 = tiles_y - 1u;
        uint32_t gx0 = 0u, gx1 = lvl.gobs_x - 1u;
        if (bz0 == bz1) {
            const uint64_t rem0 = idx0 % slice_gobs;
            const uint64_t rem1 = idx1 % slice_gobs;
            by0 = static_cast<uint32_t>(rem0 / lvl.gobs_x);
            by1 = static_cast<uint32_t>(rem1 / lvl.gobs_x);
            if (by0 == by1) {
                gx0 = static_cast<uint32_t>(rem0 % lvl.gobs_x);
                gx1 = static_cast<uint32_t>(rem1 % lvl.gobs_x);
            }
        }
        const uint32_t tex_x0 = (gx0 * 64u / sv.bpb) * sv.block_w;
        const uint32_t tex_x1 = std::min(lvl.width, (((gx1 + 1u) * 64u + sv.bpb - 1u) / sv.bpb) * sv.block_w);
        const uint32_t tex_y0 = by0 * rows_per_blk * sv.block_h;
        const uint32_t tex_y1 = std::min(lvl.height, (by1 + 1u) * rows_per_blk * sv.block_h);
        const uint32_t tex_z0 = bz0 * lvl.bd_gobs;
        const uint32_t tex_z1 = std::min(lvl.depth, (bz1 + 1u) * lvl.bd_gobs);
        if (tex_x0 >= lvl.width || tex_y0 >= lvl.height || tex_z0 >= lvl.depth ||
            tex_x1 == 0u || tex_y1 == 0u || tex_z1 == 0u) {
            continue;
        }
        const uint32_t tx0 = tex_x0 / sv.tile_w;
        const uint32_t tx1 = std::min(sv.mip_tx[m] - 1u, (tex_x1 - 1u) / sv.tile_w);
        const uint32_t ty0 = tex_y0 / sv.tile_h;
        const uint32_t ty1 = std::min(sv.mip_ty[m] - 1u, (tex_y1 - 1u) / sv.tile_h);
        const uint32_t tz0 = tex_z0 / sv.tile_d;
        const uint32_t tz1 = std::min(sv.mip_tz[m] - 1u, (tex_z1 - 1u) / sv.tile_d);
        const uint32_t base = sv.mip_tile_base[m];
        for (uint32_t tz = tz0; tz <= tz1; ++tz) {
            for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                    const uint32_t tidx = base + (tz * sv.mip_ty[m] + ty) * sv.mip_tx[m] + tx;
                    if (tidx < sv.tile_dirty.size()) {
                        sv.tile_dirty[tidx] = 1u;
                        marked_any = true;
                    }
                }
            }
        }
    }
    if (marked_any) {
        sv.needs_refresh = true;
        has_pending_sparse_ = true;
    }
}

void TextureCache::DestroySparseVolumeSlot(int32_t svidx, CachedTexture& e, uint64_t* out_freed) {
    if (!ctx_ || !ctx_->device || svidx < 0 || static_cast<size_t>(svidx) >= sparse_volumes_.size()) return;
    auto& sv = sparse_volumes_[static_cast<size_t>(svidx)];
    // Destroy views & image strictly before freeing sparse backing memory chunks.
    if (e.view_2d_array != VK_NULL_HANDLE) {
        ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
        e.view_2d_array = VK_NULL_HANDLE;
        ++view_destroy_epoch_;
    }
    if (e.view != VK_NULL_HANDLE) {
        ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        e.view = VK_NULL_HANDLE;
        ++view_destroy_epoch_;
    }
    if (e.image != VK_NULL_HANDLE) {
        ctx_->DestroyImage(ctx_->device, e.image, nullptr);
        e.image = VK_NULL_HANDLE;
    }
    for (auto& ch : sv.chunks) {
        if (ch.memory != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
            ch.memory = VK_NULL_HANDLE;
        }
    }
    sv.chunks.clear();
    if (sv.tail_mem != VK_NULL_HANDLE) {
        ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
        sv.tail_mem = VK_NULL_HANDLE;
    }
    if (sv.bind_fence != VK_NULL_HANDLE) {
        ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        sv.bind_fence = VK_NULL_HANDLE;
    }
    if (out_freed) *out_freed += sv.bound_bytes;
    if (vram_bytes_ >= sv.bound_bytes) vram_bytes_ -= sv.bound_bytes;
    else vram_bytes_ = 0;
    if (sparse_vram_bytes_ >= sv.bound_bytes) sparse_vram_bytes_ -= sv.bound_bytes;
    else sparse_vram_bytes_ = 0;
    sv = {};
    sv.last_scan_frame = UINT32_MAX;
    sv.needs_refresh = false;
}

void TextureCache::DestroySparseVolumes() {
    if (!ctx_ || !ctx_->device) {
        sparse_volumes_.clear();
        sparse_vol_zero_mems_.clear();
        return;
    }
    for (auto& sv : sparse_volumes_) {
        for (auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) {
                ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                ch.memory = VK_NULL_HANDLE;
            }
        }
        sv.chunks.clear();
        if (sv.tail_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
            sv.tail_mem = VK_NULL_HANDLE;
        }
        if (sv.bind_fence != VK_NULL_HANDLE) {
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            sv.bind_fence = VK_NULL_HANDLE;
        }
        if (vram_bytes_ >= sv.bound_bytes) vram_bytes_ -= sv.bound_bytes;
        else vram_bytes_ = 0;
    }
    sparse_volumes_.clear();
    for (auto& z : sparse_vol_zero_mems_) {
        if (z.memory != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, z.memory, nullptr);
            z.memory = VK_NULL_HANDLE;
        }
        if (vram_bytes_ >= z.bytes) vram_bytes_ -= z.bytes;
        else vram_bytes_ = 0;
    }
    sparse_vol_zero_mems_.clear();
    sparse_vram_bytes_ = 0;
}

TextureCache::SparseVolumeStats TextureCache::GetSparseVolumeStats(const CachedTexture* tex) const {
    SparseVolumeStats out{};
    auto accum = [&](const SparseVolumeState& sv) {
        if (sv.image == VK_NULL_HANDLE) return;
        ++out.volumes;
        out.total_tiles += sv.total_tiles;
        out.bound_tiles += sv.bound_tile_count;
        for (const auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) ++out.chunk_count;
        }
        out.bound_bytes += sv.bound_bytes;
        out.tile_w = sv.tile_w;
        out.tile_h = sv.tile_h;
        out.tile_d = sv.tile_d;
        out.tile_bytes = sv.tile_bytes;
    };
    if (tex != nullptr) {
        if (tex->sparse_vol_idx >= 0 && static_cast<size_t>(tex->sparse_vol_idx) < sparse_volumes_.size()) {
            accum(sparse_volumes_[static_cast<size_t>(tex->sparse_vol_idx)]);
        }
        return out;
    }
    for (const auto& sv : sparse_volumes_) accum(sv);
    return out;
}

void TextureCache::RefreshSparseVolume(VkCommandBuffer cb, int32_t svidx, const uint8_t* fastmem_base,
                                       TranslateSpanFn translate_span, void* translate_user,
                                       bool* out_staging_full, bool required, CaptureReads* capture) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || !fastmem_base || !translate_span) return;
    if (svidx < 0 || static_cast<size_t>(svidx) >= sparse_volumes_.size()) return;
    auto& sv = sparse_volumes_[static_cast<size_t>(svidx)];
    if (sv.image == VK_NULL_HANDLE || scratch_linear_ == nullptr || scratch_astc_ == nullptr) return;

    const bool periodic_scan = (sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_);
    if (!sv.needs_refresh && sv.tail_dirty == 0u && !periodic_scan) {
        bool any_dirty = false;
        for (uint8_t d : sv.tile_dirty) {
            if (d != 0u) { any_dirty = true; break; }
        }
        if (!any_dirty) return;
    }
    sv.last_scan_frame = cur_frame_;

    auto probe_tile = [&](uint32_t m, uint32_t tx, uint32_t ty, uint32_t tz) -> bool {
        const auto& lvl = sv.mips[m];
        const uint32_t ox = tx * sv.tile_w;
        const uint32_t oy = ty * sv.tile_h;
        const uint32_t oz = tz * sv.tile_d;
        const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
        const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
        const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
        const uint32_t bx0 = ox / sv.block_w;
        const uint32_t by0 = oy / sv.block_h;
        const uint32_t sub_bw = (ew + sv.block_w - 1u) / sv.block_w;
        const uint32_t sub_bh = (eh + sv.block_h - 1u) / sv.block_h;
        const uint32_t gx0 = (bx0 * sv.bpb) / 64u;
        const uint32_t gx1 = std::min(lvl.gobs_x, ((bx0 + sub_bw) * sv.bpb + 63u) / 64u);
        if (gx1 <= gx0) return false;
        const uint32_t rows_per_blk = lvl.bh_gobs * 8u;
        const uint32_t tiles_y = (lvl.blocks_h + rows_per_blk - 1u) / rows_per_blk;
        const uint32_t blk_y0 = by0 / rows_per_blk;
        const uint32_t blk_y1 = (by0 + sub_bh + rows_per_blk - 1u) / rows_per_blk;
        const uint32_t blk_z0 = oz / lvl.bd_gobs;
        const uint32_t blk_z1 = (oz + ed + lvl.bd_gobs - 1u) / lvl.bd_gobs;
        const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
        const uint64_t run_bytes = static_cast<uint64_t>(gx1 - gx0) * gob_block_bytes;
        for (uint32_t bz = blk_z0; bz < blk_z1; ++bz) {
            for (uint32_t by = blk_y0; by < blk_y1; ++by) {
                const uint64_t span_va =
                    sv.gpu_va + lvl.src_offset +
                    (static_cast<uint64_t>(bz) * tiles_y + by) * lvl.gobs_x * gob_block_bytes +
                    static_cast<uint64_t>(gx0) * gob_block_bytes;
                if (ProbeGuestRangeMapped(span_va, run_bytes, translate_span, translate_user)) {
                    return true;
                }
            }
        }
        return false;
    };

    struct TileRef {
        uint32_t tidx;
        uint32_t mip;
        uint32_t tx, ty, tz;
        uint32_t ox, oy, oz;
        uint32_t ew, eh, ed;
        size_t linear_bytes;
    };

    // 0. Reclaim any previously bound 3D tiles whose guest pages were subsequently unmapped,
    //    rebinding them back to shared zero_mem and freeing any chunks that drain to 0 used tiles.
    std::vector<TileRef> unbind_tiles;
    std::vector<TileRef> todo_tiles;
    const uint32_t max_batch_tiles = required ? 256u : 64u;
    bool more_remaining = false;
    size_t plan_stage = staging_.UsedBytes();

    for (uint32_t m = 0u; m < sv.tail_lod && m < sv.mip_levels; ++m) {
        const auto& lvl = sv.mips[m];
        const uint32_t base = sv.mip_tile_base[m];
        for (uint32_t tz = 0u; tz < sv.mip_tz[m]; ++tz) {
            const uint32_t oz = tz * sv.tile_d;
            const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
            for (uint32_t ty = 0u; ty < sv.mip_ty[m]; ++ty) {
                const uint32_t oy = ty * sv.tile_h;
                const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
                for (uint32_t tx = 0u; tx < sv.mip_tx[m]; ++tx) {
                    const uint32_t tidx = base + (tz * sv.mip_ty[m] + ty) * sv.mip_tx[m] + tx;
                    const bool is_bound = (sv.tile_chunk[tidx] >= 0);
                    const bool is_dirty = (sv.tile_dirty[tidx] != 0u);
                    if (is_bound && !is_dirty) continue;
                    if (!is_bound && !is_dirty && !periodic_scan) continue;
                    const uint32_t ox = tx * sv.tile_w;
                    const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
                    const bool mapped = probe_tile(m, tx, ty, tz);
                    if (!mapped) {
                        if (is_bound) {
                            unbind_tiles.push_back({tidx, m, tx, ty, tz, ox, oy, oz, ew, eh, ed, 0u});
                        } else {
                            sv.tile_dirty[tidx] = 0u;
                        }
                        continue;
                    }
                    const size_t sub_bw = (ew + sv.block_w - 1u) / sv.block_w;
                    const size_t sub_bh = (eh + sv.block_h - 1u) / sv.block_h;
                    const size_t tbytes = sub_bw * sub_bh * ed * sv.bpb;
                    const size_t talign = (tbytes + 15u) & ~size_t{15};
                    if (todo_tiles.size() >= max_batch_tiles) {
                        more_remaining = true;
                        continue;
                    }
                    if (plan_stage + talign + 4096u > staging_.Limit()) {
                        if (out_staging_full) *out_staging_full = true;
                        more_remaining = true;
                        continue;
                    }
                    todo_tiles.push_back({tidx, m, tx, ty, tz, ox, oy, oz, ew, eh, ed, tbytes});
                    plan_stage += talign;
                }
            }
        }
    }

    // Execute unmap rebinds first so reclaimed chunk slots can be reused immediately in Step 2!
    if (!unbind_tiles.empty() && sv.zero_mem != VK_NULL_HANDLE) {
        std::vector<VkSparseImageMemoryBind> ubinds;
        ubinds.reserve(unbind_tiles.size());
        for (const auto& t : unbind_tiles) {
            VkSparseImageMemoryBind sb{};
            sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u};
            sb.offset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
            sb.extent = {t.ew, t.eh, t.ed};
            sb.memory = sv.zero_mem;
            sb.memoryOffset = 0u;
            ubinds.push_back(sb);
        }
        VkSparseImageMemoryBindInfo uibi{sv.image, static_cast<uint32_t>(ubinds.size()), ubinds.data()};
        VkBindSparseInfo ubsi{};
        ubsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        ubsi.imageBindCount = 1u;
        ubsi.pImageBinds = &uibi;
        ctx_->LockQueue();
        if (ctx_->DeviceWaitIdle && sv.created_frame != cur_frame_) {
            ctx_->WaitDevice();
        }
        ctx_->ResetFence(sv.bind_fence);
        const VkResult ubr = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &ubsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (ubr == VK_SUCCESS) {
            ctx_->WaitFence(sv.bind_fence);
            uint32_t freed_chunks = 0u;
            for (const auto& t : unbind_tiles) {
                const int32_t cidx = sv.tile_chunk[t.tidx];
                const uint8_t slot = sv.tile_slot[t.tidx];
                if (cidx >= 0 && static_cast<size_t>(cidx) < sv.chunks.size()) {
                    auto& ch = sv.chunks[static_cast<size_t>(cidx)];
                    ch.free_mask |= (1ull << slot);
                    if (ch.used_tiles > 0u) --ch.used_tiles;
                }
                sv.tile_chunk[t.tidx] = -1;
                sv.tile_slot[t.tidx] = 0u;
                sv.tile_dirty[t.tidx] = 0u;
                if (sv.bound_tile_count > 0u) --sv.bound_tile_count;
            }
            for (auto& ch : sv.chunks) {
                if (ch.memory != VK_NULL_HANDLE && ch.used_tiles == 0u) {
                    ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                    ch.memory = VK_NULL_HANDLE;
                    if (sv.bound_bytes >= ch.bytes) sv.bound_bytes -= ch.bytes;
                    else sv.bound_bytes = 0u;
                    if (vram_bytes_ >= ch.bytes) vram_bytes_ -= ch.bytes;
                    else vram_bytes_ = 0u;
                    if (sparse_vram_bytes_ >= ch.bytes) sparse_vram_bytes_ -= ch.bytes;
                    else sparse_vram_bytes_ = 0u;
                    ch.bytes = 0u;
                    ch.total_tiles = 0u;
                    ch.free_mask = 0ull;
                    ++freed_chunks;
                }
            }
            SyncMemoryAccount();
            platform::Log("tex_cache: sparse3D 0x%llx reclaimed -%zu tiles (%u chunks freed, %u/%u bound, %llu KiB)",
                          static_cast<unsigned long long>(sv.gpu_va), unbind_tiles.size(), freed_chunks,
                          sv.bound_tile_count, sv.total_tiles, static_cast<unsigned long long>(sv.bound_bytes >> 10));
        }
    }

    // Check if opaque mip tail needs upload within remaining staging budget.
    bool do_tail = false;
    size_t tail_stage_bytes = 0u;
    if (sv.tail_dirty != 0u && sv.tail_lod < sv.mip_levels) {
        for (uint32_t m = sv.tail_lod; m < sv.mip_levels; ++m) {
            const size_t mb = static_cast<size_t>(sv.mips[m].blocks_w) * sv.mips[m].blocks_h * sv.mips[m].depth * sv.bpb;
            tail_stage_bytes += (mb + 15u) & ~size_t{15};
        }
        if (plan_stage + tail_stage_bytes + 4096u <= staging_.Limit()) {
            do_tail = true;
            plan_stage += tail_stage_bytes;
        } else {
            if (out_staging_full) *out_staging_full = true;
            more_remaining = true;
        }
    } else if (sv.tail_dirty != 0u) {
        sv.tail_dirty = 0u;
    }

    // 2. Allocate backing tile slots from chunked 2 MiB pools & batch all new binds in ONE vkQueueBindSparse.
    struct PendingBind {
        uint32_t todo_idx;
        uint32_t tidx;
        int32_t chunk_idx;
        uint8_t slot;
    };
    std::vector<PendingBind> new_binds;
    std::vector<VkSparseImageMemoryBind> img_binds;
    std::vector<TileRef> ready_tiles;
    ready_tiles.reserve(todo_tiles.size());

    auto alloc_tile_slot = [&](int32_t* out_cidx, uint8_t* out_slot) -> bool {
        // Fullest-chunk-first packing so sparser chunks drain to 0 and free whole 2 MiB DM blocks.
        size_t best_ci = sv.chunks.size();
        uint32_t best_used = 0u;
        for (size_t ci = 0u; ci < sv.chunks.size(); ++ci) {
            const auto& ch = sv.chunks[ci];
            if (ch.memory == VK_NULL_HANDLE || ch.free_mask == 0ull) continue;
            if (best_ci == sv.chunks.size() || ch.used_tiles > best_used) {
                best_ci = ci;
                best_used = ch.used_tiles;
            }
        }
        if (best_ci == sv.chunks.size()) {
            const uint64_t chunk_bytes = static_cast<uint64_t>(sv.chunk_tiles) * sv.tile_bytes;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, chunk_bytes, sv.mem_type};
            VkDeviceMemory cmem = VK_NULL_HANDLE;
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                    EvictStale(45u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                        return false;
                    }
                }
            }
            const uint64_t mask = (sv.chunk_tiles >= 64u) ? ~0ull : ((1ull << sv.chunk_tiles) - 1ull);
            SparseVolumeTileChunk nc{cmem, chunk_bytes, sv.chunk_tiles, 0u, mask};
            for (size_t ci = 0u; ci < sv.chunks.size(); ++ci) {
                if (sv.chunks[ci].memory == VK_NULL_HANDLE) {
                    sv.chunks[ci] = nc;
                    best_ci = ci;
                    break;
                }
            }
            if (best_ci == sv.chunks.size()) {
                best_ci = sv.chunks.size();
                sv.chunks.push_back(nc);
            }
            sv.bound_bytes += chunk_bytes;
            vram_bytes_ += chunk_bytes;
            sparse_vram_bytes_ += chunk_bytes;
        }
        auto& ch = sv.chunks[best_ci];
        const uint8_t slot = static_cast<uint8_t>(__builtin_ctzll(ch.free_mask));
        ch.free_mask &= ~(1ull << slot);
        ++ch.used_tiles;
        *out_cidx = static_cast<int32_t>(best_ci);
        *out_slot = slot;
        return true;
    };

    for (uint32_t i = 0u; i < todo_tiles.size(); ++i) {
        const auto& t = todo_tiles[i];
        if (sv.tile_chunk[t.tidx] >= 0) {
            ready_tiles.push_back(t);
            continue;
        }
        int32_t cidx = -1;
        uint8_t slot = 0u;
        if (!alloc_tile_slot(&cidx, &slot)) {
            more_remaining = true;
            break;
        }
        VkSparseImageMemoryBind sb{};
        sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u};
        sb.offset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
        sb.extent = {t.ew, t.eh, t.ed};
        sb.memory = sv.chunks[static_cast<size_t>(cidx)].memory;
        sb.memoryOffset = static_cast<VkDeviceSize>(slot) * sv.tile_bytes;
        img_binds.push_back(sb);
        new_binds.push_back({i, t.tidx, cidx, slot});
        ready_tiles.push_back(t);
    }

    if (!img_binds.empty()) {
        VkSparseImageMemoryBindInfo ibi{sv.image, static_cast<uint32_t>(img_binds.size()), img_binds.data()};
        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.imageBindCount = 1u;
        bsi.pImageBinds = &ibi;
        ctx_->LockQueue();
        if (ctx_->DeviceWaitIdle && sv.created_frame != cur_frame_) {
            ctx_->WaitDevice();
        }
        ctx_->ResetFence(sv.bind_fence);
        const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (br != VK_SUCCESS) {
            // Roll back all newly allocated slots and free any newly empty chunks.
            for (const auto& nb : new_binds) {
                auto& ch = sv.chunks[static_cast<size_t>(nb.chunk_idx)];
                ch.free_mask |= (1ull << nb.slot);
                if (ch.used_tiles > 0u) --ch.used_tiles;
            }
            for (auto& ch : sv.chunks) {
                if (ch.memory != VK_NULL_HANDLE && ch.used_tiles == 0u) {
                    ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                    ch.memory = VK_NULL_HANDLE;
                    if (sv.bound_bytes >= ch.bytes) sv.bound_bytes -= ch.bytes;
                    else sv.bound_bytes = 0u;
                    if (vram_bytes_ >= ch.bytes) vram_bytes_ -= ch.bytes;
                    else vram_bytes_ = 0u;
                    if (sparse_vram_bytes_ >= ch.bytes) sparse_vram_bytes_ -= ch.bytes;
                    else sparse_vram_bytes_ = 0u;
                    ch.bytes = 0u;
                    ch.total_tiles = 0u;
                    ch.free_mask = 0ull;
                }
            }
            SyncMemoryAccount();
            platform::Log("tex_cache: sparse3D BindSparse (%zu tiles) failed (%d) on 0x%llx",
                          img_binds.size(), static_cast<int>(br), static_cast<unsigned long long>(sv.gpu_va));
            ready_tiles.clear();
            more_remaining = true;
        } else {
            ctx_->WaitFence(sv.bind_fence);
            for (const auto& nb : new_binds) {
                sv.tile_chunk[nb.tidx] = nb.chunk_idx;
                sv.tile_slot[nb.tidx] = nb.slot;
                ++sv.bound_tile_count;
            }
            SyncMemoryAccount();
        }
    }

    // 3. Stage and copy all ready 3D tiles + opaque mip tail in one batched vkCmdCopyBufferToImage.
    size_t total_stage = do_tail ? tail_stage_bytes : 0u;
    for (const auto& t : ready_tiles) total_stage += (t.linear_bytes + 15u) & ~size_t{15};

    uint32_t uploaded_tiles = 0u;
    if (total_stage > 0u) {
        void* batch_cpu = nullptr;
        uint64_t batch_va = 0ull;
        if (!staging_.Allocate(total_stage, 16, &batch_cpu, &batch_va) || batch_cpu == nullptr) {
            if (out_staging_full) *out_staging_full = true;
            sv.needs_refresh = true;
            has_pending_sparse_ = true;
            return;
        }
        const TextureMapping mapping{fastmem_base, translate_span, translate_user, capture};
        std::vector<VkBufferImageCopy> copies;
        copies.reserve(ready_tiles.size() + (do_tail ? (sv.mip_levels - sv.tail_lod) : 0u));
        size_t cursor = 0u;

        for (const auto& t : ready_tiles) {
            const auto& lvl = sv.mips[t.mip];
            const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
            const size_t max_run = static_cast<size_t>(lvl.gobs_x) * gob_block_bytes;
            if (!EnsureScratchAstc(max_run)) continue;
            uint8_t* dst_tile = static_cast<uint8_t*>(batch_cpu) + cursor;
            if (!UntileVolumeSubBox(dst_tile, lvl, sv.gpu_va, mapping,
                                    t.ox, t.oy, t.oz, t.ew, t.eh, t.ed,
                                    sv.block_w, sv.block_h, sv.bpb, sv.maxwell_gob,
                                    scratch_astc_, scratch_astc_cap_)) {
                std::memset(dst_tile, 0, t.linear_bytes);
            }
            VkBufferImageCopy b2i{};
            b2i.bufferOffset = (batch_va + cursor) - staging_.GpuBase();
            b2i.bufferRowLength = 0u;
            b2i.bufferImageHeight = 0u;
            b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u, 1u};
            b2i.imageOffset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
            b2i.imageExtent = {t.ew, t.eh, t.ed};
            copies.push_back(b2i);
            cursor += (t.linear_bytes + 15u) & ~size_t{15};
            sv.tile_dirty[t.tidx] = 0u;
            ++uploaded_tiles;
        }

        if (do_tail) {
            const VolumeSource vsrc{mapping, sv.gpu_va, nullptr, 0u, pfor_fn_, pfor_ctx_};
            for (uint32_t m = sv.tail_lod; m < sv.mip_levels; ++m) {
                const auto& lvl = sv.mips[m];
                const size_t mb = static_cast<size_t>(lvl.blocks_w) * lvl.blocks_h * lvl.depth * sv.bpb;
                uint8_t* dst_mip = static_cast<uint8_t*>(batch_cpu) + cursor;
                if (!EnsureScratchLinear(kBaseScratchBytes) ||
                    !vsrc.Stage(dst_mip, lvl, sv.bpb, sv.maxwell_gob, scratch_linear_, scratch_linear_cap_)) {
                    std::memset(dst_mip, 0, mb);
                }
                VkBufferImageCopy b2i{};
                b2i.bufferOffset = (batch_va + cursor) - staging_.GpuBase();
                b2i.bufferRowLength = 0u;
                b2i.bufferImageHeight = 0u;
                b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u};
                b2i.imageOffset = {0, 0, 0};
                b2i.imageExtent = {lvl.width, lvl.height, lvl.depth};
                copies.push_back(b2i);
                cursor += (mb + 15u) & ~size_t{15};
            }
            sv.tail_dirty = 0u;
        }

        if (!copies.empty()) {
            staging_.FlushWritten();
            VkImageMemoryBarrier to_dst{};
            to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst.image = sv.image;
            to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, sv.mip_levels, 0u, 1u};
            ctx_->CmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1u, &to_dst);

            ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), sv.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());

            VkImageMemoryBarrier to_samp{};
            to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_samp.image = sv.image;
            to_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, sv.mip_levels, 0u, 1u};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1u, &to_samp);
            frame_uploads_ += (uploaded_tiles > 0u) ? uploaded_tiles : 1u;
        }
    }

    sv.needs_refresh = more_remaining || (sv.tail_dirty != 0u);
    if (sv.needs_refresh) has_pending_sparse_ = true;
    if (uploaded_tiles > 0u || do_tail) {
        uint32_t live_chunks = 0u;
        for (const auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) ++live_chunks;
        }
        platform::Log("tex_cache: sparse3D 0x%llx uploaded +%u tiles%s (%u/%u bound, %u chunks, %llu KiB, more=%u)",
                      static_cast<unsigned long long>(sv.gpu_va), uploaded_tiles,
                      do_tail ? "+tail" : "", sv.bound_tile_count, sv.total_tiles, live_chunks,
                      static_cast<unsigned long long>(sv.bound_bytes >> 10), sv.needs_refresh ? 1u : 0u);
    }
}

const CachedTexture* TextureCache::UploadSparse3DFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                         const uint8_t* fastmem_base,
                                                         TranslateSpanFn translate_span, void* translate_user,
                                                         uint32_t width, uint32_t height, uint32_t depth,
                                                         uint32_t tic_format, bool srgb, bool block_linear,
                                                         uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                                         uint32_t swizzle_bits, uint32_t comp_type,
                                                         uint32_t max_mip_level, uint32_t min_mip_level,
                                                         uint32_t tile_width_spacing, uint32_t res_max_mip_level,
                                                         bool* out_staging_full,
                                                         bool maxwell_gob,
                                                         CaptureReads* capture) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || !fastmem_base || !translate_span || !block_linear) return nullptr;
    const uint32_t max_3d = (ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
    if (width == 0u || height == 0u || depth < 2u ||
        width > max_3d || height > max_3d || depth > max_3d) {
        return nullptr;
    }

    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              (2ull << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);

    auto populate = [&](int32_t index) {
        size_t before;
        do {
            before = staging_.UsedBytes();
            RefreshSparseVolume(cb, index, fastmem_base, translate_span, translate_user,
                                out_staging_full, true, capture);
        } while (sparse_volumes_[static_cast<size_t>(index)].needs_refresh &&
                 staging_.UsedBytes() > before &&
                 (!out_staging_full || !*out_staging_full));
    };

    if (const auto* existing = Find(gpu_va, width, height, view_key)) {
        if (existing->sparse_vol_idx >= 0) populate(existing->sparse_vol_idx);
        return existing;
    }
    if (active_count_ >= kMaxTextures) return nullptr;

    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED || fi.is_astc) return nullptr;

    // Fallback helper when the host GPU or format lacks native sparse 3D residency.
    auto dense_fallback = [&]() -> const CachedTexture* {
        uint64_t p0_contig = 0ull;
        const uint64_t p0_cpu = translate_span(gpu_va, &p0_contig, translate_user);
        const bool p0_ok = (p0_cpu >= 0x100000ull && p0_cpu < 0x4000000000ull && p0_contig > 0ull);
        return UploadFromTic(cb, gpu_va, p0_ok ? (fastmem_base + p0_cpu) : nullptr,
                             width, height, tic_format, srgb, block_linear,
                             block_height_gobs, 0u, swizzle_bits, out_staging_full,
                             depth, block_depth_gobs, 2u, comp_type,
                             max_mip_level, min_mip_level, tile_width_spacing, res_max_mip_level,
                             p0_ok ? static_cast<size_t>(p0_contig) : 0u, maxwell_gob,
                             {fastmem_base, translate_span, translate_user, capture});
    };

    bool supports_sparse_3d = false;
    if (ctx_->has_sparse_image_3d && ctx_->has_sparse_aliased &&
        ctx_->GetPhysicalDeviceSparseImageFormatProperties != nullptr &&
        ctx_->GetImageSparseMemoryRequirements != nullptr &&
        ctx_->QueueBindSparse != nullptr) {
        uint32_t sp_cnt = 0u;
        ctx_->GetPhysicalDeviceSparseImageFormatProperties(
            ctx_->physical_device, fi.vk_fmt, VK_IMAGE_TYPE_3D, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_TILING_OPTIMAL, &sp_cnt, nullptr);
        if (sp_cnt > 0u) {
            std::vector<VkSparseImageFormatProperties> sprops(sp_cnt);
            ctx_->GetPhysicalDeviceSparseImageFormatProperties(
                ctx_->physical_device, fi.vk_fmt, VK_IMAGE_TYPE_3D, VK_SAMPLE_COUNT_1_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_TILING_OPTIMAL, &sp_cnt, sprops.data());
            for (const auto& sp : sprops) {
                if ((sp.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u &&
                    sp.imageGranularity.width > 0u &&
                    sp.imageGranularity.height > 0u &&
                    sp.imageGranularity.depth > 0u) {
                    supports_sparse_3d = true;
                    break;
                }
            }
        }
    }
    if (!supports_sparse_3d) {
        return dense_fallback();
    }

    uint32_t max_dim_mips = 1u;
    for (uint32_t md = std::max({width, height, depth}); md > 1u && max_dim_mips < 16u; md >>= 1) {
        ++max_dim_mips;
    }
    const uint32_t mip_levels = std::min(max_mip_level + 1u, max_dim_mips);
    TegraMipLevelInfo mips[16]{};
    size_t src_stride = 0u;
    ComputeTegraMipLayout(width, height, depth, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs > 0u ? block_height_gobs : 1u,
                          block_depth_gobs > 0u ? block_depth_gobs : 1u,
                          tile_width_spacing, mip_levels, true, mips, &src_stride);
    const uint64_t total_src_bytes = mips[mip_levels - 1u].src_offset + mips[mip_levels - 1u].src_bytes;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = fi.vk_fmt;
    ici.extent = {width, height, depth};
    ici.mipLevels = mip_levels;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkImage img = VK_NULL_HANDLE;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &img) != VK_SUCCESS) {
        return dense_fallback();
    }

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img, &ireq);
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return dense_fallback();
    }

    uint32_t sreq_cnt = 0u;
    ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, nullptr);
    std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
    if (sreq_cnt > 0u) {
        ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, sreqs.data());
    }
    VkSparseImageMemoryRequirements csreq{};
    bool found_c = false;
    for (const auto& sr : sreqs) {
        if ((sr.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
            csreq = sr;
            found_c = true;
            break;
        }
    }
    if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
        csreq.formatProperties.imageGranularity.height == 0u ||
        csreq.formatProperties.imageGranularity.depth == 0u) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return dense_fallback();
    }

    SparseVolumeState sv{};
    sv.gpu_va = gpu_va;
    sv.total_src_bytes = total_src_bytes;
    sv.width = width;
    sv.height = height;
    sv.depth = depth;
    sv.mip_levels = mip_levels;
    sv.tail_lod = (csreq.imageMipTailFirstLod < mip_levels) ? csreq.imageMipTailFirstLod : mip_levels;
    sv.tic_format = tic_format;
    sv.comp_type = comp_type;
    sv.block_w = fi.block_w;
    sv.block_h = fi.block_h;
    sv.bpb = fi.bpb;
    sv.vk_fmt = fi.vk_fmt;
    sv.srgb = srgb;
    sv.maxwell_gob = maxwell_gob;
    sv.created_frame = cur_frame_;
    sv.tile_w = csreq.formatProperties.imageGranularity.width;
    sv.tile_h = csreq.formatProperties.imageGranularity.height;
    sv.tile_d = csreq.formatProperties.imageGranularity.depth;
    sv.tile_bytes = ireq.alignment ? ireq.alignment : 65536ull;
    // Chunked 2 MiB VkDeviceMemory pools (32 x 64 KiB tiles per chunk; clamped to [1, 64] for uint64_t free_mask).
    const uint64_t target_chunk = 2ull * 1024ull * 1024ull;
    sv.chunk_tiles = static_cast<uint32_t>(std::clamp<uint64_t>(target_chunk / sv.tile_bytes, 1ull, 64ull));
    sv.mip_tail_offset = csreq.imageMipTailOffset;
    sv.mip_tail_size = csreq.imageMipTailSize;
    sv.mem_type = mt;
    sv.image = img;
    for (uint32_t m = 0u; m < mip_levels; ++m) sv.mips[m] = mips[m];

    uint64_t total_tiles_64 = 0ull;
    for (uint32_t m = 0u; m < sv.tail_lod; ++m) {
        sv.mip_tile_base[m] = static_cast<uint32_t>(total_tiles_64);
        sv.mip_tx[m] = (sv.mips[m].width + sv.tile_w - 1u) / sv.tile_w;
        sv.mip_ty[m] = (sv.mips[m].height + sv.tile_h - 1u) / sv.tile_h;
        sv.mip_tz[m] = (sv.mips[m].depth + sv.tile_d - 1u) / sv.tile_d;
        total_tiles_64 += static_cast<uint64_t>(sv.mip_tx[m]) * sv.mip_ty[m] * sv.mip_tz[m];
    }
    if (total_tiles_64 > 262144ull) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }
    sv.total_tiles = static_cast<uint32_t>(total_tiles_64);
    sv.tile_chunk.assign(sv.total_tiles, -1);
    sv.tile_slot.assign(sv.total_tiles, 0u);
    sv.tile_dirty.assign(sv.total_tiles, 1u);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (ctx_->CreateFence(ctx_->device, &fci, nullptr, &sv.bind_fence) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    sv.zero_mem = EnsureSparseVolZeroMem(mt, sv.tile_bytes);
    if (sv.zero_mem == VK_NULL_HANDLE) {
        ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    std::vector<VkSparseImageMemoryBind> init_binds;
    init_binds.reserve(sv.total_tiles);
    for (uint32_t m = 0u; m < sv.tail_lod; ++m) {
        const auto& lvl = sv.mips[m];
        for (uint32_t tz = 0u; tz < sv.mip_tz[m]; ++tz) {
            const uint32_t oz = tz * sv.tile_d;
            const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
            for (uint32_t ty = 0u; ty < sv.mip_ty[m]; ++ty) {
                const uint32_t oy = ty * sv.tile_h;
                const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
                for (uint32_t tx = 0u; tx < sv.mip_tx[m]; ++tx) {
                    const uint32_t ox = tx * sv.tile_w;
                    const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
                    VkSparseImageMemoryBind sb{};
                    sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u};
                    sb.offset = {static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(oz)};
                    sb.extent = {ew, eh, ed};
                    sb.memory = sv.zero_mem;
                    sb.memoryOffset = 0u;
                    init_binds.push_back(sb);
                }
            }
        }
    }

    std::vector<VkSparseMemoryBind> init_opq;
    const bool has_tail = (sv.tail_lod < mip_levels && sv.mip_tail_size > 0ull);
    if (has_tail) {
        const uint64_t tsz = ((sv.mip_tail_size + sv.tile_bytes - 1ull) / sv.tile_bytes) * sv.tile_bytes;
        VkMemoryAllocateInfo tmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, tsz, mt};
        if (ctx_->AllocateMemory(ctx_->device, &tmai, nullptr, &sv.tail_mem) != VK_SUCCESS) {
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        ZeroDeviceMemoryOnce(ctx_, sv.tail_mem, tsz, mt);
        sv.tail_mem_bytes = tsz;
        sv.bound_bytes += tsz;
        sv.tail_dirty = 1u;
        VkSparseMemoryBind ob{};
        ob.resourceOffset = sv.mip_tail_offset;
        ob.size = sv.mip_tail_size;
        ob.memory = sv.tail_mem;
        ob.memoryOffset = 0u;
        init_opq.push_back(ob);
    }

    if (!init_binds.empty() || !init_opq.empty()) {
        VkSparseImageMemoryBindInfo ibi{img, static_cast<uint32_t>(init_binds.size()), init_binds.data()};
        VkSparseImageOpaqueMemoryBindInfo obi{img, static_cast<uint32_t>(init_opq.size()), init_opq.data()};
        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.imageBindCount = init_binds.empty() ? 0u : 1u;
        bsi.pImageBinds = init_binds.empty() ? nullptr : &ibi;
        bsi.imageOpaqueBindCount = init_opq.empty() ? 0u : 1u;
        bsi.pImageOpaqueBinds = init_opq.empty() ? nullptr : &obi;
        ctx_->LockQueue();
        ctx_->ResetFence(sv.bind_fence);
        const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (br != VK_SUCCESS) {
            platform::Log("tex_cache: sparse3D initial zero-bind failed (%d) on 0x%llx",
                          static_cast<int>(br), static_cast<unsigned long long>(gpu_va));
            if (sv.tail_mem != VK_NULL_HANDLE) ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        ctx_->WaitFence(sv.bind_fence);
    }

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
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format = fi.vk_fmt;
    if (swizzle_bits != 0u) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    const uint32_t base_mip = (min_mip_level < mip_levels) ? min_mip_level : 0u;
    const uint32_t max_v_mip = (res_max_mip_level < mip_levels && res_max_mip_level >= base_mip)
                                   ? res_max_mip_level : (mip_levels - 1u);
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, max_v_mip - base_mip + 1u, 0u, 1u};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        if (sv.bind_fence != VK_NULL_HANDLE) ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        if (sv.tail_mem != VK_NULL_HANDLE) ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
        return ImageFailure();
    }

    vram_bytes_ += sv.bound_bytes;
    sparse_vram_bytes_ += sv.bound_bytes;
    SyncMemoryAccount();

    // Transition the newly created sparse 3D image to SHADER_READ_ONLY_OPTIMAL before populating tiles.
    VkImageMemoryBarrier init_bar{};
    init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    init_bar.image = img;
    init_bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_levels, 0u, 1u};
    init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1u, &init_bar);

    int32_t svidx = -1;
    for (size_t k = 0u; k < sparse_volumes_.size(); ++k) {
        const auto& slot = sparse_volumes_[k];
        if (slot.image == VK_NULL_HANDLE && slot.chunks.empty() &&
            slot.tail_mem == VK_NULL_HANDLE && slot.bind_fence == VK_NULL_HANDLE) {
            svidx = static_cast<int32_t>(k);
            sparse_volumes_[k] = std::move(sv);
            break;
        }
    }
    if (svidx < 0) {
        svidx = static_cast<int32_t>(sparse_volumes_.size());
        sparse_volumes_.push_back(std::move(sv));
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    tex.guest_bytes = total_src_bytes;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.last_frame = cur_frame_;
    tex.image = img;
    tex.view = view;
    tex.sparse_vol_idx = svidx;
    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    const uint64_t t0 = platform::NowNs();
    populate(svidx);
    const uint64_t t1 = platform::NowNs();
    const auto& final_sv = sparse_volumes_[static_cast<size_t>(svidx)];
    platform::Log("tex_cache: created SPARSE_3D gpu=0x%llx %ux%ux%u mips=%u(tail=%u) fmt=0x%02x vk=%d gran=%ux%ux%u tiles=%u/%u bound=%lluKiB ref=%.1fms",
                  static_cast<unsigned long long>(gpu_va), width, height, depth,
                  mip_levels, final_sv.tail_lod, tic_format, static_cast<int>(fi.vk_fmt),
                  final_sv.tile_w, final_sv.tile_h, final_sv.tile_d,
                  final_sv.bound_tile_count, final_sv.total_tiles,
                  static_cast<unsigned long long>(final_sv.bound_bytes >> 10),
                  static_cast<double>(t1 - t0) / 1e6);
    return inserted;
}

} // namespace mariachii::gpu
