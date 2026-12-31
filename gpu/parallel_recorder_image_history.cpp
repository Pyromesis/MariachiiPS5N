// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/attachment.hpp"
#include "gpu/attachment_plan.h"
#include "gpu/tegra_swizzle.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

namespace mariachii::gpu {

namespace {

// A diagnostic transaction borrows an idle frame slot. Submit
// once per batch, with every affected image back in its original layout before
// calling the sink. Disconnects therefore cannot strand a live image mid-copy.
class HistoryTransfer {
public:
    HistoryTransfer(VkContext& vk, VkCommandPool pool, VkCommandBuffer cb, VkFence fence,
                    DeviceBumpBuffer& buffer, ImageHistorySink sink, void* user,
                    TextureHistoryTransfer texture = nullptr, bool upload = false)
        : vk_(vk), pool_(pool), cb_(cb), fence_(fence), buffer_(buffer), sink_(sink), user_(user),
          texture_(texture), upload_(upload) {
        pending_.reserve(kMaxCopies);
    }

    bool Append(VkImage image, const ImageHistory& h, size_t bytes, const uint8_t* src = nullptr,
                bool fill = false) {
        if (!image || (!texture_ && !ValidateImageHistory(h, bytes))) return false;
        const size_t limit = std::min(buffer_.Capacity(), kStart + 4 * kImageHistoryChunkBytes);
        if (limit < kStart || bytes > limit - kStart) return false;
        if ((pending_.size() == kMaxCopies || cursor_ + bytes > limit) && !Flush()) return false;
        if (upload_) {
            auto* dst = buffer_.MappedBase() + cursor_;
            if (fill) std::memset(dst, h.format == VK_FORMAT_D16_UNORM ? 0xFF : 0, bytes);
            else if (src) std::memcpy(dst, src, bytes);
            else if (!texture_ || !texture_(user_, h, dst, bytes)) return false;
        }
        pending_.push_back({image, h, cursor_, bytes});
        cursor_ = AlignUp(cursor_ + bytes, 64u);
        return true;
    }

    bool AppendFrom(VkImage image, const ImageHistory& h, size_t bytes,
                    ImageHistoryBytesReader read_bytes, void* src_user) {
        if (!image || !upload_ || !read_bytes || !ValidateImageHistory(h, bytes)) return false;
        const size_t limit = std::min(buffer_.Capacity(), kStart + 4 * kImageHistoryChunkBytes);
        if (limit < kStart || bytes > limit - kStart) return false;
        if ((pending_.size() == kMaxCopies || cursor_ + bytes > limit) && !Flush()) return false;
        auto* dst = buffer_.MappedBase() + cursor_;
        if (!read_bytes(src_user, dst, bytes)) return false;
        pending_.push_back({image, h, cursor_, bytes});
        cursor_ = AlignUp(cursor_ + bytes, 64u);
        return true;
    }

    bool Flush() {
        if (pending_.empty()) return true;
        const bool capture = !upload_;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk_.ResetCommandPool(vk_.device, pool_, 0) != VK_SUCCESS ||
            vk_.BeginCommandBuffer(cb_, &begin) != VK_SUCCESS) return false;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const auto& c = pending_[i];
            const auto& h = c.header;
            const auto layout = static_cast<VkImageLayout>(h.layout);
            const auto xfer = capture ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            const VkAccessFlags access = capture ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
            constexpr VkAccessFlags all_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            VkImageAspectFlags aspects = h.aspect;
            if (h.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = c.image;
            barrier.subresourceRange = {aspects, 0, h.mips, 0, VK_REMAINING_ARRAY_LAYERS};
            if (i == 0 || pending_[i - 1].image != c.image) {
                // Only discard on the first upload. Subsequent batches may
                // continue the same mip, or copy stencil after writing depth.
                const uint32_t first_mip = TextureHistoryMinMip(h);
                const bool discard = !capture && h.mip == first_mip && !h.layer && !h.z && !h.row &&
                                     h.aspect != VK_IMAGE_ASPECT_STENCIL_BIT;
                barrier.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : layout;
                barrier.newLayout = xfer;
                barrier.srcAccessMask = discard ? 0u : all_access;
                barrier.dstAccessMask = access;
                vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 0, nullptr, 0, nullptr, 1, &barrier);
            }
            VkBufferImageCopy region{};
            region.bufferOffset = c.offset;
            region.imageSubresource = {h.aspect, h.mip, h.layer, 1};
            region.imageOffset = {0, static_cast<int32_t>(h.row), static_cast<int32_t>(h.z)};
            region.imageExtent = {std::max(1u, h.width >> h.mip), h.rows, 1};
            if (capture) vk_.CmdCopyImageToBuffer(cb_, c.image, xfer, buffer_.Handle(), 1, &region);
            else vk_.CmdCopyBufferToImage(cb_, buffer_.Handle(), c.image, xfer, 1, &region);
            if (i + 1 == pending_.size() || pending_[i + 1].image != c.image) {
                barrier.oldLayout = xfer;
                barrier.newLayout = layout;
                barrier.srcAccessMask = access;
                barrier.dstAccessMask = all_access;
                vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       0, 0, nullptr, 0, nullptr, 1, &barrier);
            }
        }
        if (capture) {
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                   0, 1, &host, 0, nullptr, 0, nullptr);
        } else {
            buffer_.ResetTo(cursor_);
            buffer_.FlushWritten();
            buffer_.Reset();
        }
        if (vk_.EndCommandBuffer(cb_) != VK_SUCCESS) return false;
#ifndef MARIACHII_HOST_BUILD
        // Release CPU cache lines before handing WB direct memory to RADV.
        for (size_t i = 0; i < cursor_; i += 64) _mm_clflushopt(buffer_.MappedBase() + i);
        _mm_mfence();
#endif
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb_;
        vk_.ResetFence(fence_);
        vk_.LockQueue();
        const VkResult result = vk_.QueueSubmit(vk_.graphics_queue, 1, &submit, fence_);
        vk_.UnlockQueue();
        if (result == VK_ERROR_DEVICE_LOST) VkContext::StopOnGpuError("history submit", result);
        if (result != VK_SUCCESS) return false;
        vk_.WaitFence(fence_);
        if (capture) {
            for (const auto& c : pending_) {
                auto* data = buffer_.MappedBase() + c.offset;
                if (texture_ ? !texture_(user_, c.header, data, c.bytes) : !sink_(user_, c.header, data, c.bytes)) return false;
            }
        }
        pending_.clear();
        cursor_ = kStart;
        return true;
    }

private:
    struct Copy {
        VkImage image;
        ImageHistory header;
        size_t offset, bytes;
    };
    static constexpr size_t kMaxCopies = 128;
#ifdef MARIACHII_HOST_BUILD
    // Keep the NRO runner's final framebuffer available for RGB assertions.
    static constexpr size_t kStart = ParallelRecorder::kRtWidth * ParallelRecorder::kRtHeight * 4u;
#else
    static constexpr size_t kStart = 0;
#endif
    VkContext& vk_;
    VkCommandPool pool_;
    VkCommandBuffer cb_;
    VkFence fence_;
    DeviceBumpBuffer& buffer_;
    ImageHistorySink sink_;
    void* user_;
    TextureHistoryTransfer texture_;
    bool upload_;
    std::vector<Copy> pending_;
    size_t cursor_ = kStart;
};

} // namespace

bool ParallelRecorder::TransferTextureHistory(VkImage image, const ImageHistory& descriptor,
                                              TextureHistoryTransfer transfer, void* user,
                                              bool upload, const uint8_t* resident) {
    if (!initialized_ || !image || !transfer || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || (!upload && !readback_buf_.IsCoherent())) return false;
    HistoryTransfer batch(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, nullptr, user, transfer, upload);
    // Use the original backing fill only where the image was initialized
    // with a known value. Shared mip tails carry actual captured bytes.
    return ForEachTextureHistoryChunk(descriptor, upload ? nullptr : resident,
                                      [&](const ImageHistory& chunk, size_t bytes) {
        return batch.Append(image, chunk, bytes, nullptr, upload && !HasTextureHistoryChunk(chunk, resident));
    }) && batch.Flush();
}

bool ParallelRecorder::CaptureImageHistory(ImageHistorySink sink, void* user,
                                           size_t max_total_bytes, uint64_t priority_rt_va,
                                           HistoryMode mode) {
    if (!initialized_ || !sink || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || !readback_buf_.IsCoherent()) return false;

    struct Candidate {
        VkImage image = VK_NULL_HANDLE;
        ImageHistory header{};
        size_t total_bytes = 0;
        uint32_t priority = 3;
    };
    std::vector<Candidate> candidates;
    size_t all_bytes = 0;
    const bool checkpoint = mode == HistoryMode::Checkpoint;
    static_assert(VolSlot::kMaxVolLayerMasks == ImageHistory::kTrackedLayers);
    auto collect = [&](VkImage image, ImageHistory h, uint32_t prio, bool written) {
        // Unbound pool slots have no guest identity. An undefined, unwritten
        // attachment has no prior contents to retain.
        if (!h.gpu_va) return true;
        if (!image || h.layout == VK_IMAGE_LAYOUT_UNDEFINED) return !checkpoint || !written;
        h.frame = gpu_submit_seq_;
        if (h.last_used_frame > h.frame) h.last_used_frame = h.frame;
        if (h.last_render_frame > h.frame) h.last_render_frame = h.frame;
        size_t img_bytes = 0;
        bool valid = true;
        const bool ok = ForEachImageHistoryChunk(h, [&](const ImageHistory& chunk, size_t bytes) {
            if (!ValidateImageHistory(chunk, bytes) || bytes > SIZE_MAX - img_bytes) {
                valid = false;
                return false;
            }
            img_bytes += bytes;
            return true;
        });
        if (!ok || !valid || img_bytes == 0u || img_bytes > max_total_bytes) return !checkpoint;
        if (checkpoint && img_bytes > max_total_bytes - all_bytes) return false;
        candidates.push_back({image, h, img_bytes, prio});
        all_bytes = (img_bytes <= SIZE_MAX - all_bytes) ? (all_bytes + img_bytes) : SIZE_MAX;
        return true;
    };

    for (uint32_t s = 1; s < rt_pool_active_; ++s) {
        const auto& sl = rt_pool_[s];
        if (sl.samples > 1u) {
            if (checkpoint && sl.rt_va && (sl.ever_rendered || sl.layout != VK_IMAGE_LAYOUT_UNDEFINED))
                return false;
            continue;
        }
        ImageHistory h{};
        h.kind = ImageHistory::Color;
        h.slot = s;
        h.gpu_va = sl.rt_va;
        h.format = sl.vk_fmt;
        h.layout = sl.layout;
        h.width = sl.width;
        h.height = sl.height;
        h.last_used_frame = sl.last_used_frame;
        h.last_render_frame = sl.last_render_frame;
        if (sl.ever_rendered) h.flags |= ImageHistory::Rendered;
        const bool persistent_color =
            sl.ever_rendered && (gpu_submit_seq_ > sl.last_render_frame + 1u);
        const uint32_t prio = (priority_rt_va && sl.rt_va == priority_rt_va)
                                  ? 0u
                                  : (persistent_color ? 1u : (sl.ever_rendered ? 2u : 3u));
        if (!collect(sl.image, h, prio, sl.ever_rendered)) return false;
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& dl = depth_pool_[s];
        const bool written = dl.layout_init || dl.layer_used_mask || dl.ever_layer_used_mask ||
                             dl.copied_base_depth || dl.last_render_frame;
        if (dl.samples > 1u) {
            if (checkpoint && dl.zeta_va && (written || dl.layout != VK_IMAGE_LAYOUT_UNDEFINED))
                return false;
            continue;
        }
        ImageHistory h{};
        h.kind = ImageHistory::Depth;
        h.slot = s;
        h.gpu_va = dl.zeta_va;
        h.format = dl.vk_fmt;
        h.layout = dl.layout;
        h.width = dl.width;
        h.height = dl.height;
        h.layers = dl.layers;
        h.mips = dl.mip_levels;
        h.layer_stride = dl.layer_stride;
        if (checkpoint) {
            h.layer_used_mask = dl.layer_used_mask;
            h.flags = ImageHistory::SeparateHistory | (uint32_t(dl.ever_layer_used_mask) << ImageHistory::HistoryShift);
        } else {
            h.layer_used_mask = static_cast<uint8_t>(dl.layer_used_mask | dl.ever_layer_used_mask);
        }
        h.last_used_frame = dl.last_used_frame;
        h.last_render_frame = dl.last_render_frame;
        if (dl.layout_init) h.flags |= ImageHistory::LayoutInit;
        if (dl.copied_base_depth) h.flags |= ImageHistory::CopiedBaseDepth;
        std::memcpy(h.mip_offsets, dl.mip_offsets, sizeof(h.mip_offsets));
        const bool persistent_depth =
            (h.layer_used_mask != 0u) && (gpu_submit_seq_ > dl.last_render_frame + 1u);
        if (!collect(dl.image, h, persistent_depth ? 1u : 3u, written)) return false;
    }
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        const auto& vl = vol_pool_[s];
        ImageHistory h{};
        h.kind = ImageHistory::Volume;
        h.slot = s;
        h.gpu_va = vl.gpu_va;
        h.format = vl.format;
        h.layout = vl.layout;
        h.width = vl.width;
        h.height = vl.height;
        h.depth = vl.depth;
        h.layers = vl.array_layers;
        h.mips = vl.mip_levels;
        h.tex_type = vl.tex_type;
        h.layer_stride = vl.layer_stride;
        h.z_slab_stride = vl.z_slab_stride;
        h.z_block_depth = vl.z_block_depth;
        h.face_bytes = vl.face_bytes;
        h.layer_used_mask = vl.layer_used_mask;
        const uint32_t mip_cap = (vl.mip_levels < 8u) ? vl.mip_levels : 8u;
        const uint32_t mip_valid_mask = (mip_cap < 32u) ? ((1u << mip_cap) - 1u) : UINT32_MAX;
        uint32_t agg_mip_mask = vl.mip_written_mask;
        const uint32_t nl = (vl.array_layers < VolSlot::kMaxVolLayerMasks) ? vl.array_layers : VolSlot::kMaxVolLayerMasks;
        for (uint32_t l = 0u; l < nl; ++l) {
            agg_mip_mask |= vl.ever_layer_mip_written_mask[l];
        }
        if (checkpoint) {
            if (vl.gpu_va && (agg_mip_mask & ~mip_valid_mask)) return false;
            h.mip_written_mask = vl.mip_written_mask;
            h.flags = ImageHistory::SeparateHistory;
        } else {
            h.mip_written_mask = static_cast<uint8_t>(agg_mip_mask & mip_valid_mask);
        }
        h.last_used_frame = vl.last_used_frame;
        h.last_render_frame = vl.last_write_frame;
        if ((vl.tex_type == 5u || vl.tex_type == 1u || vl.tex_type == 7u ||
             vl.tex_type == 3u || vl.tex_type == 8u) && vl.mip_levels > 1u) {
            std::memcpy(h.mip_offsets, vl.cube_offsets, sizeof(h.mip_offsets));
        }
        // Keep baked cubemaps, cube arrays, and 3D LUTs ahead of transient Color/Depth RTs.
        if (!collect(vl.image, h, 0u, vl.last_write_frame || agg_mip_mask)) return false;
    }

    if (all_bytes > max_total_bytes) {
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.priority != b.priority) return a.priority < b.priority;
            if (a.header.last_used_frame != b.header.last_used_frame)
                return a.header.last_used_frame > b.header.last_used_frame;
            if (a.total_bytes != b.total_bytes) return a.total_bytes < b.total_bytes;
            return a.header.kind != b.header.kind ? a.header.kind < b.header.kind
                                                  : a.header.slot < b.header.slot;
        });
        std::vector<Candidate> kept;
        size_t used = 0;
        for (const auto& c : candidates) {
            if (c.total_bytes <= max_total_bytes - used) {
                kept.push_back(c);
                used += c.total_bytes;
            }
        }
        std::sort(kept.begin(), kept.end(), [](const Candidate& a, const Candidate& b) {
            return a.header.kind != b.header.kind ? a.header.kind < b.header.kind
                                                  : a.header.slot < b.header.slot;
        });
        candidates = std::move(kept);
    }

    HistoryTransfer transfer(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, sink, user);
    for (const auto& c : candidates) {
        const bool ok = ForEachImageHistoryChunk(c.header, [&](ImageHistory chunk, size_t bytes) {
            if (checkpoint && chunk.kind == ImageHistory::Volume && chunk.layer < VolSlot::kMaxVolLayerMasks) {
                const auto& volume = vol_pool_[chunk.slot];
                chunk.flags |= uint32_t(volume.ever_layer_mip_written_mask[chunk.layer]) << ImageHistory::HistoryShift;
            }
            return transfer.Append(c.image, chunk, bytes);
        });
        if (!ok) {
            platform::Log("gpu_rec: history capture failed kind=%u slot=%u fmt=%u",
                          c.header.kind, c.header.slot, c.header.format);
            return false;
        }
    }
    return transfer.Flush();
}

bool ParallelRecorder::RestoreImageHistoryStream(ImageHistoryHeaderSource next_hdr,
                                                 ImageHistoryBytesReader read_bytes,
                                                 void* user,
                                                 uint32_t* out_stripes,
                                                 uint64_t* out_bytes) {
    if (out_stripes) *out_stripes = 0u;
    if (out_bytes) *out_bytes = 0ull;
    if (!initialized_ || wsi_frames_presented_ || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || !next_hdr || !read_bytes) {
        return false;
    }

    // Use exact slot indices, including holes and multiple shapes at one VA.
    // Resolve rebuilds its bloom filters and view registry from these pools.
    auto allocate = [&](const ImageHistory& h) -> VkImage {
        const auto format = static_cast<VkFormat>(h.format);
        const auto layout = static_cast<VkImageLayout>(h.layout);
        const uint32_t s = h.slot;
        if (h.kind == ImageHistory::Color) {
            auto& sl = rt_pool_[s];
            if (sl.image) return VK_NULL_HANDLE;
            sl.rt_va = h.gpu_va;
            rt_pool_active_ = std::max(rt_pool_active_, s + 1);
            if (!EnsureRtSlotSize(s, h.width, h.height, format, false)) return VK_NULL_HANDLE;
            sl.layout = layout;
            sl.ever_rendered = (h.flags & ImageHistory::Rendered) != 0;
            sl.last_used_frame = h.last_used_frame;
            sl.last_render_frame = h.last_render_frame;
            sl.scheduled_render_frame = 0;
            return sl.image;
        }
        if (h.kind == ImageHistory::Depth) {
            auto& dl = depth_pool_[s];
            if (dl.image) return VK_NULL_HANDLE;
            dl.zeta_va = h.gpu_va;
            depth_pool_active_ = std::max(depth_pool_active_, s + 1);
            if (format == VK_FORMAT_D16_UNORM && h.layers >= 2u) {
                if (CreateDepthArraySlot(s, h.gpu_va, h.width, h.height, h.layers, h.mips,
                                         h.layer_stride, h.mip_offsets, VK_NULL_HANDLE) < 0) return VK_NULL_HANDLE;
            } else if (!EnsureDepthSlot(s, h.width, h.height, h.layers, format)) {
                return VK_NULL_HANDLE;
            }
            dl.layout = layout;
            dl.layout_init = (h.flags & ImageHistory::LayoutInit) != 0;
            dl.copied_base_depth = (h.flags & ImageHistory::CopiedBaseDepth) != 0;
            dl.layer_stride = h.layer_stride;
            dl.layer_used_mask = static_cast<uint8_t>(h.layer_used_mask);
            const bool separate = (h.flags & ImageHistory::SeparateHistory) != 0;
            dl.ever_layer_used_mask = static_cast<uint8_t>(separate ? h.flags >> ImageHistory::HistoryShift
                                                                   : h.layer_used_mask);
            dl.last_used_frame = h.last_used_frame;
            dl.last_render_frame = (separate || h.last_render_frame != 0ull)
                                       ? h.last_render_frame
                                       : ((h.layer_used_mask != 0u) ? h.last_used_frame : 0ull);
            dl.scheduled_render_frame = 0;
            std::memcpy(dl.mip_offsets, h.mip_offsets, sizeof(h.mip_offsets));
            return dl.image;
        }
        auto& vl = vol_pool_[s];
        if (vl.image ||
            CreateVolSlot(s, h.gpu_va, h.width, h.height, h.depth, h.tex_type, format, h.mips,
                          h.z_block_depth, h.layer_stride) < 0 ||
            vl.array_layers != h.layers || vl.mip_levels != h.mips) {
            return VK_NULL_HANDLE;
        }
        vl.layout = layout;
        vl.layer_stride = h.layer_stride;
        vl.z_slab_stride = h.z_slab_stride;
        vl.z_block_depth = h.z_block_depth;
        vl.face_bytes = h.face_bytes;
        vl.layer_used_mask = static_cast<uint16_t>(h.layer_used_mask);
        vl.mip_written_mask = static_cast<uint8_t>(h.mip_written_mask);
        vl.ClearEverMipWritten();
        const bool separate = (h.flags & ImageHistory::SeparateHistory) != 0;
        if (!separate) {
            const uint32_t count = std::min(vl.array_layers, VolSlot::kMaxVolLayerMasks);
            std::fill_n(vl.ever_layer_mip_written_mask, count, vl.mip_written_mask);
        }
        vl.last_used_frame = h.last_used_frame;
        vl.last_write_frame = (separate || h.last_render_frame != 0ull)
                                  ? h.last_render_frame
                                  : ((h.layout != VK_IMAGE_LAYOUT_UNDEFINED) ? h.last_used_frame : 0ull);
        if ((vl.tex_type == 5u || vl.tex_type == 1u || vl.tex_type == 7u ||
             vl.tex_type == 3u || vl.tex_type == 8u) && vl.mip_levels > 1u &&
            h.mip_offsets[1] != 0u) {
            std::memcpy(vl.cube_offsets, h.mip_offsets, sizeof(vl.cube_offsets));
        }
        return vl.image;
    };

    HistoryTransfer transfer(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, nullptr, nullptr, nullptr, true);
    uint32_t prev_kind = 0u, prev_slot = 0u;
    uint32_t expected_frame = 0u;
    bool have_frame = false;
    uint32_t stripes = 0u;
    uint64_t total_bytes = 0ull;

    for (;;) {
        bool has_more = false;
        ImageHistory first_h{};
        size_t first_bytes = 0u;
        if (!next_hdr(user, &has_more, &first_h, &first_bytes)) return false;
        if (!has_more) break;

        if (!ValidateImageHistory(first_h, first_bytes)) {
            platform::Log("gpu_rec: history stream invalid header kind=%u slot=%u fmt=%u bytes=%zu",
                          first_h.kind, first_h.slot, first_h.format, first_bytes);
            return false;
        }
        if (!have_frame) {
            expected_frame = static_cast<uint32_t>(first_h.frame);
            have_frame = true;
        } else if (first_h.frame != expected_frame) {
            platform::Log("gpu_rec: history stream frame mismatch got=%llu exp=%u",
                          static_cast<unsigned long long>(first_h.frame), expected_frame);
            return false;
        }
        if (first_h.kind < prev_kind || (first_h.kind == prev_kind && first_h.slot <= prev_slot)) {
            platform::Log("gpu_rec: history stream out-of-order kind=%u slot=%u prev=%u/%u",
                          first_h.kind, first_h.slot, prev_kind, prev_slot);
            return false;
        }
        prev_kind = first_h.kind;
        prev_slot = first_h.slot;

        VkImage image = allocate(first_h);
        if (!image) {
            platform::Log("gpu_rec: history restore alloc failed kind=%u slot=%u fmt=%u",
                          first_h.kind, first_h.slot, first_h.format);
            return false;
        }

        bool is_first_chunk = true;
        ImageHistorySequence sequence;
        const bool ok = ForEachImageHistoryChunk(first_h, [&](const ImageHistory& expected, size_t exp_bytes) -> bool {
            ImageHistory chunk{};
            size_t bytes = 0;
            if (is_first_chunk) {
                is_first_chunk = false;
                chunk = first_h;
                bytes = first_bytes;
            } else {
                bool more = false;
                if (!next_hdr(user, &more, &chunk, &bytes) || !more) return false;
            }
            if (bytes != exp_bytes || !sequence.Match(expected, chunk) ||
                !transfer.AppendFrom(image, chunk, bytes, read_bytes, user)) return false;
            ++stripes;
            total_bytes += exp_bytes;
            return true;
        });
        if (!ok) {
            platform::Log("gpu_rec: history restore failed kind=%u slot=%u fmt=%u",
                          first_h.kind, first_h.slot, first_h.format);
            return false;
        }
        if (first_h.kind == ImageHistory::Volume && (first_h.flags & ImageHistory::SeparateHistory)) {
            auto& volume = vol_pool_[first_h.slot];
            std::copy_n(sequence.layer_mips, std::min(volume.array_layers, VolSlot::kMaxVolLayerMasks),
                        volume.ever_layer_mip_written_mask);
        }
    }

    if (!transfer.Flush()) return false;
    if (have_frame) {
        // Delay aging until the last allocation so the arena cannot reclaim a
        // frozen snapshot while a later image is still being restored.
        wsi_frames_presented_ = expected_frame;
        gpu_submit_seq_ = expected_frame;
    }
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    ++rt_struct_epoch_;
    if (out_stripes) *out_stripes = stripes;
    if (out_bytes) *out_bytes = total_bytes;
    return true;
}

#ifdef MARIACHII_HOST_BUILD
// Replaying the first frame of a sequence starts from its recorded inputs.
// Keep the live pools, layouts and clock. A retired slot may already belong
// to a different view of the same guest address.
bool ParallelRecorder::ApplyReplayImageInputs(const std::vector<ImageHistoryRecord>& records) {
    if (records.empty()) return true;
    if (!initialized_ || !readback_buf_.MappedBase() || IsSlotFenceSubmitted(0) ||
        IsSlotFenceSubmitted(1) || !ValidateImageHistorySequence(records)) return false;

    auto retained = [&](const ImageHistory& h, VkImageLayout& layout) -> VkImage {
        const auto idx = h.slot;
        if (h.kind == ImageHistory::Color && idx < rt_pool_active_) {
            const auto& s = rt_pool_[idx];
            if (s.rt_va != h.gpu_va || s.samples > 1 || s.vk_fmt != h.format ||
                s.width != h.width || s.height != h.height) return VK_NULL_HANDLE;
            layout = s.layout;
            return s.image;
        }
        if (h.kind == ImageHistory::Depth && idx < depth_pool_active_) {
            const auto& s = depth_pool_[idx];
            if (s.zeta_va != h.gpu_va || s.samples > 1 || s.vk_fmt != h.format ||
                s.width != h.width || s.height != h.height || s.layers != h.layers ||
                s.mip_levels != h.mips || s.layer_stride != h.layer_stride ||
                std::memcmp(s.mip_offsets, h.mip_offsets, sizeof(h.mip_offsets))) return VK_NULL_HANDLE;
            layout = s.layout;
            return s.image;
        }
        if (h.kind == ImageHistory::Volume && idx < vol_pool_active_) {
            const auto& s = vol_pool_[idx];
            if (s.gpu_va != h.gpu_va || s.format != h.format || s.tex_type != h.tex_type ||
                s.width != h.width || s.height != h.height || s.depth != h.depth ||
                s.array_layers != h.layers || s.mip_levels != h.mips || s.layer_stride != h.layer_stride ||
                s.z_slab_stride != h.z_slab_stride || s.z_block_depth != h.z_block_depth ||
                s.face_bytes != h.face_bytes) return VK_NULL_HANDLE;
            // Older captures omit cube offsets. Compare them only when recorded.
            if (h.mips > 1 && h.mip_offsets[1] &&
                std::memcmp(s.cube_offsets, h.mip_offsets, sizeof(h.mip_offsets))) return VK_NULL_HANDLE;
            layout = s.layout;
            return s.image;
        }
        return VK_NULL_HANDLE;
    };

    HistoryTransfer batch(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, nullptr, nullptr, nullptr, true);
    size_t copied = 0, skipped = 0;
    for (size_t i = 0; i < records.size();) {
        const auto& h = records[i].header;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        const auto image = retained(h, layout);
        // The first stripe discards the whole prior image. Accept or skip
        // the entire validated surface, including all depth/stencil aspects.
        const bool upload = image && layout != VK_IMAGE_LAYOUT_UNDEFINED;
        if (upload) ++copied;
        else ++skipped;
        do {
            const auto& stripe = records[i++];
            if (upload) {
                auto live = stripe.header;
                live.layout = layout;
                if (!batch.Append(image, live, stripe.data.size(), stripe.data.data())) return false;
            }
        } while (i < records.size() && records[i].header.kind == h.kind && records[i].header.slot == h.slot);
    }
    if (!batch.Flush()) return false;
    platform::Log("replay: sequence image inputs restored=%zu no_longer_retained=%zu", copied, skipped);
    return true;
}
#endif

bool ParallelRecorder::RestoreImageHistory(const std::vector<ImageHistoryRecord>& records) {
    if (records.empty()) return true;
    if (!ValidateImageHistorySequence(records)) return false;
    struct VecReader {
        const std::vector<ImageHistoryRecord>* records = nullptr;
        size_t idx = 0u;
        size_t cur_bytes = 0u;
    } reader{&records};
    return RestoreImageHistoryStream(
        [](void* u, bool* out_has_more, ImageHistory* out_hdr, size_t* out_bytes) -> bool {
            auto* r = static_cast<VecReader*>(u);
            if (r->idx >= r->records->size()) {
                *out_has_more = false;
                return true;
            }
            const auto& rec = (*r->records)[r->idx];
            *out_has_more = true;
            *out_hdr = rec.header;
            *out_bytes = rec.data.size();
            r->cur_bytes = rec.data.size();
            return true;
        },
        [](void* u, uint8_t* dst, size_t bytes) -> bool {
            auto* r = static_cast<VecReader*>(u);
            if (r->idx >= r->records->size() || bytes != r->cur_bytes) return false;
            const auto& data = (*r->records)[r->idx++].data;
            if (data.size() != bytes) return false;
            if (bytes > 0u) std::memcpy(dst, data.data(), bytes);
            return true;
        },
        &reader, nullptr, nullptr);
}

} // namespace mariachii::gpu
