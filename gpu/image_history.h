// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mariachii::gpu {

// One slot per possible pass (4096), GPU image copy destination (2048),
// persistent depth arrays and the final scratch image. Pixels allocate on use.
inline constexpr uint32_t kDepthPoolSlots = 8192;

// One tightly packed stripe of a single Vulkan aspect. The guest VA can alias
// several images. Preserve the original pool and slot as well as the view geometry.
struct ImageHistory {
    enum : uint32_t { Color = 1, Depth = 2, Volume = 3, Texture = 4 };
    // Checkpoints keep the active mask in its original field and the prior
    // mask of this depth target or volume layer in the stripe's flags.
    enum : uint32_t {
        Rendered = 1, LayoutInit = 2, CopiedBaseDepth = 4, SeparateHistory = 8,
        HistoryShift = 8, HistoryBits = 0xffu << HistoryShift
    };
    static constexpr uint32_t kTrackedLayers = 64;
    uint64_t gpu_va = 0, frame = 0, last_used_frame = 0, last_render_frame = 0;
    uint64_t layer_stride = 0, z_slab_stride = 0, face_bytes = 0;
    uint32_t kind = 0, slot = 0, format = 0, layout = 0;
    uint32_t width = 0, height = 0, depth = 1, layers = 1, mips = 1, tex_type = 0;
    uint32_t z_block_depth = 0, layer_used_mask = 0, mip_written_mask = 0, flags = 0;
    uint32_t mip_offsets[8]{};
    uint32_t aspect = 0, mip = 0, layer = 0, z = 0, row = 0, rows = 0;
};
static_assert(sizeof(ImageHistory) == 168);
constexpr size_t kImageHistoryChunkBytes = 8u << 20;

using ImageHistorySink = bool (*)(void*, const ImageHistory&, const uint8_t*, size_t);
using ImageHistoryHeaderSource = bool (*)(void* user, bool* out_has_more, ImageHistory* out_header,
                                          size_t* out_bytes);
using ImageHistoryBytesReader = bool (*)(void* user, uint8_t* dst, size_t bytes);
using TextureHistoryTransfer = bool (*)(void*, const ImageHistory&, uint8_t*, size_t);
struct ImageHistoryRecord {
    ImageHistory header{};
    std::vector<uint8_t> data;
};

struct GpuSsboSnapshotHeader {
    enum : uint32_t {
        Probed = 1u << 0, CpuNoAccess = 1u << 1, HasCpuShadow = 1u << 2, CpuShadow = 1u << 3,
    };
    static constexpr size_t kMaxShadowBytes = 16u << 20;
    static constexpr size_t kMaxRecords = 4096u;
    uint64_t guest_va = 0;
    uint32_t size = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(GpuSsboSnapshotHeader) == 16);

// The GPU bytes and current guest RAM are separate. Only words changed by
// the CPU since the last upload need their prior guest value as a third copy.
struct GpuSsboShadowWord {
    uint32_t index, prior;
};
static_assert(sizeof(GpuSsboShadowWord) == 8);

inline bool ValidateGpuSsboShadowHeader(const GpuSsboSnapshotHeader& owner,
                                         const GpuSsboSnapshotHeader& h, size_t prior_bytes) {
    using H = GpuSsboSnapshotHeader;
    return (owner.flags & H::HasCpuShadow) && !(owner.flags & H::CpuNoAccess) &&
           h.flags == H::CpuShadow && h.guest_va == owner.guest_va && h.size &&
           !(h.size % sizeof(GpuSsboShadowWord)) && h.size / sizeof(GpuSsboShadowWord) <= owner.size / 4u &&
           prior_bytes <= H::kMaxShadowBytes && h.size <= H::kMaxShadowBytes - prior_bytes;
}

inline bool ValidateGpuSsboShadowWords(const uint8_t* data, size_t bytes, uint32_t owner_size) {
    if (!data || !bytes || bytes % sizeof(GpuSsboShadowWord)) return false;
    uint32_t next = 0;
    for (size_t off = 0; off < bytes; off += sizeof(GpuSsboShadowWord)) {
        GpuSsboShadowWord word;
        std::memcpy(&word, data + off, sizeof(word));
        if (word.index < next || word.index >= owner_size / 4u) return false;
        next = word.index + 1;
    }
    return true;
}

using GpuSsboSink = bool (*)(void* user, const GpuSsboSnapshotHeader& hdr,
                             const uint8_t* data, size_t bytes);
using GpuSsboHeaderSource = bool (*)(void* user, bool* out_has_more, GpuSsboSnapshotHeader* out_hdr);
using GpuSsboBytesReader = bool (*)(void* user, uint8_t* dst, size_t bytes);

// VkBufferImageCopy uses the element size of the selected plane, including
// separate 32-bit depth and 8-bit stencil copies for D32_SFLOAT_S8_UINT.
inline uint32_t ImageHistoryTexelBytes(const ImageHistory& h) {
    const uint32_t f = h.format;
    if (h.kind == ImageHistory::Texture) {
        if (f == VK_FORMAT_D16_UNORM && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 2;
        if (f == VK_FORMAT_D32_SFLOAT && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 4;
        if (h.aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
        if (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK) {
            return f <= VK_FORMAT_BC1_RGBA_SRGB_BLOCK ||
                   (f >= VK_FORMAT_BC4_UNORM_BLOCK && f <= VK_FORMAT_BC4_SNORM_BLOCK) ? 8 : 16;
        }
        if (f == VK_FORMAT_R4G4B4A4_UNORM_PACK16) return 2;
        if (f == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return 4;
    }
    if (h.kind == ImageHistory::Depth) {
        if (f == VK_FORMAT_D16_UNORM && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 2;
        if (f == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            if (h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) return 4;
            if (h.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) return 1;
        }
        return 0;
    }
    if (h.aspect != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    if (f >= VK_FORMAT_R8_UNORM && f <= VK_FORMAT_R8_SRGB) return 1;
    if ((f >= VK_FORMAT_R8G8_UNORM && f <= VK_FORMAT_R8G8_SRGB) ||
        (f >= VK_FORMAT_R16_UNORM && f <= VK_FORMAT_R16_SFLOAT) ||
        f == VK_FORMAT_R5G6B5_UNORM_PACK16 || f == VK_FORMAT_A1R5G5B5_UNORM_PACK16) return 2;
    if ((f >= VK_FORMAT_R8G8B8A8_UNORM && f <= VK_FORMAT_A2B10G10R10_SINT_PACK32) ||
        (f >= VK_FORMAT_R16G16_UNORM && f <= VK_FORMAT_R16G16_SFLOAT) ||
        (f >= VK_FORMAT_R32_UINT && f <= VK_FORMAT_R32_SFLOAT) ||
        f == VK_FORMAT_B10G11R11_UFLOAT_PACK32) return 4;
    if (f >= VK_FORMAT_R16G16B16A16_UNORM && f <= VK_FORMAT_R16G16B16A16_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32G32_UINT && f <= VK_FORMAT_R32G32_SFLOAT) return 8;
    if (f >= VK_FORMAT_R32G32B32A32_UINT && f <= VK_FORMAT_R32G32B32A32_SFLOAT) return 16;
    return 0;
}

// A shared opaque mip tail remains backed even after its layer is unbound.
// Also preserve holes whose backing was never proven to contain a known fill.
// Bits 8..11 of `flags` store `min_res_mip` (first physically backed mip on true-extent sparse arrays).
inline uint32_t TextureHistoryMinMip(const ImageHistory& h) {
    return (h.kind == ImageHistory::Texture) ? ((h.flags >> 8) & 0xFu) : 0u;
}
inline bool HasTextureHistoryChunk(const ImageHistory& h, const uint8_t* resident) {
    if (h.mip < TextureHistoryMinMip(h)) return false;
    return !resident || resident[h.layer] || (h.mip_written_mask & (1u << h.mip));
}

inline bool ValidateTextureHistoryShape(const ImageHistory& h) {
    if (h.kind != ImageHistory::Texture || h.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
        !h.width || h.width > 16384 || !h.height || h.height > 16384 ||
        !h.mips || h.mips > 16 || (h.mip_written_mask >> h.mips) ||
        TextureHistoryMinMip(h) >= h.mips ||
        !h.layers || h.layers > 2048 || !h.depth || h.depth > 2048 ||
        h.tex_type > 2 ||
        (h.tex_type == 2 ? h.layers != 1 : h.depth != 1) ||
        (h.tex_type == 1 && h.height != 1) ||
        (std::max({h.width, h.height, h.depth}) >> (h.mips - 1)) == 0) return false;
    return ImageHistoryTexelBytes(h) != 0;
}

// BC offsets and extents are expressed in texels, while the payload is an
// integral number of blocks. Only the last row may be a partial block.
template<class Emit>
bool ForEachTextureHistoryChunk(ImageHistory h, const uint8_t* resident, Emit emit) {
    if (!ValidateTextureHistoryShape(h)) return false;
    const uint32_t bpb = ImageHistoryTexelBytes(h);
    const uint32_t block = h.format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && h.format <= VK_FORMAT_BC7_SRGB_BLOCK ? 4 : 1;
    const uint32_t min_mip = TextureHistoryMinMip(h);
    for (h.layer = 0; h.layer < h.layers; ++h.layer) {
        for (h.mip = min_mip; h.mip < h.mips; ++h.mip) {
            if (!HasTextureHistoryChunk(h, resident)) continue;
            const uint32_t width = std::max(1u, h.width >> h.mip);
            const uint32_t height = std::max(1u, h.height >> h.mip);
            const uint32_t pitch = ((width + block - 1) / block) * bpb;
            const uint32_t max_rows = static_cast<uint32_t>(kImageHistoryChunkBytes / pitch) * block;
            for (h.z = 0; h.z < std::max(1u, h.depth >> h.mip); ++h.z) {
                for (h.row = 0; h.row < height; h.row += h.rows) {
                    h.rows = std::min(height - h.row, max_rows);
                    if (!emit(h, size_t(pitch) * ((h.rows + block - 1) / block))) return false;
                }
            }
        }
    }
    return true;
}

inline bool ValidateImageHistory(const ImageHistory& h, size_t bytes) {
    const uint32_t max_dim = (h.kind == ImageHistory::Color || h.kind == ImageHistory::Depth) ? 16384u : 4096u;
    if (!h.gpu_va || h.gpu_va >= (1ull << 48) || h.frame > UINT32_MAX ||
        h.last_used_frame > h.frame + 1 || h.last_render_frame > h.frame + 1 ||
        !h.width || h.width > max_dim || !h.height || h.height > max_dim ||
        !h.depth || h.depth > 512 || !h.mips || h.mips > 8 ||
        h.mip >= h.mips || h.layer >= h.layers ||
        (std::max(h.width, h.height) >> (h.mips - 1)) == 0) return false;
    switch (h.kind) {
    case ImageHistory::Color:
        if (!h.slot || h.slot >= 4096 - 11 || h.depth != 1 || h.layers != 1 ||
            h.mips != 1 || h.tex_type || h.flags > ImageHistory::Rendered) return false;
        break;
    case ImageHistory::Depth:
        if (h.slot >= kDepthPoolSlots - 1u || h.depth != 1 || h.tex_type || h.width < 16 || h.height < 16 ||
            h.layer_used_mask > UINT8_MAX ||
            (h.flags & ~(ImageHistory::LayoutInit | ImageHistory::CopiedBaseDepth |
                         ImageHistory::SeparateHistory | ImageHistory::HistoryBits)) ||
            ((h.flags & ImageHistory::HistoryBits) && !(h.flags & ImageHistory::SeparateHistory))) return false;
        if (h.format == VK_FORMAT_D16_UNORM) {
            if (h.layers < 1 || h.layers > 256) return false;
        } else if (h.layers > 8 || h.mips != 1) return false;
        break;
    case ImageHistory::Volume: {
        if (h.flags && (!(h.flags & ImageHistory::SeparateHistory) ||
            (h.flags & ~(ImageHistory::SeparateHistory | ImageHistory::HistoryBits)) ||
            (h.flags >> ImageHistory::HistoryShift) >> h.mips || (h.mip_written_mask >> h.mips) ||
            (h.layer >= ImageHistory::kTrackedLayers && (h.flags & ImageHistory::HistoryBits)))) return false;
        if (h.slot >= 384 || h.layer_used_mask > UINT16_MAX ||
            (h.z_slab_stride && !h.z_block_depth) ||
            h.mip_written_mask > UINT8_MAX || h.gpu_va < 0x100000u ||
            (h.tex_type != 1 && h.tex_type != 2 && h.tex_type != 3 && h.tex_type != 5 &&
             h.tex_type != 7 && h.tex_type != 8)) return false;
        if ((h.tex_type == 1 || h.tex_type == 7) && h.depth != 1) return false;
        const bool cube = (h.tex_type == 3 || h.tex_type == 8) && h.width == h.height;
        const uint32_t layers = cube ? (h.tex_type == 8 ? h.depth * 6 : 6) : (h.tex_type == 5 ? h.depth : 1);
        if (h.layers != layers) return false;
        break;
    }
    default: return false;
    }
    switch (h.layout) {
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_GENERAL:
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        if (h.kind == ImageHistory::Depth) return false;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        if (h.kind != ImageHistory::Depth) return false;
        break;
    default: return false;
    }
    const uint32_t height = std::max(1u, h.height >> h.mip);
    const uint32_t slices = h.tex_type == 2 ? std::max(1u, h.depth >> h.mip) : 1u;
    if (h.z >= slices || h.row >= height || !h.rows || h.rows > height - h.row) return false;
    return bytes && bytes <= kImageHistoryChunkBytes &&
           bytes == size_t(std::max(1u, h.width >> h.mip)) * h.rows * ImageHistoryTexelBytes(h);
}

// The streaming archive and the renderer must agree on every stripe, including
// where a surface ends. Advance from the expected header, never from input.
struct ImageHistoryCursor {
    ImageHistory h{};
    size_t bytes = 0;

    bool Begin(const ImageHistory& first) {
        h = first;
        h.aspect = h.kind == ImageHistory::Depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        h.mip = h.layer = h.z = h.row = 0;
        const uint32_t limit = (h.kind == ImageHistory::Color || h.kind == ImageHistory::Depth) ? 16384u : 4096u;
        return h.width && h.width <= limit && h.height && h.height <= limit && h.layers &&
               h.layers <= 512 * 6 && h.depth && h.depth <= 512 && h.mips && h.mips <= 8 && Size();
    }

    bool Advance() {
        h.row += h.rows;
        if (h.row < std::max(1u, h.height >> h.mip)) return Size();
        h.row = 0;
        if (h.tex_type == 2 && ++h.z < std::max(1u, h.depth >> h.mip)) return Size();
        h.z = 0;
        if (++h.layer < h.layers) return Size();
        h.layer = 0;
        if (++h.mip < h.mips) return Size();
        if (h.format == VK_FORMAT_D32_SFLOAT_S8_UINT && h.aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
            h.aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
            h.mip = 0;
            return Size();
        }
        bytes = 0;
        return true;
    }

private:
    bool Size() {
        const uint32_t pitch = std::max(1u, h.width >> h.mip) * ImageHistoryTexelBytes(h);
        if (!pitch || pitch > kImageHistoryChunkBytes) return false;
        h.rows = std::min<uint32_t>(std::max(1u, h.height >> h.mip) - h.row, kImageHistoryChunkBytes / pitch);
        bytes = size_t(pitch) * h.rows;
        return true;
    }
};

template<class Emit>
bool ForEachImageHistoryChunk(const ImageHistory& h, Emit emit) {
    ImageHistoryCursor cursor;
    if (!cursor.Begin(h)) return false;
    while (cursor.bytes) {
        if (!emit(cursor.h, cursor.bytes) || !cursor.Advance()) return false;
    }
    return true;
}

// Mip zero precedes every other mip. Each subsequent stripe for the same
// layer must agree with its first one. All other header fields stay exact.
struct ImageHistorySequence {
    uint8_t layer_mips[ImageHistory::kTrackedLayers]{};

    bool Match(const ImageHistory& expected, const ImageHistory& actual) {
        if (expected.kind != ImageHistory::Volume || !(expected.flags & ImageHistory::SeparateHistory))
            return std::memcmp(&expected, &actual, sizeof(expected)) == 0;
        auto required = expected;
        required.flags = ImageHistory::SeparateHistory;
        if (expected.layer < ImageHistory::kTrackedLayers) {
            auto& mask = layer_mips[expected.layer];
            if (!expected.mip && !expected.z && !expected.row) {
                const auto bits = actual.flags >> ImageHistory::HistoryShift;
                if (bits >> expected.mips) return false;
                mask = static_cast<uint8_t>(bits);
            }
            required.flags |= uint32_t(mask) << ImageHistory::HistoryShift;
        }
        return std::memcmp(&required, &actual, sizeof(required)) == 0;
    }
};

struct ImageHistoryStream {
    ImageHistoryCursor cursor;
    ImageHistorySequence surface;
    bool failed = false;

    bool Push(const ImageHistory& h, size_t bytes) {
        if (failed || !ValidateImageHistory(h, bytes)) return Fail();
        if (!cursor.bytes) {
            const auto& prev = cursor.h;
            if ((prev.kind && h.frame != prev.frame) || h.kind < prev.kind ||
                (h.kind == prev.kind && h.slot <= prev.slot)) return Fail();
            if (!cursor.Begin(h)) return Fail();
            surface = {};
        }
        if (cursor.bytes != bytes || !surface.Match(cursor.h, h) || !cursor.Advance()) return Fail();
        return true;
    }

    bool Complete() const { return !failed && !cursor.bytes; }

private:
    bool Fail() {
        failed = true;
        return false;
    }
};

inline bool ValidateImageHistorySequence(const std::vector<ImageHistoryRecord>& records) {
    ImageHistoryStream stream;
    for (const auto& r : records)
        if (!stream.Push(r.header, r.data.size())) return false;
    return stream.Complete();
}

} // namespace mariachii::gpu
