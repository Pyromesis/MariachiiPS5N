// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

namespace mariachii::gpu::texture_internal {

struct TicFormatInfo {
    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    uint32_t block_w = 1;
    uint32_t block_h = 1;
    uint32_t bpb = 4;
    bool is_astc = false;
};

inline TicFormatInfo MapTicFormat(uint32_t fmt, uint32_t comp_type, bool srgb) {
    // Tegra ComponentType: 1=SNORM, 2=UNORM, 3=SINT, 4=UINT, 7=FLOAT
    const bool is_snorm = (comp_type == 1u);
    const bool is_sint = (comp_type == 3u);
    const bool is_uint = (comp_type == 4u);
    const bool is_float = (comp_type == 7u || comp_type == 0u);
    switch (fmt) {
    case 0x01u: // R32G32B32A32
        if (is_uint) return {VK_FORMAT_R32G32B32A32_UINT, 1, 1, 16, false};
        if (is_sint) return {VK_FORMAT_R32G32B32A32_SINT, 1, 1, 16, false};
        return {VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 16, false};
    case 0x03u: // R16G16B16A16
        if (comp_type == 2u) return {VK_FORMAT_R16G16B16A16_UNORM, 1, 1, 8, false};
        if (is_snorm) return {VK_FORMAT_R16G16B16A16_SNORM, 1, 1, 8, false};
        if (is_uint) return {VK_FORMAT_R16G16B16A16_UINT, 1, 1, 8, false};
        if (is_sint) return {VK_FORMAT_R16G16B16A16_SINT, 1, 1, 8, false};
        return {VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, 8, false};
    case 0x04u: // R32G32
        if (is_uint) return {VK_FORMAT_R32G32_UINT, 1, 1, 8, false};
        if (is_sint) return {VK_FORMAT_R32G32_SINT, 1, 1, 8, false};
        return {VK_FORMAT_R32G32_SFLOAT, 1, 1, 8, false};
    case 0x07u: // X8B8G8R8
    case 0x08u: // A8B8G8R8
        if (is_snorm) return {VK_FORMAT_R8G8B8A8_SNORM, 1, 1, 4, false};
        if (is_uint) return {VK_FORMAT_R8G8B8A8_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R8G8B8A8_SINT, 1, 1, 4, false};
        return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, false};
    case 0x09u: // A2B10G10R10
        if (is_uint) return {VK_FORMAT_A2B10G10R10_UINT_PACK32, 1, 1, 4, false};
        return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1, 1, 4, false};
    case 0x0Cu: // R16G16
        if (comp_type == 2u) return {VK_FORMAT_R16G16_UNORM, 1, 1, 4, false};
        if (is_snorm) return {VK_FORMAT_R16G16_SNORM, 1, 1, 4, false};
        if (is_uint) return {VK_FORMAT_R16G16_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R16G16_SINT, 1, 1, 4, false};
        return {VK_FORMAT_R16G16_SFLOAT, 1, 1, 4, false};
    case 0x0Fu: // R32
        if (is_uint) return {VK_FORMAT_R32_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R32_SINT, 1, 1, 4, false};
        return {VK_FORMAT_R32_SFLOAT, 1, 1, 4, false};
    case 0x10u: // BC6H_S16 (HDR signed cubemap/IBL!)
        return {VK_FORMAT_BC6H_SFLOAT_BLOCK, 4, 4, 16, false};
    case 0x11u: // BC6H_U16 (HDR unsigned cubemap/IBL!)
        return {VK_FORMAT_BC6H_UFLOAT_BLOCK, 4, 4, 16, false};
    case 0x12u: // A4B4G4R4
        return {VK_FORMAT_R4G4B4A4_UNORM_PACK16, 1, 1, 2, false};
    case 0x14u: // A1B5G5R5
        return {VK_FORMAT_A1R5G5B5_UNORM_PACK16, 1, 1, 2, false};
    case 0x15u: // B5G6R5
        return {VK_FORMAT_R5G6B5_UNORM_PACK16, 1, 1, 2, false};
    case 0x17u: // BC7U
        return {srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK, 4, 4, 16, false};
    case 0x18u: // G8R8
        if (is_snorm) return {VK_FORMAT_R8G8_SNORM, 1, 1, 2, false};
        if (is_uint) return {VK_FORMAT_R8G8_UINT, 1, 1, 2, false};
        if (is_sint) return {VK_FORMAT_R8G8_SINT, 1, 1, 2, false};
        return {VK_FORMAT_R8G8_UNORM, 1, 1, 2, false};
    case 0x1Bu: // R16 (correct Tegra enum 0x1B!)
        if (is_float) return {VK_FORMAT_R16_SFLOAT, 1, 1, 2, false};
        if (is_snorm) return {VK_FORMAT_R16_SNORM, 1, 1, 2, false};
        if (is_uint) return {VK_FORMAT_R16_UINT, 1, 1, 2, false};
        if (is_sint) return {VK_FORMAT_R16_SINT, 1, 1, 2, false};
        return {VK_FORMAT_R16_UNORM, 1, 1, 2, false};
    case 0x1Du: // R8
        if (is_snorm) return {VK_FORMAT_R8_SNORM, 1, 1, 1, false};
        if (is_uint) return {VK_FORMAT_R8_UINT, 1, 1, 1, false};
        if (is_sint) return {VK_FORMAT_R8_SINT, 1, 1, 1, false};
        return {VK_FORMAT_R8_UNORM, 1, 1, 1, false};
    case 0x20u: // E5B9G9R9 (HDR sky/IBL radiance!)
        return {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 1, 1, 4, false};
    case 0x21u: // BF10GF11RF11
        return {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, 1, 4, false};
    case 0x24u: // DXT1 / BC1
        return {srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4, 4, 8, false};
    case 0x25u: // DXT23 / BC2
        return {srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK, 4, 4, 16, false};
    case 0x26u: // DXT45 / BC3
        return {srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK, 4, 4, 16, false};
    case 0x27u: // DXN1 / BC4
        return {is_snorm ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK, 4, 4, 8, false};
    case 0x28u: // DXN2 / BC5
        return {is_snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK, 4, 4, 16, false};
    case 0x40u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 16, true};
    case 0x41u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 5, 5, 16, true};
    case 0x42u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 6, 6, 16, true};
    case 0x44u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 16, true};
    case 0x45u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 10, 16, true};
    case 0x46u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 12, 12, 16, true};
    case 0x50u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 5, 4, 16, true};
    case 0x51u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 6, 5, 16, true};
    case 0x52u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 6, 16, true};
    case 0x53u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 8, 16, true};
    case 0x54u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 12, 10, 16, true};
    case 0x55u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 5, 16, true};
    case 0x56u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 5, 16, true};
    case 0x57u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 6, 16, true};
    default:
        return {};
    }
}

} // namespace mariachii::gpu::texture_internal
