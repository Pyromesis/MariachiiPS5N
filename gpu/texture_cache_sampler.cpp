// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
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

static void BuildTscSamplerKey(const uint32_t tsc[8], uint32_t min_lod_clamp,
                               uint64_t& out_lo, uint64_t& out_hi, uint32_t out_bc[4]) {
    // Mask every semantically active bit of the Tegra TSC entry:
    // tsc[0]: wrap u/v/p (0..8), depth_cmp_en (9), depth_cmp_func (10..12), max_aniso (20..22)
    // tsc[1]: mag (0..1), min (4..5), mip (6..7), reduction (10..11), lod_bias (12..24)
    // tsc[2]: min_lod (0..11), max_lod (12..23)
    const uint32_t w0 = tsc[0] & 0x00701FFFu;
    const uint32_t w1 = tsc[1] & 0x01FFFCF3u;
    const uint32_t w2 = tsc[2] & 0x00FFFFFFu;
    out_lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
    const uint32_t wu = tsc[0] & 7u;
    const uint32_t wv = (tsc[0] >> 3) & 7u;
    const uint32_t wp = (tsc[0] >> 6) & 7u;
    const bool uses_border = (wu == 3u || wu == 4u || wv == 3u || wv == 4u || wp == 3u || wp == 4u);
    const uint64_t clamp_bits = static_cast<uint64_t>(min_lod_clamp & 0xFu) << 33;
    out_hi = static_cast<uint64_t>(w2) | (uses_border ? (1ull << 32) : 0ull) | clamp_bits;
    if (uses_border) {
        out_bc[0] = tsc[4]; out_bc[1] = tsc[5]; out_bc[2] = tsc[6]; out_bc[3] = tsc[7];
    } else {
        out_bc[0] = out_bc[1] = out_bc[2] = out_bc[3] = 0u;
    }
}

static constexpr uint32_t kDefaultLinearClampTsc[8] = {
    0x00000092u, // wrap=ClampToEdge (2) on U/V/W
    0x000000EAu, // mag=Linear(2), min=Linear(2), mip=Linear(3)
    0x00FFF000u, // min_lod=0.0, max_lod=15.996
    0u, 0u, 0u, 0u, 0u
};

static size_t HashTscKey(uint64_t lo, uint64_t hi, const uint32_t bc[4], size_t mask) {
    uint64_t h = (lo * 0x9e3779b97f4a7c15ull) ^ (hi * 0xbf58476d1ce4e5b9ull) ^
                 ((static_cast<uint64_t>(bc[0]) | (static_cast<uint64_t>(bc[1]) << 32)) * 0x94d049bb133111ebull) ^
                 ((static_cast<uint64_t>(bc[2]) | (static_cast<uint64_t>(bc[3]) << 32)) * 0x517cc1b727220a95ull);
    h ^= h >> 33;
    return static_cast<size_t>(h) & mask;
}

VkSampler TextureCache::FindSampler(const uint32_t tsc[8], uint32_t min_lod_clamp) const {
    if (sampler_hash_.empty()) return VK_NULL_HANDLE;
    uint64_t klo = 0, khi = 0;
    uint32_t bc[4]{};
    BuildTscSamplerKey(tsc, min_lod_clamp, klo, khi, bc);
    size_t slot = HashTscKey(klo, khi, bc, kSamplerHashBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = sampler_hash_[slot];
        if (idx < 0) return VK_NULL_HANDLE;
        const auto& cs = samplers_[static_cast<size_t>(idx)];
        if (cs.key_lo == klo && cs.key_hi == khi &&
            cs.bc[0] == bc[0] && cs.bc[1] == bc[1] && cs.bc[2] == bc[2] && cs.bc[3] == bc[3]) {
            return cs.sampler;
        }
        slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    }
    return VK_NULL_HANDLE;
}

VkSampler TextureCache::FindClampedDefaultSampler(uint32_t min_lod_clamp) const {
    return (min_lod_clamp == 0u) ? sampler_ : FindSampler(kDefaultLinearClampTsc, min_lod_clamp);
}

VkSampler TextureCache::GetOrCreateClampedDefaultSampler(uint32_t min_lod_clamp) {
    return (min_lod_clamp == 0u) ? sampler_ : GetOrCreateSampler(kDefaultLinearClampTsc, min_lod_clamp);
}

VkSampler TextureCache::GetOrCreateSampler(const uint32_t tsc[8], uint32_t min_lod_clamp) {
    if (!ctx_ || !ctx_->device) return sampler_;
    if (sampler_hash_.empty()) sampler_hash_.assign(kSamplerHashBuckets, -1);
    uint64_t klo = 0, khi = 0;
    uint32_t bc[4]{};
    BuildTscSamplerKey(tsc, min_lod_clamp, klo, khi, bc);
    size_t slot = HashTscKey(klo, khi, bc, kSamplerHashBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = sampler_hash_[slot];
        if (idx < 0) break;
        const auto& cs = samplers_[static_cast<size_t>(idx)];
        if (cs.key_lo == klo && cs.key_hi == khi &&
            cs.bc[0] == bc[0] && cs.bc[1] == bc[1] && cs.bc[2] == bc[2] && cs.bc[3] == bc[3]) {
            return cs.sampler;
        }
        slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    }
    if (samplers_.size() >= 1024u) return sampler_;

    const uint32_t tsc0 = tsc[0];
    const uint32_t tsc1 = tsc[1];
    const bool mag_lin = ((tsc1 & 3u) != 1u);
    const bool min_lin = (((tsc1 >> 4) & 3u) != 1u);
    const uint32_t mip_raw = (tsc1 >> 6) & 3u; // 1=None, 2=Nearest, 3=Linear
    const bool mip_none = (mip_raw == 1u);
    const uint32_t red_raw = (tsc1 >> 10) & 3u; // 0=WeightedAvg, 1=Min, 2=Max
    const bool cmp_en = ((tsc0 & (1u << 9)) != 0);

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = mag_lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = min_lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = (mip_raw == 3u) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = tegra::TscWrapMode(tsc0, min_lin);
    sci.addressModeV = tegra::TscWrapMode(tsc0 >> 3, min_lin);
    sci.addressModeW = tegra::TscWrapMode(tsc0 >> 6, min_lin);

    float lod_bias = tegra::TscLodBias(tsc);
    const float max_bias = ctx_->max_lod_bias;
    if (lod_bias > max_bias) lod_bias = max_bias;
    if (lod_bias < -max_bias) lod_bias = -max_bias;
    sci.mipLodBias = lod_bias;

    const float clamp_f = static_cast<float>(min_lod_clamp);
    if (mip_none) {
        sci.minLod = clamp_f;
        sci.maxLod = clamp_f + 0.25f;
    } else {
        sci.minLod = tegra::TscMinLod(tsc);
        if (sci.minLod < clamp_f) sci.minLod = clamp_f;
        sci.maxLod = tegra::TscMaxLod(tsc);
        if (sci.maxLod < sci.minLod) sci.maxLod = sci.minLod;
    }

    const float tsc_aniso = tegra::TscMaxAnisotropy(tsc);
    if (ctx_->has_anisotropy && tsc_aniso > 1.0f && !mip_none && !cmp_en && red_raw == 0u) {
        float aniso = tsc_aniso;
        if (mag_lin && min_lin && mip_raw == 3u) aniso = std::max(aniso, min_anisotropy_);
        if (aniso > ctx_->max_anisotropy) aniso = ctx_->max_anisotropy;
        sci.anisotropyEnable = (aniso > 1.0f) ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso;
    } else {
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
    }

    if (cmp_en) {
        sci.compareEnable = VK_TRUE;
        sci.compareOp = static_cast<VkCompareOp>((tsc0 >> 10) & 7u);
    }

    float bc_f[4]{};
    std::memcpy(bc_f, bc, sizeof(bc_f));
    const bool uses_border = (sci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                              sci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                              sci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
    VkSamplerCustomBorderColorCreateInfoEXT cbc_ci{};
    VkSamplerReductionModeCreateInfo red_ci{};
    const void* pnext = nullptr;
    if (uses_border && ctx_->has_custom_border_color && custom_border_count_ < 512u) {
        cbc_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
        cbc_ci.pNext = pnext;
        std::memcpy(cbc_ci.customBorderColor.float32, bc_f, sizeof(bc_f));
        cbc_ci.format = VK_FORMAT_UNDEFINED;
        pnext = &cbc_ci;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
    } else {
        sci.borderColor = uses_border ? tegra::PickStandardBorderColor(bc_f)
                                      : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (ctx_->has_sampler_minmax && (red_raw == 1u || red_raw == 2u) && !cmp_en) {
        red_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        red_ci.pNext = pnext;
        red_ci.reductionMode = (red_raw == 1u) ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        pnext = &red_ci;
    }
    sci.pNext = pnext;

    VkSampler s = VK_NULL_HANDLE;
    if (ctx_->CreateSampler(ctx_->device, &sci, nullptr, &s) != VK_SUCCESS) {
        return sampler_;
    }
    if (sci.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) ++custom_border_count_;
    const int32_t new_idx = static_cast<int32_t>(samplers_.size());
    samplers_.push_back({klo, khi, {bc[0], bc[1], bc[2], bc[3]}, s});
    while (sampler_hash_[slot] >= 0) slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    sampler_hash_[slot] = new_idx;
    return s;
}

bool TextureCache::Ensure2dArrayView(const CachedTexture* tex) {
    if (!ctx_ || !ctx_->device || !tex) return false;
    if (tex->view_2d_array != VK_NULL_HANDLE) return true;
    if (tex < entries_.data() || tex >= entries_.data() + entries_.size()) return false;
    const size_t idx = static_cast<size_t>(tex - entries_.data());
    if (idx >= views_.size() || tex->image == VK_NULL_HANDLE) return false;
    const auto& v = views_[idx];
    if (v.type != static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D)) return false;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex->image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = v.format;
    ivci.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                       static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
    ivci.subresourceRange = {v.aspect, v.base_mip, v.view_mips, 0u, v.layers};
    return ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &tex->view_2d_array) == VK_SUCCESS;
}

void TextureCache::WriteDescriptor(const CachedTexture& tex, void* dst_desc_ptr, VkSampler sampler,
                                   bool as_2d_array) const {
    VkDescriptorImageInfo dii{};
    dii.sampler = (sampler != VK_NULL_HANDLE) ? sampler : sampler_;
    dii.imageView = (as_2d_array && tex.view_2d_array != VK_NULL_HANDLE) ? tex.view_2d_array : tex.view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorGetInfoEXT dgi{};
    dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dgi.data.pCombinedImageSampler = &dii;
    ctx_->GetDescriptorEXT(ctx_->device, &dgi, ctx_->desc_buf_props.combinedImageSamplerDescriptorSize, dst_desc_ptr);
}

} // namespace mariachii::gpu
