// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "gpu/astc_gpu_shaders.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace mariachii::gpu {

bool TextureCache::InitGpuAstc(VkPipelineCache pipeline_cache) {
    if (!ctx_ || !ctx_->device || !ctx_->CreateComputePipelines || !ctx_->CmdDispatch ||
        !ctx_->CmdPushConstants || !ctx_->CmdBindDescriptorBuffersEXT ||
        !ctx_->CmdSetDescriptorBufferOffsetsEXT || !ctx_->GetDescriptorEXT ||
        !ctx_->GetDescriptorSetLayoutSizeEXT || !ctx_->GetDescriptorSetLayoutBindingOffsetEXT ||
        !ctx_->CmdCopyImage) {
        return false;
    }
    if (!astc_desc_buf_.Init(ctx_, 16ull * 1024 * 1024,
                             VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
                             /*demand_sparse=*/true)) {
        ShutdownGpuAstc();
        return false;
    }
    // Compressed blocks, RGBA8 atlas and a direct RGBA16 transfer range.
    {
        VkDescriptorSetLayoutBinding b[3]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        b[2] = b[0];
        b[2].binding = 2;
        dci.bindingCount = 3; dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &astc_dsl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, astc_dsl_, &astc_dset_size_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, astc_dsl_, 0, &astc_off_b0_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, astc_dsl_, 1, &astc_off_b1_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, astc_dsl_, 2, &astc_off_b2_);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48u};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &astc_dsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &astc_pl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      sizeof(kAstcDecoderSpv), kAstcDecoderSpv};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = astc_pl_;
        const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, pipeline_cache, 1, &cpci, nullptr, &astc_pipe_);
        ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
        if (vr != VK_SUCCESS || astc_pipe_ == VK_NULL_HANDLE) {
            ShutdownGpuAstc(); return false;
        }
    }
    // 4. BC3 encoder pipeline (b0=STORAGE_IMAGE, b1=STORAGE_BUFFER, 44B push constants)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 2; dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &bc3_dsl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, bc3_dsl_, &bc3_dset_size_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bc3_dsl_, 0, &bc3_off_b0_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bc3_dsl_, 1, &bc3_off_b1_);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 44u};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &bc3_dsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &bc3_pl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      sizeof(kBcEncoderSpv), kBcEncoderSpv};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = bc3_pl_;
        const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, pipeline_cache, 1, &cpci, nullptr, &bc3_pipe_);
        ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
        if (vr != VK_SUCCESS || bc3_pipe_ == VK_NULL_HANDLE) {
            ShutdownGpuAstc(); return false;
        }
    }
    const size_t raw_sz = static_cast<size_t>(astc_dset_size_ > bc3_dset_size_ ? astc_dset_size_ : bc3_dset_size_);
    const size_t align = ctx_->desc_buf_props.descriptorBufferOffsetAlignment > 64u
                             ? static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment)
                             : 64u;
    astc_dset_stride_ = (raw_sz + align - 1u) & ~(align - 1u);
    if (astc_dset_stride_ < 256u) astc_dset_stride_ = 256u;

    astc_desc_buf_.Reset();
    void* b_cpu = nullptr;
    uint64_t b_va = 0;
    if (!astc_desc_buf_.Allocate(astc_dset_stride_, astc_dset_stride_, &b_cpu, &b_va)) {
        ShutdownGpuAstc();
        return false;
    }
    bc3_static_desc_off_ = b_va - astc_desc_buf_.GpuBase();
    if (!AllocateAstcWorkspace()) {
        ShutdownGpuAstc();
        return false;
    }
    astc_jobs_.reserve(256);
    astc_pending_finalize_.reserve(64);
    astc_copy_scratch_.reserve(256);
    astc_barrier_scratch_.reserve(64);
    ResetAstcBatchState();
    astc_scratch_init_ = false;
    gpu_astc_ready_ = true;
    return true;
}

void TextureCache::ShutdownGpuAstc() {
    gpu_astc_ready_ = false;
    astc_scratch_init_ = false;
    ResetAstcBatchState();
    astc_desc_buf_.Shutdown();
    FreeAstcWorkspace();
    astc_workspace_claimed_ = false;
    astc_last_used_frame_ = 0u;
    if (ctx_ && ctx_->device) {
        if (astc_pipe_) { ctx_->DestroyPipeline(ctx_->device, astc_pipe_, nullptr); astc_pipe_ = VK_NULL_HANDLE; }
        if (astc_pl_) { ctx_->DestroyPipelineLayout(ctx_->device, astc_pl_, nullptr); astc_pl_ = VK_NULL_HANDLE; }
        if (astc_dsl_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, astc_dsl_, nullptr); astc_dsl_ = VK_NULL_HANDLE; }
        if (bc3_pipe_) { ctx_->DestroyPipeline(ctx_->device, bc3_pipe_, nullptr); bc3_pipe_ = VK_NULL_HANDLE; }
        if (bc3_pl_) { ctx_->DestroyPipelineLayout(ctx_->device, bc3_pl_, nullptr); bc3_pl_ = VK_NULL_HANDLE; }
        if (bc3_dsl_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, bc3_dsl_, nullptr); bc3_dsl_ = VK_NULL_HANDLE; }
    }
}

// The resolver owns both the prewarmed workspace and the descriptor at offset zero.
// Release the ~85 MiB atlas either before its first use or once all queued ASTC
// batches have been idle for >= 4 frames (>= 2x kFramesInFlight, fence-safe).
// ClaimAstcWorkspace() transparently reallocates it on the next ASTC upload.
bool TextureCache::ReleaseUnusedAstcWorkspace() {
    if (!gpu_astc_ready_ || !astc_scratch_mem_) return false;
    if (astc_workspace_claimed_) {
        if (!astc_jobs_.empty() || !astc_pending_finalize_.empty() ||
            cur_frame_ < astc_last_used_frame_ + 4u) {
            return false;
        }
    }
    FreeAstcWorkspace();
    astc_workspace_claimed_ = false;
    return true;
}

bool TextureCache::ClaimAstcWorkspace() {
    if (!gpu_astc_ready_) return false;
    if (!astc_scratch_mem_ && !AllocateAstcWorkspace()) return false;
    astc_workspace_claimed_ = true;
    astc_last_used_frame_ = cur_frame_;
    return true;
}

void TextureCache::FreeAstcWorkspace() {
    astc_simg_desc_sz_ = 0;
    astc_scratch_init_ = false;
    if (ctx_ && ctx_->device) {
        if (bc3_scratch_buf_) { ctx_->DestroyBuffer(ctx_->device, bc3_scratch_buf_, nullptr); bc3_scratch_buf_ = VK_NULL_HANDLE; }
        if (bc3_scratch_mem_) { ctx_->FreeMemory(ctx_->device, bc3_scratch_mem_, nullptr); bc3_scratch_mem_ = VK_NULL_HANDLE; }
        bc3_scratch_va_ = 0;
        if (astc_scratch_view_) { ctx_->DestroyImageView(ctx_->device, astc_scratch_view_, nullptr); astc_scratch_view_ = VK_NULL_HANDLE; }
        if (astc_scratch_img_) { ctx_->DestroyImage(ctx_->device, astc_scratch_img_, nullptr); astc_scratch_img_ = VK_NULL_HANDLE; }
        if (astc_scratch_mem_) { ctx_->FreeMemory(ctx_->device, astc_scratch_mem_, nullptr); astc_scratch_mem_ = VK_NULL_HANDLE; }
    }
    astc_scratch_bytes_ = 0;
    SyncMemoryAccount();
}

bool TextureCache::AllocateAstcWorkspace() {
    // 4128x4128x1 R8G8B8A8_UNORM batched scratch atlas (stays permanently in GENERAL layout)
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {kAstcAtlasW, kAstcAtlasH, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &astc_scratch_img_) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, astc_scratch_img_, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) { FreeAstcWorkspace(); return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &astc_scratch_mem_) != VK_SUCCESS ||
        ctx_->BindImageMemory(ctx_->device, astc_scratch_img_, astc_scratch_mem_, 0) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    astc_scratch_bytes_ += static_cast<size_t>(req.size);
    SyncMemoryAccount();
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = astc_scratch_img_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &astc_scratch_view_) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    // BC3 output scratch buffer.
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = kBc3ScratchBytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (ctx_->CreateBuffer(ctx_->device, &bci, nullptr, &bc3_scratch_buf_) != VK_SUCCESS) {
            FreeAstcWorkspace();
            return false;
        }
        VkMemoryRequirements breq{};
        ctx_->GetBufferMemoryRequirements(ctx_->device, bc3_scratch_buf_, &breq);
        const uint32_t bmt = ctx_->FindMemoryType(breq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (bmt == UINT32_MAX) { FreeAstcWorkspace(); return false; }
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, breq.size, bmt};
        if (ctx_->AllocateMemory(ctx_->device, &bmai, nullptr, &bc3_scratch_mem_) != VK_SUCCESS ||
            ctx_->BindBufferMemory(ctx_->device, bc3_scratch_buf_, bc3_scratch_mem_, 0) != VK_SUCCESS) {
            FreeAstcWorkspace();
            return false;
        }
        astc_scratch_bytes_ += static_cast<size_t>(breq.size);
        SyncMemoryAccount();
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, bc3_scratch_buf_};
        bc3_scratch_va_ = ctx_->GetBufferDeviceAddress(ctx_->device, &bdai);
        if (bc3_scratch_va_ == 0) { FreeAstcWorkspace(); return false; }
    }
    // Pre-cache the constant scratch storage-image descriptor and the static BC3 descriptor at offset 0.
    const size_t simg_dsz = ctx_->desc_buf_props.storageImageDescriptorSize;
    const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    if (simg_dsz <= sizeof(astc_simg_desc_)) {
        VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorGetInfoEXT gi1{};
        gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        gi1.data.pStorageImage = &simg_ii;
        ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, astc_simg_desc_);
        astc_simg_desc_sz_ = simg_dsz;
    }
    auto* bp = astc_desc_buf_.MappedBase() + bc3_static_desc_off_;
    if (astc_simg_desc_sz_ == simg_dsz) {
        std::memcpy(bp + bc3_off_b0_, astc_simg_desc_, simg_dsz);
    } else {
        VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorGetInfoEXT gi1{};
        gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        gi1.data.pStorageImage = &simg_ii;
        ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, bp + bc3_off_b0_);
    }
    VkDescriptorAddressInfoEXT bc_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr,
                                     bc3_scratch_va_, kBc3ScratchBytes, VK_FORMAT_UNDEFINED};
    VkDescriptorGetInfoEXT gi2{};
    gi2.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    gi2.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gi2.data.pStorageBuffer = &bc_ai;
    ctx_->GetDescriptorEXT(ctx_->device, &gi2, ssbo_dsz, bp + bc3_off_b1_);
    astc_desc_buf_.FlushCpuRange(bc3_static_desc_off_, astc_dset_stride_);
    return true;
}

void TextureCache::QueueAstcMipLayers(VkCommandBuffer cb, uint64_t src_va, size_t m_slice,
                                      uint32_t block_w, uint32_t block_h,
                                      uint32_t mw, uint32_t mh, uint32_t mbw, uint32_t mbh,
                                      VkImage dst_image, uint32_t dst_mip,
                                      uint32_t base_layer, uint32_t layer_count, bool as_bc3, bool srgb, bool wide,
                                      VkOffset3D image_offset) {
    if (!gpu_astc_ready_ || layer_count == 0u) return;
    uint32_t tile_w = ((mbw * block_w) + 15u) & ~15u;
    uint32_t tile_h = ((mbh * block_h) + 15u) & ~15u;
    if (tile_w == 0u) tile_w = 16u;
    if (tile_h == 0u) tile_h = 16u;
    if (tile_w > kAstcAtlasW) tile_w = kAstcAtlasW;
    if (tile_h > kAstcAtlasH) tile_h = kAstcAtlasH;

    const uint32_t max_cols = (kAstcAtlasW / tile_w > 0u) ? (kAstcAtlasW / tile_w) : 1u;
    const uint32_t max_rows = (kAstcAtlasH / tile_h > 0u) ? (kAstcAtlasH / tile_h) : 1u;
    const uint32_t max_atlas_layers = max_cols * max_rows;
    const uint32_t bc_bx = (mw + 3u) >> 2;
    const uint32_t bc_by = (mh + 3u) >> 2;
    // Raw linear output and BC3 share the transfer arena, with disjoint offsets.
    const size_t transfer_slice = wide ? size_t(mw)*mh*8u : as_bc3 ? size_t(bc_bx)*bc_by*16u : 0;
    const uint32_t max_bc3_layers = transfer_slice ?
        static_cast<uint32_t>(kBc3ScratchBytes / transfer_slice) : UINT32_MAX;
    uint32_t max_chunk = (max_atlas_layers < max_bc3_layers) ? max_atlas_layers : max_bc3_layers;
    if (max_chunk == 0u) max_chunk = 1u;

    uint32_t off = 0u;
    while (off < layer_count) {
        const uint32_t rem = layer_count - off;
        const uint32_t chunk = (rem < max_chunk) ? rem : max_chunk;
        const uint32_t grid_cols = (chunk < max_cols) ? chunk : max_cols;
        const uint32_t grid_rows = (chunk + grid_cols - 1u) / grid_cols;
        const uint32_t need_w = grid_cols * tile_w;
        const uint32_t need_h = grid_rows * tile_h;
        const uint32_t bc3_bytes = static_cast<uint32_t>(transfer_slice * chunk);

        if (astc_jobs_.size() >= 2048u) {
            FlushAstcBatch(cb);
        }
        uint32_t bc3_aligned = (bc3_cursor_ + 15u) & ~15u;
        if (transfer_slice && bc3_aligned + bc3_bytes > kBc3ScratchBytes) {
            FlushAstcBatch(cb);
            bc3_aligned = 0u;
        }
        uint32_t place_x = 0u;
        uint32_t place_y = 0u;
        if (atlas_x_ + need_w <= kAstcAtlasW &&
            atlas_y_ + (need_h > atlas_row_h_ ? need_h : atlas_row_h_) <= kAstcAtlasH) {
            place_x = atlas_x_;
            place_y = atlas_y_;
            atlas_x_ += need_w;
            if (need_h > atlas_row_h_) atlas_row_h_ = need_h;
        } else if (atlas_y_ + atlas_row_h_ + need_h <= kAstcAtlasH) {
            atlas_y_ += atlas_row_h_;
            place_x = 0u;
            place_y = atlas_y_;
            atlas_x_ = need_w;
            atlas_row_h_ = need_h;
        } else {
            FlushAstcBatch(cb);
            bc3_aligned = 0u;
            place_x = 0u;
            place_y = 0u;
            atlas_x_ = need_w;
            atlas_row_h_ = need_h;
        }
        if (transfer_slice) {
            bc3_cursor_ = bc3_aligned + bc3_bytes;
        }

        AstcJob job{};
        job.src_va = src_va + static_cast<uint64_t>(off) * m_slice;
        job.src_bytes = static_cast<size_t>(chunk) * m_slice;
        job.block_w = block_w;
        job.block_h = block_h;
        job.mbw = mbw;
        job.mbh = mbh;
        job.image_offset = image_offset;
        job.dst_x = place_x;
        job.dst_y = place_y;
        job.tile_pitch_x = tile_w;
        job.tile_pitch_y = tile_h;
        job.grid_cols = grid_cols;
        job.layer_count = chunk;
        job.dst_image = dst_image;
        job.dst_mip = dst_mip;
        job.dst_base_layer = base_layer + off;
        job.mw = mw;
        job.mh = mh;
        job.as_bc3 = as_bc3;
        job.srgb = srgb;
        job.wide = wide;
        job.bc3_off = bc3_aligned;
        astc_jobs_.push_back(job);
        off += chunk;
    }
}

void TextureCache::FlushAstcBatch(VkCommandBuffer cb) {
    if (!gpu_astc_ready_ || (astc_jobs_.empty() && astc_pending_finalize_.empty())) return;
    if (!astc_jobs_.empty()) {
        VkDescriptorBufferBindingInfoEXT dbbi{};
        dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
        dbbi.address = astc_desc_buf_.GpuBase();
        dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                     VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        ctx_->CmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
        if (!astc_scratch_init_) {
            VkImageMemoryBarrier s_init{};
            s_init.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            s_init.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            s_init.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            s_init.image = astc_scratch_img_;
            s_init.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
            s_init.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &s_init);
            astc_scratch_init_ = true;
        }

        const uint32_t buf_idx = 0u;
        const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
        const size_t simg_dsz = ctx_->desc_buf_props.storageImageDescriptorSize;
        bool any_bc3 = false;
        bool any_raw_img = false;
        bool any_wide = false;

        // Phase 1: Decode ALL queued ASTC mips/layers across textures in parallel (ZERO barriers between dispatches!)
        ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, astc_pipe_);
        for (const auto& j : astc_jobs_) {
            if (j.as_bc3) any_bc3 = true;
            else if (j.wide) any_wide = true;
            else any_raw_img = true;

            void* d_cpu = nullptr;
            uint64_t d_va = 0;
            if (!astc_desc_buf_.Allocate(astc_dset_stride_, astc_dset_stride_, &d_cpu, &d_va)) {
                continue;
            }
            auto* dp = static_cast<uint8_t*>(d_cpu);
            VkDescriptorAddressInfoEXT ssbo_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr,
                                               j.src_va, j.src_bytes, VK_FORMAT_UNDEFINED};
            VkDescriptorGetInfoEXT gi0{};
            gi0.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi0.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi0.data.pStorageBuffer = &ssbo_ai;
            ctx_->GetDescriptorEXT(ctx_->device, &gi0, ssbo_dsz, dp + astc_off_b0_);

            if (astc_simg_desc_sz_ == simg_dsz) {
                std::memcpy(dp + astc_off_b1_, astc_simg_desc_, simg_dsz);
            } else {
                VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorGetInfoEXT gi1{};
                gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                gi1.data.pStorageImage = &simg_ii;
                ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, dp + astc_off_b1_);
            }

            const VkDeviceSize d_off = d_va - astc_desc_buf_.GpuBase();
            ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, astc_pl_, 0, 1, &buf_idx, &d_off);
            std::memcpy(dp + astc_off_b2_, astc_desc_buf_.MappedBase() + bc3_static_desc_off_ + bc3_off_b1_,
                        ssbo_dsz);
            astc_desc_buf_.FlushCpuRangeNoFence(static_cast<size_t>(d_off), astc_dset_stride_);
            const uint32_t pc_astc[12] = {
                j.block_w, j.block_h, j.bc3_off >> 3, j.mbw,
                j.dst_x, j.mbh, j.dst_y, j.mw | (j.mh << 16),
                j.tile_pitch_x, j.tile_pitch_y, j.grid_cols, uint32_t(j.srgb) | (uint32_t(j.wide) << 1)
            };
            ctx_->CmdPushConstants(cb, astc_pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_astc), pc_astc);
            ctx_->CmdDispatch(cb, (j.mbw + 7u) >> 3, (j.mbh + 7u) >> 3, j.layer_count);
        }
        astc_desc_buf_.FlushCpuFence();

        // Single barrier after ALL ASTC decodes in the entire atlas!
        // Scope the barrier to astc_scratch_img_ (and bc3_scratch_buf_ for wide HDR ASTC) so RADV
        // sees an L2-coherent single-sample storage image and skips a full L2 writeback/invalidate.
        {
            VkPipelineStageFlags dst_stage = 0;
            VkAccessFlags img_dst_access = 0;
            if (any_bc3) {
                dst_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                img_dst_access |= VK_ACCESS_SHADER_READ_BIT;
            }
            if (any_raw_img) {
                dst_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                img_dst_access |= VK_ACCESS_TRANSFER_READ_BIT;
            }
            if (any_wide) {
                dst_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            }
            VkImageMemoryBarrier imb0{};
            uint32_t imb_cnt = 0;
            if (any_bc3 || any_raw_img) {
                imb0.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb0.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                imb0.dstAccessMask = img_dst_access;
                imb0.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb0.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb0.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb0.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb0.image = astc_scratch_img_;
                imb0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                imb_cnt = 1;
            }
            VkBufferMemoryBarrier bmb0{};
            uint32_t bmb_cnt = 0;
            if (any_wide) {
                bmb0.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                bmb0.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                bmb0.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bmb0.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bmb0.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bmb0.buffer = bc3_scratch_buf_;
                bmb0.offset = 0;
                bmb0.size = VK_WHOLE_SIZE;
                bmb_cnt = 1;
            }
            if (dst_stage != 0) {
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage,
                                         0, 0, nullptr, bmb_cnt, bmb_cnt ? &bmb0 : nullptr,
                                         imb_cnt, imb_cnt ? &imb0 : nullptr);
            }
        }

        // Phase 2: Encode ALL BC3 jobs in parallel using our ONE static BC3 descriptor (ZERO per-job descriptors!)
        if (any_bc3) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bc3_pipe_);
            ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bc3_pl_, 0, 1,
                                                   &buf_idx, &bc3_static_desc_off_);
            for (const auto& j : astc_jobs_) {
                if (!j.as_bc3) continue;
                const uint32_t bc_bx = (j.mw + 3u) >> 2;
                const uint32_t bc_by = (j.mh + 3u) >> 2;
                const uint32_t pc_bc3[11] = {
                    bc_bx, bc_by, j.mw, j.mh, 1u, j.bc3_off >> 3,
                    j.dst_x, j.dst_y, j.tile_pitch_x, j.tile_pitch_y, j.grid_cols
                };
                ctx_->CmdPushConstants(cb, bc3_pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_bc3), pc_bc3);
                ctx_->CmdDispatch(cb, (bc_bx + 7u) >> 3, (bc_by + 7u) >> 3, j.layer_count);
            }
            VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &mb1, 0, nullptr, 0, nullptr);
        }

        // Copy disjoint transfer ranges for one image in a single command.
        for (size_t i = 0; i < astc_jobs_.size();) {
            const auto& j = astc_jobs_[i];
            if (j.as_bc3 || j.wide) {
                VkBufferImageCopy regions[16];
                uint32_t count = 0;
                do {
                    const auto& tile = astc_jobs_[i++];
                    auto& region = regions[count++];
                    region.bufferOffset = tile.bc3_off;
                    region.bufferRowLength = region.bufferImageHeight = 0;
                    region.imageOffset = tile.image_offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, tile.dst_mip,
                                               tile.dst_base_layer, tile.layer_count};
                    region.imageExtent = {tile.mw, tile.mh, 1u};
                } while (count < 16 && i < astc_jobs_.size() &&
                         (astc_jobs_[i].as_bc3 || astc_jobs_[i].wide) && astc_jobs_[i].dst_image == j.dst_image);
                ctx_->CmdCopyBufferToImage(cb, bc3_scratch_buf_, j.dst_image,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions);
            } else {
                ++i;
                astc_copy_scratch_.clear();
                astc_copy_scratch_.reserve(j.layer_count);
                const uint32_t gcols = (j.grid_cols > 0u) ? j.grid_cols : 1u;
                for (uint32_t k = 0u; k < j.layer_count; ++k) {
                    const uint32_t col = k % gcols;
                    const uint32_t row = k / gcols;
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.srcOffset = {static_cast<int32_t>(j.dst_x + col * j.tile_pitch_x),
                                    static_cast<int32_t>(j.dst_y + row * j.tile_pitch_y), 0};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j.dst_mip, j.dst_base_layer + k, 1u};
                    ic.dstOffset = j.image_offset;
                    ic.extent = {j.mw, j.mh, 1u};
                    astc_copy_scratch_.push_back(ic);
                }
                ctx_->CmdCopyImage(cb, astc_scratch_img_, VK_IMAGE_LAYOUT_GENERAL,
                                   j.dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(astc_copy_scratch_.size()), astc_copy_scratch_.data());
            }
        }
    }

    // Phase 4: Single combined barrier to allow scratch reuse by next batch/frame + finalize completed destination images!
    astc_barrier_scratch_.clear();
    for (const auto& f : astc_pending_finalize_) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.image = f.image;
        b.subresourceRange = {f.aspect, f.base_mip, f.mip_count, f.base_layer, f.layer_count};
        astc_barrier_scratch_.push_back(b);
    }
    VkMemoryBarrier mb_reuse{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT};
    const bool has_jobs = !astc_jobs_.empty();
    ctx_->CmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,
                             has_jobs ? 1u : 0u, has_jobs ? &mb_reuse : nullptr,
                             0, nullptr,
                             static_cast<uint32_t>(astc_barrier_scratch_.size()),
                             astc_barrier_scratch_.empty() ? nullptr : astc_barrier_scratch_.data());
    if (has_jobs || !astc_pending_finalize_.empty()) {
        astc_last_used_frame_ = cur_frame_;
    }
    ResetAstcBatchState();
}

} // namespace mariachii::gpu
