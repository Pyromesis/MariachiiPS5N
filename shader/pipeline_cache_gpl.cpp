// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#include "shader/pipeline_cache_internal.h"

namespace mariachii::shader {

using namespace pipeline_cache_detail;

namespace {
struct GplHash128 {
    uint64_t k0 = 0xCBF29CE484222325ull;
    uint64_t k1 = 0x9E3779B97F4A7C15ull;
    void MixBytes(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        while (i + 8u <= len) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            k0 = (k0 ^ w) * 0x100000001B3ull;
            k1 = (k1 ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
            k1 ^= k1 >> 31;
            i += 8u;
        }
        while (i < len) {
            k0 = (k0 ^ p[i]) * 0x100000001B3ull;
            k1 = (k1 ^ (static_cast<uint64_t>(p[i]) + 0x9E3779B9ull)) * 0x94D049BB133111EBull;
            ++i;
        }
    }
    template <typename T>
    void MixPod(const T& v) { MixBytes(&v, sizeof(T)); }
};

} // namespace

void PipelineCache::DestroyGplCaches() {
    pthread_mutex_lock(&gpl_mtx_);
    if (ctx_ && ctx_->device) {
        for (auto& kv : gpl_vi_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_vs_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_fs_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_foi_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_mesh_cs_cache_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_layout_cache_) {
            if (kv.second) ctx_->DestroyPipelineLayout(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_single_layout_cache_) {
            if (kv.second) ctx_->DestroyPipelineLayout(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_dsl_cache_) {
            if (kv.second) ctx_->DestroyDescriptorSetLayout(ctx_->device, kv.second, nullptr);
        }
    }
    gpl_vi_libs_.clear();
    gpl_vs_libs_.clear();
    gpl_fs_libs_.clear();
    gpl_foi_libs_.clear();
    gpl_mesh_cs_cache_.clear();
    gpl_layout_cache_.clear();
    gpl_single_layout_cache_.clear();
    gpl_dsl_cache_.clear();
    gpl_inflight_vs_.clear();
    gpl_inflight_fs_.clear();
    gpl_inflight_cs_.clear();
    pthread_mutex_unlock(&gpl_mtx_);
}

VkDescriptorSetLayout PipelineCache::GetOrCreateCachedDsl(
    const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t stage_tag) const {
    GplHash128 h{};
    h.MixPod(stage_tag);
    const uint32_t cnt = static_cast<uint32_t>(bindings.size());
    h.MixPod(cnt);
    for (const auto& b : bindings) {
        h.MixPod(b.binding);
        h.MixPod(b.descriptorType);
        h.MixPod(b.descriptorCount);
        h.MixPod(b.stageFlags);
    }
    const GplKey128 key{h.k0, h.k1};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_dsl_cache_.find(key); it != gpl_dsl_cache_.end()) {
        const VkDescriptorSetLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = cnt;
    dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &dsl) == VK_SUCCESS && dsl != VK_NULL_HANDLE) {
        gpl_dsl_cache_.emplace(key, dsl);
    } else {
        dsl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return dsl;
}

VkPipelineLayout PipelineCache::GetOrCreateIndependentLayout(
    VkDescriptorSetLayout dsl0, VkDescriptorSetLayout dsl1, bool with_bindless_heap) const {
    const bool use_heap = with_bindless_heap && bindless_heap_dsl_ != VK_NULL_HANDLE;
    const LayoutPairKey key{dsl0, dsl1, use_heap};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_layout_cache_.find(key); it != gpl_layout_cache_.end()) {
        const VkPipelineLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkDescriptorSetLayout sets[3]{dsl0, dsl1, bindless_heap_dsl_};
    VkPushConstantRange pcr{VK_SHADER_STAGE_ALL_GRAPHICS, 0, 48u};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT;
    plci.setLayoutCount = use_heap ? 3u : 2u;
    plci.pSetLayouts = sets;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) == VK_SUCCESS && pl != VK_NULL_HANDLE) {
        gpl_layout_cache_.emplace(key, pl);
    } else {
        pl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return pl;
}

VkPipelineLayout PipelineCache::GetOrCreateSingleSetLayout(
    VkDescriptorSetLayout dsl, uint32_t push_bytes, VkShaderStageFlags push_stages,
    bool with_bindless_heap) const {
    const bool use_heap = with_bindless_heap && bindless_heap_dsl_ != VK_NULL_HANDLE &&
                          empty_set_dsl_ != VK_NULL_HANDLE;
    GplHash128 h{};
    h.MixPod(uint32_t{0x534C4159u});
    const uint64_t dsl_u = reinterpret_cast<uint64_t>(dsl);
    h.MixPod(dsl_u);
    h.MixPod(push_bytes);
    h.MixPod(push_stages);
    if (use_heap) h.MixPod(uint8_t{0xB2u});
    const GplKey128 key{h.k0, h.k1};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_single_layout_cache_.find(key); it != gpl_single_layout_cache_.end()) {
        const VkPipelineLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkDescriptorSetLayout sets[3]{dsl, empty_set_dsl_, bindless_heap_dsl_};
    VkPushConstantRange pcr{push_stages, 0u, push_bytes};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = use_heap ? 3u : 1u;
    plci.pSetLayouts = sets;
    plci.pushConstantRangeCount = push_bytes > 0u ? 1u : 0u;
    plci.pPushConstantRanges = push_bytes > 0u ? &pcr : nullptr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) == VK_SUCCESS && pl != VK_NULL_HANDLE) {
        gpl_single_layout_cache_.emplace(key, pl);
    } else {
        pl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return pl;
}

VkPipeline PipelineCache::GetOrCreateCachedMeshCompute(
    const std::vector<uint32_t>& spv, VkPipelineLayout layout, bool* out_transient_oom,
    bool allow_tier0, bool* out_used_tier0) const {
    if (out_used_tier0) *out_used_tier0 = false;
    if (spv.empty() || layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const bool use_sg32 = ctx_->has_subgroup_size_control &&
                          (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                          GplSpirvUsesSubgroup(spv);
    auto make_key = [&](uint8_t tier_tag) -> GplKey128 {
        GplHash128 h{};
        h.MixPod(uint32_t{0x4D435350u});
        const uint64_t pl_u = reinterpret_cast<uint64_t>(layout);
        h.MixPod(pl_u);
        h.MixPod(static_cast<uint8_t>((use_sg32 ? 1u : 0u) | (tier_tag ? 2u : 0u)));
        h.MixPod(static_cast<uint32_t>(spv.size()));
        h.MixBytes(spv.data(), spv.size() * sizeof(uint32_t));
        return {h.k0, h.k1};
    };
    const GplKey128 key_t1 = make_key(0u);
    const GplKey128 key_t0 = make_key(1u);
    const GplKey128 active_key = allow_tier0 ? key_t0 : key_t1;

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_mesh_cs_cache_.find(key_t1); it != gpl_mesh_cs_cache_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (allow_tier0) {
            if (auto it = gpl_mesh_cs_cache_.find(key_t0); it != gpl_mesh_cs_cache_.end()) {
                const VkPipeline out = it->second;
                pthread_mutex_unlock(&gpl_mtx_);
                if (out_used_tier0) *out_used_tier0 = true;
                return out;
            }
        }
        if (gpl_inflight_cs_.count(active_key) == 0u) {
            gpl_inflight_cs_.insert(active_key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    VkPipeline pipe = VK_NULL_HANDLE;
    bool used_tier0 = false;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &mod) == VK_SUCCESS && mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo m_sg32{};
        m_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        m_sg32.requiredSubgroupSize = 32u;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.pNext = use_sg32 ? &m_sg32 : nullptr;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = layout;
        ShaderArenaGuard arena;
        if (arena) {
            const VkResult r = CreateComputePipelineTiered(cpci, allow_tier0, &used_tier0, &pipe);
            arena.Finish();
            if (r != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(r)) *out_transient_oom = true;
                pipe = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        ctx_->DestroyShaderModule(ctx_->device, mod, nullptr);
    }

    const GplKey128 store_key = used_tier0 ? key_t0 : key_t1;
    VkPipeline ret = pipe;
    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_cs_.erase(active_key);
    if (pipe != VK_NULL_HANDLE) {
        auto [it, inserted] = gpl_mesh_cs_cache_.emplace(store_key, pipe);
        if (!inserted) {
            ret = it->second;
            ctx_->DestroyPipeline(ctx_->device, pipe, nullptr);
        }
    }
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    if (out_used_tier0 && ret != VK_NULL_HANDLE) *out_used_tier0 = used_tier0;
    return ret;
}

VkPipeline PipelineCache::GetOrCreateGplViLib(uint32_t topo_class, VkPrimitiveTopology vk_topo,
                                              bool* out_transient_oom) const {
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_vi_libs_.find(topo_class); it != gpl_vi_libs_.end()) {
        const VkPipeline out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
    lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
    lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = vk_topo;
    ia.primitiveRestartEnable = VK_FALSE;

    VkDynamicState dyn_states[3]{
        VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 3u;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &lib_ci;
    gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.pVertexInputState = nullptr;
    gpci.pInputAssemblyState = &ia;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline lib = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
    if (vr == VK_SUCCESS && lib != VK_NULL_HANDLE) {
        gpl_vi_libs_.emplace(topo_class, lib);
    } else {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        lib = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

VkPipeline PipelineCache::GetOrCreateGplVsLib(const std::vector<uint32_t>& vs_spirv,
                                              VkDescriptorSetLayout vs_dsl,
                                              VkPipelineLayout vs_layout,
                                              bool* out_transient_oom,
                                              bool allow_tier0,
                                              bool* out_used_tier0,
                                              bool with_bindless_heap,
                                              bool provoking_vertex_last) const {
    if (out_used_tier0) *out_used_tier0 = false;
    const bool use_prov_last = provoking_vertex_last && ctx_ != nullptr && ctx_->has_provoking_vertex_last;
    auto make_key = [&](uint8_t tier_tag) -> GplKey128 {
        GplHash128 h{};
        h.MixPod(uint32_t{0x56534C49u});
        const uint64_t dsl_u = reinterpret_cast<uint64_t>(vs_dsl);
        h.MixPod(dsl_u);
        if (with_bindless_heap) h.MixPod(uint8_t{0xB2u});
        if (use_prov_last) h.MixPod(uint8_t{0x5Au});
        if (tier_tag != 0u) h.MixPod(tier_tag);
        h.MixPod(static_cast<uint32_t>(vs_spirv.size()));
        h.MixBytes(vs_spirv.data(), vs_spirv.size() * sizeof(uint32_t));
        return {h.k0, h.k1};
    };
    const GplKey128 key_t1 = make_key(0u);
    const GplKey128 key_t0 = make_key(1u);
    const GplKey128 active_key = allow_tier0 ? key_t0 : key_t1;

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_vs_libs_.find(key_t1); it != gpl_vs_libs_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (allow_tier0) {
            if (auto it = gpl_vs_libs_.find(key_t0); it != gpl_vs_libs_.end()) {
                const VkPipeline out = it->second;
                pthread_mutex_unlock(&gpl_mtx_);
                if (out_used_tier0) *out_used_tier0 = true;
                return out;
            }
        }
        if (gpl_inflight_vs_.count(active_key) == 0u) {
            gpl_inflight_vs_.insert(active_key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    const uint64_t t0 = platform::NowNs();
    VkPipeline lib = VK_NULL_HANDLE;
    bool used_tier0 = false;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = vs_spirv.size() * sizeof(uint32_t);
    vsci.pCode = vs_spirv.data();
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) == VK_SUCCESS && vs_mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vs_mod;
        stage.pName = "main";

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv_ci{};
        pv_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT;
        pv_ci.provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        if (use_prov_last) rs.pNext = &pv_ci;
        rs.rasterizerDiscardEnable = VK_FALSE;
        rs.depthClampEnable = VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_FALSE;
        rs.lineWidth = 1.0f;

        VkDynamicState dyn_states[12]{
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
        };
        uint32_t dyn_cnt = 7u;
        if (ctx_->has_eds3_polygon_mode) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = dyn_cnt;
        dyn.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rend_pr{};
        rend_pr.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
        lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
        lib_ci.pNext = &rend_pr;
        lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &lib_ci;
        gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        gpci.stageCount = 1u;
        gpci.pStages = &stage;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pDynamicState = &dyn;
        gpci.layout = vs_layout;

        ShaderArenaGuard arena;
        if (arena) {
            const VkResult vr = CreateGraphicsPipelineTiered(gpci, allow_tier0, &used_tier0, &lib);
            arena.Finish();
            if (vr != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
                lib = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    }
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    if (lib != VK_NULL_HANDLE) {
        GlobalPsoTelemetry().gpl_vs_lib_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().gpl_vs_lib_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        if (elapsed_ns >= 15'000'000ull) {
            platform::Log("pipe_cache: slow gpl_vs %.2f ms (spv=%zu B, tier0=%u)",
                          static_cast<double>(elapsed_ns) / 1e6,
                          vs_spirv.size() * sizeof(uint32_t), used_tier0 ? 1u : 0u);
        }
#endif
    }

    const GplKey128 store_key = used_tier0 ? key_t0 : key_t1;
    VkPipeline ret = lib;
    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_vs_.erase(active_key);
    if (lib != VK_NULL_HANDLE) {
        auto [it, inserted] = gpl_vs_libs_.emplace(store_key, lib);
        if (!inserted) {
            ret = it->second;
            ctx_->DestroyPipeline(ctx_->device, lib, nullptr);
        }
    }
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    if (out_used_tier0 && ret != VK_NULL_HANDLE) *out_used_tier0 = used_tier0;
    return ret;
}

VkPipeline PipelineCache::GetOrCreateGplFsLib(const std::vector<uint32_t>& fs_spirv,
                                              bool has_fs, bool use_sg32,
                                              VkDescriptorSetLayout fs_dsl,
                                              VkPipelineLayout fs_layout,
                                              bool* out_transient_oom,
                                              bool allow_tier0,
                                              bool* out_used_tier0,
                                              bool with_bindless_heap,
                                              uint8_t msaa_samples) const {
    if (out_used_tier0) *out_used_tier0 = false;
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    auto make_key = [&](uint8_t tier_tag) -> GplKey128 {
        GplHash128 h{};
        h.MixPod(uint32_t{0x46534C49u});
        const uint64_t dsl_u = reinterpret_cast<uint64_t>(fs_dsl);
        h.MixPod(dsl_u);
        const uint8_t flags = (has_fs ? 1u : 0u) | (use_sg32 ? 2u : 0u) | (tier_tag ? 4u : 0u) |
                              (with_bindless_heap ? 8u : 0u);
        h.MixPod(flags);
        if (eff_samples > 1u) h.MixPod(eff_samples);
        if (has_fs) {
            h.MixPod(static_cast<uint32_t>(fs_spirv.size()));
            h.MixBytes(fs_spirv.data(), fs_spirv.size() * sizeof(uint32_t));
        }
        return {h.k0, h.k1};
    };
    const bool eff_allow_t0 = allow_tier0 && has_fs;
    const GplKey128 key_t1 = make_key(0u);
    const GplKey128 key_t0 = make_key(1u);
    const GplKey128 active_key = eff_allow_t0 ? key_t0 : key_t1;

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_fs_libs_.find(key_t1); it != gpl_fs_libs_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (eff_allow_t0) {
            if (auto it = gpl_fs_libs_.find(key_t0); it != gpl_fs_libs_.end()) {
                const VkPipeline out = it->second;
                pthread_mutex_unlock(&gpl_mtx_);
                if (out_used_tier0) *out_used_tier0 = true;
                return out;
            }
        }
        if (gpl_inflight_fs_.count(active_key) == 0u) {
            gpl_inflight_fs_.insert(active_key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    const uint64_t t0 = platform::NowNs();
    VkPipeline lib = VK_NULL_HANDLE;
    bool used_tier0 = false;
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    bool mod_ok = true;
    if (has_fs) {
        VkShaderModuleCreateInfo fsci{};
        fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        fsci.codeSize = fs_spirv.size() * sizeof(uint32_t);
        fsci.pCode = fs_spirv.data();
        mod_ok = (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) == VK_SUCCESS &&
                  fs_mod != VK_NULL_HANDLE);
    }
    if (mod_ok) {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
        fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        fs_sg32.requiredSubgroupSize = 32u;

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if (use_sg32) stage.pNext = &fs_sg32;
        stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stage.module = fs_mod;
        stage.pName = "main";

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = static_cast<VkSampleCountFlagBits>(eff_samples);
        ms.alphaToCoverageEnable = VK_FALSE;

        VkDynamicState dyn_states[8]{
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 8u;
        dyn.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rend_fs{};
        rend_fs.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
        lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
        lib_ci.pNext = &rend_fs;
        lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &lib_ci;
        gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        gpci.stageCount = has_fs ? 1u : 0u;
        gpci.pStages = has_fs ? &stage : nullptr;
        gpci.pDepthStencilState = &ds;
        gpci.pMultisampleState = &ms;
        gpci.pDynamicState = &dyn;
        gpci.layout = fs_layout;

        ShaderArenaGuard arena;
        if (arena) {
            const VkResult vr = CreateGraphicsPipelineTiered(gpci, eff_allow_t0, &used_tier0, &lib);
            arena.Finish();
            if (vr != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
                lib = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    }
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t0, elapsed_ns);
    if (lib != VK_NULL_HANDLE) {
        GlobalPsoTelemetry().gpl_fs_lib_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().gpl_fs_lib_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        if (elapsed_ns >= 15'000'000ull) {
            platform::Log("pipe_cache: slow gpl_fs %.2f ms (spv=%zu B, tier0=%u)",
                          static_cast<double>(elapsed_ns) / 1e6,
                          fs_spirv.size() * sizeof(uint32_t), used_tier0 ? 1u : 0u);
        }
#endif
    }

    const GplKey128 store_key = used_tier0 ? key_t0 : key_t1;
    VkPipeline ret = lib;
    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_fs_.erase(active_key);
    if (lib != VK_NULL_HANDLE) {
        auto [it, inserted] = gpl_fs_libs_.emplace(store_key, lib);
        if (!inserted) {
            ret = it->second;
            ctx_->DestroyPipeline(ctx_->device, lib, nullptr);
        }
    }
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    if (out_used_tier0 && ret != VK_NULL_HANDLE) *out_used_tier0 = used_tier0;
    return ret;
}

VkPipeline PipelineCache::GetOrCreateGplFoiLib(uint32_t att_cnt, const VkFormat* att_fmts,
                                               VkFormat eff_depth_fmt, bool* out_transient_oom,
                                               uint8_t msaa_samples) const {
    const uint8_t eff_samples = (msaa_samples == 2u || msaa_samples == 4u || msaa_samples == 8u) ? msaa_samples : 1u;
    GplHash128 h{};
    h.MixPod(uint32_t{0x464F494Cu});
    h.MixPod(att_cnt);
    h.MixPod(eff_depth_fmt);
    if (eff_samples > 1u) h.MixPod(eff_samples);
    for (uint32_t ai = 0; ai < att_cnt; ++ai) h.MixPod(att_fmts[ai]);
    const GplKey128 key{h.k0, h.k1};

    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_foi_libs_.find(key); it != gpl_foi_libs_.end()) {
        const VkPipeline out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = static_cast<VkSampleCountFlagBits>(eff_samples);
    ms.alphaToCoverageEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cbas[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        cbas[ai].blendEnable = VK_FALSE;
        cbas[ai].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[ai].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[ai].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[ai].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[ai].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[ai].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[ai].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;

    VkDynamicState dyn_states[8]{VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    uint32_t dyn_cnt = 1u;
    if (att_cnt > 0u) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    }
    dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    if (ctx_->has_eds3_logic_op_enable) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = att_cnt;
    rend_ci.pColorAttachmentFormats = att_cnt > 0u ? att_fmts : nullptr;
    rend_ci.depthAttachmentFormat = eff_depth_fmt;
    rend_ci.stencilAttachmentFormat =
        (eff_depth_fmt == VK_FORMAT_D16_UNORM || eff_depth_fmt == VK_FORMAT_D32_SFLOAT)
            ? VK_FORMAT_UNDEFINED : eff_depth_fmt;

    VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
    lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
    lib_ci.pNext = &rend_ci;
    lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &lib_ci;
    gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline lib = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
    if (vr == VK_SUCCESS && lib != VK_NULL_HANDLE) {
        gpl_foi_libs_.emplace(key, lib);
        GlobalPsoTelemetry().gpl_foi_lib_n.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        lib = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

bool PipelineCache::BuildSwitch2GplPipeline(uint64_t key, uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                            const Switch2GraphicsSpirvPair& pair, uint32_t topology,
                                            uint32_t att_cnt, const VkFormat* att_fmts, VkFormat eff_depth_fmt,
                                            CompiledPipeline* out_cp, bool* out_transient_oom,
                                            bool allow_tier0,
                                            bool provoking_vertex_last,
                                            uint8_t msaa_samples) const {
    const bool has_fs = !pair.fs_spirv.empty();
    std::vector<VkDescriptorSetLayoutBinding> vs_vk_b;
    std::vector<VkDescriptorSetLayoutBinding> fs_vk_b;
    vs_vk_b.reserve(pair.bindings.size());
    fs_vk_b.reserve(pair.bindings.size());
    for (const auto& b : pair.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if ((b.stage_mask & 2u) != 0u) {
            vb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            fs_vk_b.push_back(vb);
        } else {
            vb.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            vs_vk_b.push_back(vb);
        }
    }
    const VkDescriptorSetLayout vs_dsl = GetOrCreateCachedDsl(vs_vk_b, 1u);
    const VkDescriptorSetLayout fs_dsl = GetOrCreateCachedDsl(fs_vk_b, 2u);
    if (vs_dsl == VK_NULL_HANDLE || fs_dsl == VK_NULL_HANDLE) return false;

    const bool with_heap = (pair.uses_bindless_tic_heap ||
                            SpirvUsesDescriptorSet2(pair.vs_spirv) ||
                            SpirvUsesDescriptorSet2(pair.fs_spirv)) &&
                           bindless_heap_dsl_ != VK_NULL_HANDLE;
    const VkPipelineLayout vs_layout = GetOrCreateIndependentLayout(vs_dsl, VK_NULL_HANDLE, with_heap);
    const VkPipelineLayout fs_layout = GetOrCreateIndependentLayout(VK_NULL_HANDLE, fs_dsl, with_heap);
    const VkPipelineLayout comb_layout = GetOrCreateIndependentLayout(vs_dsl, fs_dsl, with_heap);
    if (vs_layout == VK_NULL_HANDLE || fs_layout == VK_NULL_HANDLE || comb_layout == VK_NULL_HANDLE) return false;

    const bool is_line = (topology == 1u || topology == 3u || topology == 10u || topology == 11u);
    // GPL is only used when !has_tess: clamp PATCH_LIST (14) to TRIANGLE_LIST (VUID 00430/08889).
    const uint32_t topo_class = (topology == 0u) ? 2u : (is_line ? 1u : 0u);
    const VkPrimitiveTopology vk_topo =
        (topology == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                         : (is_line ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                    : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

    const VkPipeline vi_lib = GetOrCreateGplViLib(topo_class, vk_topo, out_transient_oom);
    if (vi_lib == VK_NULL_HANDLE) return false;

    bool vs_t0 = false, fs_t0 = false;
    const VkPipeline vs_lib = GetOrCreateGplVsLib(pair.vs_spirv, vs_dsl, vs_layout, out_transient_oom, allow_tier0, &vs_t0, with_heap, provoking_vertex_last);
    if (vs_lib == VK_NULL_HANDLE) return false;

    const bool fs_use_sg32 = has_fs && ctx_->has_subgroup_size_control &&
                             (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                             GplSpirvUsesSubgroup(pair.fs_spirv);
    const VkPipeline fs_lib = GetOrCreateGplFsLib(pair.fs_spirv, has_fs, fs_use_sg32, fs_dsl, fs_layout, out_transient_oom, allow_tier0, &fs_t0, with_heap, msaa_samples);
    if (fs_lib == VK_NULL_HANDLE) return false;

    const VkPipeline foi_lib = GetOrCreateGplFoiLib(att_cnt, att_fmts, eff_depth_fmt, out_transient_oom, msaa_samples);
    if (foi_lib == VK_NULL_HANDLE) return false;

    const uint64_t t_link0 = platform::NowNs();
    VkPipeline libs[4]{vi_lib, vs_lib, fs_lib, foi_lib};
    VkPipelineLibraryCreateInfoKHR link_ci{};
    link_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
    link_ci.libraryCount = 4u;
    link_ci.pLibraries = libs;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &link_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.layout = comb_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe);
    const uint64_t link_ns = platform::NowNs() - t_link0;
    compile_ns_.fetch_add(link_ns, std::memory_order_relaxed);
    RecordWorkerCompileEffort(t_link0, link_ns);
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        platform::Log("pipe_cache: GPL fast-link failed: %d (vs=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }
    GlobalPsoTelemetry().gpl_link_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gpl_link_ns.fetch_add(link_ns, std::memory_order_relaxed);

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = comb_layout;
    cp.desc_layout = vs_dsl;
    cp.desc_layout_fs = fs_dsl;
    cp.owns_layouts = false;
    cp.uses_split_sets = true;
    cp.is_tier0 = vs_t0 || fs_t0;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.radv_aco_us = static_cast<double>(link_ns) / 1000.0;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
    cp.pipeline_id = 0;
    cp.bindings = pair.bindings;
    cp.handle_programs = pair.handle_programs;
    cp.cbuf_need_mask[0] = pair.vs_cbuf_mask;
    cp.cbuf_need_mask[1] = pair.fs_cbuf_mask;
    cp.cbuf_need_mask[2] = pair.gs_cbuf_mask;
    cp.cbuf_need_mask[3] = 0u;
    cp.cbuf_need_mask[4] = 0u;
    std::memcpy(cp.cbuf_need_sizes[0], pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[1], pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[2], pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
    std::memset(cp.cbuf_need_sizes[3], 0, sizeof(cp.cbuf_need_sizes[3]));
    std::memset(cp.cbuf_need_sizes[4], 0, sizeof(cp.cbuf_need_sizes[4]));
    cp.uses_render_area = pair.uses_render_area;
    cp.uses_rescaling = pair.uses_rescaling;
    cp.uses_bindless_tic_heap = with_heap;
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = false;
    cp.uses_vertex_id = false;
    {
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u) break;
            if (op == 71u && wc >= 4u && spv[i + 2u] == 11u) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            } else if (op == 72u && wc >= 5u && spv[i + 3u] == 11u) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written || IsBdaSpanTableWriteBinding(b)) { cp.has_ssbo_write = true; break; }
    }
    size_t vs_sz = 0, fs_sz = 0;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, vs_dsl, &vs_sz);
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, fs_dsl, &fs_sz);
    const size_t align = (ctx_->desc_buf_props.descriptorBufferOffsetAlignment >= 16u)
                             ? static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment)
                             : 64u;
    const size_t vs_sz_aligned = (vs_sz + align - 1u) & ~(align - 1u);
    cp.desc_set_size_vs = vs_sz_aligned;
    cp.desc_set_size_fs = fs_sz;
    cp.desc_set_size = vs_sz_aligned + fs_sz;
    cp.binding_offsets.resize(pair.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        size_t boff = 0;
        if ((pair.bindings[bi].stage_mask & 2u) != 0u) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, fs_dsl, pair.bindings[bi].binding, &boff);
            cp.binding_offsets[bi] = vs_sz_aligned + boff;
        } else {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, vs_dsl, pair.bindings[bi].binding, &boff);
            cp.binding_offsets[bi] = boff;
        }
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PlanTicAccess(cp, pair);
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

void PipelineCache::CollectUniqueGplStageTasks(const PendingAcoJob* jobs, uint32_t count,
                                               std::vector<GplStageTask>* out_tasks) const {
    if (!out_tasks) return;
    out_tasks->clear();
    if (!ctx_ || !ctx_->has_gpl_fast_link || !jobs || count == 0u) return;

    auto map_dtype = [](uint8_t t) -> VkDescriptorType {
        if (t == 0u) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (t == 1u) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (t == 2u) return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if (t == 4u) return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        if (t == 5u) return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    };

    std::unordered_set<GplKey128, GplKey128Hash> seen_vs;
    std::unordered_set<GplKey128, GplKey128Hash> seen_fs;
    std::unordered_set<GplKey128, GplKey128Hash> seen_cs;

    for (uint32_t ji = 0u; ji < count; ++ji) {
        const auto& job = jobs[ji];
        const bool eff_t0 = job.allow_tier0 && !job.is_tier1_upgrade;
        if (job.kind == PendingAcoKind::Graphics) {
            const auto& pair = job.gfx_pair;
            const bool has_tcs = !pair.tcs_spirv.empty();
            const bool has_tes = !pair.tes_spirv.empty();
            const bool has_gs = !pair.gs_spirv.empty();
            const uint32_t att_cnt = (job.color_att_count <= 8u) ? job.color_att_count : 1u;
            if (!ctx_->has_vertex_input_dynamic_state || !ctx_->has_vk13_dyn_state ||
                !pair.split_descriptor_sets || has_tcs || has_tes || has_gs ||
                pair.xfb_raster_discard || pair.xfb_layout_hash != 0ull || pair.vs_spirv.empty() ||
                (att_cnt > 0u && (!ctx_->has_eds3_blend || !ctx_->has_eds3_color_write_mask)) ||
                !ctx_->has_eds3_depth_clamp_enable || !ctx_->has_eds3_alpha_to_coverage) {
                continue;
            }
            const bool has_fs = !pair.fs_spirv.empty();
            std::vector<VkDescriptorSetLayoutBinding> vs_vk_b, fs_vk_b;
            vs_vk_b.reserve(pair.bindings.size());
            fs_vk_b.reserve(pair.bindings.size());
            for (const auto& b : pair.bindings) {
                VkDescriptorSetLayoutBinding vb{};
                vb.binding = b.binding;
                vb.descriptorCount = b.count > 0 ? b.count : 1u;
                vb.descriptorType = map_dtype(b.type);
                if ((b.stage_mask & 2u) != 0u) {
                    vb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
                    fs_vk_b.push_back(vb);
                } else {
                    vb.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
                    vs_vk_b.push_back(vb);
                }
            }
            const VkDescriptorSetLayout vs_dsl = GetOrCreateCachedDsl(vs_vk_b, 1u);
            const VkDescriptorSetLayout fs_dsl = GetOrCreateCachedDsl(fs_vk_b, 2u);
            if (vs_dsl == VK_NULL_HANDLE || fs_dsl == VK_NULL_HANDLE) continue;
            const bool with_heap = (pair.uses_bindless_tic_heap ||
                                    SpirvUsesDescriptorSet2(pair.vs_spirv) ||
                                    SpirvUsesDescriptorSet2(pair.fs_spirv)) &&
                                   bindless_heap_dsl_ != VK_NULL_HANDLE;
            const VkPipelineLayout vs_layout = GetOrCreateIndependentLayout(vs_dsl, VK_NULL_HANDLE, with_heap);
            const VkPipelineLayout fs_layout = GetOrCreateIndependentLayout(VK_NULL_HANDLE, fs_dsl, with_heap);
            if (vs_layout == VK_NULL_HANDLE || fs_layout == VK_NULL_HANDLE) continue;

            const bool prov_last = ((job.draw_flags & (1u << 12)) != 0u);
            const bool use_prov_last = prov_last && ctx_->has_provoking_vertex_last;
            auto make_vs_key = [&](uint8_t tier_tag) -> GplKey128 {
                GplHash128 h{};
                h.MixPod(uint32_t{0x56534C49u});
                const uint64_t dsl_u = reinterpret_cast<uint64_t>(vs_dsl);
                h.MixPod(dsl_u);
                if (with_heap) h.MixPod(uint8_t{0xB2u});
                if (use_prov_last) h.MixPod(uint8_t{0x5Au});
                if (tier_tag != 0u) h.MixPod(tier_tag);
                h.MixPod(static_cast<uint32_t>(pair.vs_spirv.size()));
                h.MixBytes(pair.vs_spirv.data(), pair.vs_spirv.size() * sizeof(uint32_t));
                return {h.k0, h.k1};
            };
            const GplKey128 vs_k1 = make_vs_key(0u);
            const GplKey128 vs_k0 = make_vs_key(1u);
            const GplKey128 vs_ak = eff_t0 ? vs_k0 : vs_k1;

            const bool fs_use_sg32 = has_fs && ctx_->has_subgroup_size_control &&
                                     (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                                     GplSpirvUsesSubgroup(pair.fs_spirv);
            const uint8_t eff_samples =
                (job.msaa_samples == 2u || job.msaa_samples == 4u || job.msaa_samples == 8u) ? job.msaa_samples : 1u;
            const bool fs_allow_t0 = eff_t0 && has_fs;
            auto make_fs_key = [&](uint8_t tier_tag) -> GplKey128 {
                GplHash128 h{};
                h.MixPod(uint32_t{0x46534C49u});
                const uint64_t dsl_u = reinterpret_cast<uint64_t>(fs_dsl);
                h.MixPod(dsl_u);
                const uint8_t flags = (has_fs ? 1u : 0u) | (fs_use_sg32 ? 2u : 0u) |
                                      (tier_tag ? 4u : 0u) | (with_heap ? 8u : 0u);
                h.MixPod(flags);
                if (eff_samples > 1u) h.MixPod(eff_samples);
                if (has_fs) {
                    h.MixPod(static_cast<uint32_t>(pair.fs_spirv.size()));
                    h.MixBytes(pair.fs_spirv.data(), pair.fs_spirv.size() * sizeof(uint32_t));
                }
                return {h.k0, h.k1};
            };
            const GplKey128 fs_k1 = make_fs_key(0u);
            const GplKey128 fs_k0 = make_fs_key(1u);
            const GplKey128 fs_ak = fs_allow_t0 ? fs_k0 : fs_k1;

            bool need_vs = false, need_fs = false;
            pthread_mutex_lock(&gpl_mtx_);
            const bool vs_cached = (gpl_vs_libs_.find(vs_k1) != gpl_vs_libs_.end()) ||
                                   (eff_t0 && gpl_vs_libs_.find(vs_k0) != gpl_vs_libs_.end());
            const bool fs_cached = (gpl_fs_libs_.find(fs_k1) != gpl_fs_libs_.end()) ||
                                   (fs_allow_t0 && gpl_fs_libs_.find(fs_k0) != gpl_fs_libs_.end());
            if (!vs_cached && seen_vs.insert(vs_ak).second) need_vs = true;
            if (!fs_cached && seen_fs.insert(fs_ak).second) need_fs = true;
            pthread_mutex_unlock(&gpl_mtx_);

            if (need_vs) {
                GplStageTask t{};
                t.kind = 0u;
                t.job_index = ji;
                t.spirv_words = static_cast<uint32_t>(pair.vs_spirv.size());
                t.dsl = vs_dsl;
                t.layout = vs_layout;
                t.with_bindless = with_heap;
                t.prov_last = prov_last;
                t.allow_tier0 = eff_t0;
                out_tasks->push_back(t);
            }
            if (need_fs) {
                GplStageTask t{};
                t.kind = 1u;
                t.job_index = ji;
                t.spirv_words = static_cast<uint32_t>(pair.fs_spirv.size());
                t.dsl = fs_dsl;
                t.layout = fs_layout;
                t.use_sg32 = fs_use_sg32;
                t.with_bindless = with_heap;
                t.has_fs = has_fs;
                t.allow_tier0 = eff_t0;
                t.msaa_samples = job.msaa_samples;
                out_tasks->push_back(t);
            }
        } else if (job.kind == PendingAcoKind::Mesh) {
            const auto& bdl = job.mesh_bundle;
            if (!bdl.split_descriptor_sets || (bdl.has_task && !has_shared_dist_pipe_) ||
                bdl.mesh_cs_spirv.empty() || bdl.emul_vs_spirv.empty() || bdl.fs_spirv.empty()) {
                continue;
            }
            const uint32_t aux_cnt = bdl.has_task ? 4u : 1u;
            std::vector<VkDescriptorSetLayoutBinding> task_b, mesh_b, vs_b, fs_b;
            for (const auto& b : bdl.bindings) {
                VkDescriptorSetLayoutBinding vb{};
                vb.binding = b.binding;
                vb.descriptorCount = b.count > 0 ? b.count : 1u;
                vb.descriptorType = map_dtype(b.type);
                if ((b.stage_mask & 2u) != 0u) {
                    vb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
                    fs_b.push_back(vb);
                } else if (bdl.has_task && (b.stage_mask & 1u) != 0u) {
                    vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                    task_b.push_back(vb);
                } else {
                    vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                    mesh_b.push_back(vb);
                }
            }
            if (bdl.has_task) {
                VkDescriptorSetLayoutBinding tb{};
                tb.binding = static_cast<uint32_t>(task_b.size());
                tb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                tb.descriptorCount = 1u;
                tb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                task_b.push_back(tb);
            }
            for (uint32_t a = 0; a < aux_cnt; ++a) {
                VkDescriptorSetLayoutBinding ab{};
                ab.binding = bdl.output_binding + a;
                ab.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                ab.descriptorCount = 1u;
                ab.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                mesh_b.push_back(ab);
            }
            for (uint32_t a = 0; a < (bdl.has_task ? 2u : 1u); ++a) {
                VkDescriptorSetLayoutBinding vb{};
                vb.binding = a;
                vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                vb.descriptorCount = 1u;
                vb.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
                vs_b.push_back(vb);
            }
            const VkDescriptorSetLayout task_dsl = bdl.has_task ? GetOrCreateCachedDsl(task_b, 5u) : VK_NULL_HANDLE;
            const VkDescriptorSetLayout mesh_dsl = GetOrCreateCachedDsl(mesh_b, 5u);
            const VkDescriptorSetLayout vs_dsl = GetOrCreateCachedDsl(vs_b, 1u);
            const VkDescriptorSetLayout fs_dsl = GetOrCreateCachedDsl(fs_b, 2u);
            if (mesh_dsl == VK_NULL_HANDLE || vs_dsl == VK_NULL_HANDLE || fs_dsl == VK_NULL_HANDLE) continue;
            if (bdl.has_task && task_dsl == VK_NULL_HANDLE) continue;
            const bool with_heap = (bdl.uses_bindless_tic_heap ||
                                    SpirvUsesDescriptorSet2(bdl.mesh_cs_spirv) ||
                                    SpirvUsesDescriptorSet2(bdl.fs_spirv) ||
                                    (bdl.has_task && SpirvUsesDescriptorSet2(bdl.task_cs_spirv))) &&
                                   bindless_heap_dsl_ != VK_NULL_HANDLE;
            const VkPipelineLayout task_pl = bdl.has_task
                ? GetOrCreateSingleSetLayout(task_dsl, 48u, VK_SHADER_STAGE_COMPUTE_BIT, with_heap) : VK_NULL_HANDLE;
            const VkPipelineLayout mesh_pl = GetOrCreateSingleSetLayout(mesh_dsl, 48u, VK_SHADER_STAGE_COMPUTE_BIT, with_heap);
            const VkPipelineLayout vs_pl = GetOrCreateIndependentLayout(vs_dsl, VK_NULL_HANDLE, with_heap);
            const VkPipelineLayout fs_pl = GetOrCreateIndependentLayout(VK_NULL_HANDLE, fs_dsl, with_heap);
            if (mesh_pl == VK_NULL_HANDLE || vs_pl == VK_NULL_HANDLE || fs_pl == VK_NULL_HANDLE) continue;
            if (bdl.has_task && task_pl == VK_NULL_HANDLE) continue;

            auto make_cs_key = [&](const std::vector<uint32_t>& spv, VkPipelineLayout pl, bool sg32, uint8_t tier_tag) -> GplKey128 {
                GplHash128 h{};
                h.MixPod(uint32_t{0x4D435350u});
                const uint64_t pl_u = reinterpret_cast<uint64_t>(pl);
                h.MixPod(pl_u);
                h.MixPod(static_cast<uint8_t>((sg32 ? 1u : 0u) | (tier_tag ? 2u : 0u)));
                h.MixPod(static_cast<uint32_t>(spv.size()));
                h.MixBytes(spv.data(), spv.size() * sizeof(uint32_t));
                return {h.k0, h.k1};
            };
            const bool task_sg32 = bdl.has_task && ctx_->has_subgroup_size_control &&
                                   (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                                   GplSpirvUsesSubgroup(bdl.task_cs_spirv);
            const bool mesh_sg32 = ctx_->has_subgroup_size_control &&
                                   (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                                   GplSpirvUsesSubgroup(bdl.mesh_cs_spirv);
            const bool fs_sg32 = ctx_->has_subgroup_size_control &&
                                 (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                                 GplSpirvUsesSubgroup(bdl.fs_spirv);
            const uint8_t eff_samples =
                (job.msaa_samples == 2u || job.msaa_samples == 4u || job.msaa_samples == 8u) ? job.msaa_samples : 1u;

            GplKey128 tk1{}, tk0{}, mk1{}, mk0{}, vk1{}, vk0{}, fk1{}, fk0{};
            if (bdl.has_task) {
                tk1 = make_cs_key(bdl.task_cs_spirv, task_pl, task_sg32, 0u);
                tk0 = make_cs_key(bdl.task_cs_spirv, task_pl, task_sg32, 1u);
            }
            mk1 = make_cs_key(bdl.mesh_cs_spirv, mesh_pl, mesh_sg32, 0u);
            mk0 = make_cs_key(bdl.mesh_cs_spirv, mesh_pl, mesh_sg32, 1u);
            auto make_mvs = [&](uint8_t tt) -> GplKey128 {
                GplHash128 h{};
                h.MixPod(uint32_t{0x56534C49u});
                const uint64_t du = reinterpret_cast<uint64_t>(vs_dsl);
                h.MixPod(du);
                if (with_heap) h.MixPod(uint8_t{0xB2u});
                if (tt != 0u) h.MixPod(tt);
                h.MixPod(static_cast<uint32_t>(bdl.emul_vs_spirv.size()));
                h.MixBytes(bdl.emul_vs_spirv.data(), bdl.emul_vs_spirv.size() * sizeof(uint32_t));
                return {h.k0, h.k1};
            };
            auto make_mfs = [&](uint8_t tt) -> GplKey128 {
                GplHash128 h{};
                h.MixPod(uint32_t{0x46534C49u});
                const uint64_t du = reinterpret_cast<uint64_t>(fs_dsl);
                h.MixPod(du);
                const uint8_t flags = 1u | (fs_sg32 ? 2u : 0u) | (tt ? 4u : 0u) | (with_heap ? 8u : 0u);
                h.MixPod(flags);
                if (eff_samples > 1u) h.MixPod(eff_samples);
                h.MixPod(static_cast<uint32_t>(bdl.fs_spirv.size()));
                h.MixBytes(bdl.fs_spirv.data(), bdl.fs_spirv.size() * sizeof(uint32_t));
                return {h.k0, h.k1};
            };
            vk1 = make_mvs(0u); vk0 = make_mvs(1u);
            fk1 = make_mfs(0u); fk0 = make_mfs(1u);

            bool need_t = false, need_m = false, need_v = false, need_f = false;
            pthread_mutex_lock(&gpl_mtx_);
            if (bdl.has_task) {
                const bool tc = (gpl_mesh_cs_cache_.find(tk1) != gpl_mesh_cs_cache_.end()) ||
                                (eff_t0 && gpl_mesh_cs_cache_.find(tk0) != gpl_mesh_cs_cache_.end());
                if (!tc && seen_cs.insert(eff_t0 ? tk0 : tk1).second) need_t = true;
            }
            const bool mc = (gpl_mesh_cs_cache_.find(mk1) != gpl_mesh_cs_cache_.end()) ||
                            (eff_t0 && gpl_mesh_cs_cache_.find(mk0) != gpl_mesh_cs_cache_.end());
            if (!mc && seen_cs.insert(eff_t0 ? mk0 : mk1).second) need_m = true;
            const bool vc = (gpl_vs_libs_.find(vk1) != gpl_vs_libs_.end()) ||
                            (eff_t0 && gpl_vs_libs_.find(vk0) != gpl_vs_libs_.end());
            if (!vc && seen_vs.insert(eff_t0 ? vk0 : vk1).second) need_v = true;
            const bool fc = (gpl_fs_libs_.find(fk1) != gpl_fs_libs_.end()) ||
                            (eff_t0 && gpl_fs_libs_.find(fk0) != gpl_fs_libs_.end());
            if (!fc && seen_fs.insert(eff_t0 ? fk0 : fk1).second) need_f = true;
            pthread_mutex_unlock(&gpl_mtx_);

            if (need_t) out_tasks->push_back({2u, ji, static_cast<uint32_t>(bdl.task_cs_spirv.size()), task_dsl, task_pl, task_sg32, with_heap, false, false, eff_t0, 1u});
            if (need_m) out_tasks->push_back({3u, ji, static_cast<uint32_t>(bdl.mesh_cs_spirv.size()), mesh_dsl, mesh_pl, mesh_sg32, with_heap, false, false, eff_t0, 1u});
            if (need_v) out_tasks->push_back({4u, ji, static_cast<uint32_t>(bdl.emul_vs_spirv.size()), vs_dsl, vs_pl, false, with_heap, false, false, eff_t0, 1u});
            if (need_f) out_tasks->push_back({5u, ji, static_cast<uint32_t>(bdl.fs_spirv.size()), fs_dsl, fs_pl, fs_sg32, with_heap, false, true, eff_t0, job.msaa_samples});
        }
    }
    // LPT (Longest Processing Time First): largest SPIR-V stages start immediately on Worker 0.
    std::stable_sort(out_tasks->begin(), out_tasks->end(),
                     [](const GplStageTask& a, const GplStageTask& b) { return a.spirv_words > b.spirv_words; });
}

bool PipelineCache::ExecuteGplStageTask(const GplStageTask& task, const PendingAcoJob& job,
                                        bool* out_transient_oom) const {
    if (out_transient_oom) *out_transient_oom = false;
    switch (task.kind) {
    case 0u:
        return GetOrCreateGplVsLib(job.gfx_pair.vs_spirv, task.dsl, task.layout,
                                   out_transient_oom, task.allow_tier0, nullptr,
                                   task.with_bindless, task.prov_last) != VK_NULL_HANDLE;
    case 1u:
        return GetOrCreateGplFsLib(job.gfx_pair.fs_spirv, task.has_fs, task.use_sg32,
                                   task.dsl, task.layout, out_transient_oom,
                                   task.allow_tier0, nullptr, task.with_bindless,
                                   task.msaa_samples) != VK_NULL_HANDLE;
    case 2u:
        return GetOrCreateCachedMeshCompute(job.mesh_bundle.task_cs_spirv, task.layout,
                                            out_transient_oom, task.allow_tier0, nullptr) != VK_NULL_HANDLE;
    case 3u:
        return GetOrCreateCachedMeshCompute(job.mesh_bundle.mesh_cs_spirv, task.layout,
                                            out_transient_oom, task.allow_tier0, nullptr) != VK_NULL_HANDLE;
    case 4u:
        return GetOrCreateGplVsLib(job.mesh_bundle.emul_vs_spirv, task.dsl, task.layout,
                                   out_transient_oom, task.allow_tier0, nullptr,
                                   task.with_bindless, false) != VK_NULL_HANDLE;
    case 5u:
        return GetOrCreateGplFsLib(job.mesh_bundle.fs_spirv, true, task.use_sg32,
                                   task.dsl, task.layout, out_transient_oom,
                                   task.allow_tier0, nullptr, task.with_bindless,
                                   task.msaa_samples) != VK_NULL_HANDLE;
    default:
        return false;
    }
}

bool PipelineCache::IsGplFastLinkReady(const PendingAcoJob& job) const {
    if (ctx_ == nullptr || !ctx_->has_gpl_fast_link) return false;
    auto map_dtype = [](uint8_t t) -> VkDescriptorType {
        if (t == 0u) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (t == 1u) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (t == 2u) return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if (t == 4u) return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        if (t == 5u) return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    };
    if (job.kind == PendingAcoKind::Mesh) {
        const auto& bdl = job.mesh_bundle;
        if (!bdl.split_descriptor_sets || (bdl.has_task && !has_shared_dist_pipe_)) return false;
        const uint32_t aux_cnt = bdl.has_task ? 4u : 1u;
        uint32_t task_cnt = 0u, mesh_cnt = 0u, fs_cnt = 0u;
        for (const auto& b : bdl.bindings) {
            if ((b.stage_mask & 2u) != 0u) ++fs_cnt;
            else if (bdl.has_task && (b.stage_mask & 1u) != 0u) ++task_cnt;
            else ++mesh_cnt;
        }
        GplHash128 h_task_dsl{}, h_mesh_dsl{}, h_vs_dsl{}, h_fs_dsl{};
        h_task_dsl.MixPod(uint32_t{5u});
        h_task_dsl.MixPod(task_cnt + 1u);
        h_mesh_dsl.MixPod(uint32_t{5u});
        h_mesh_dsl.MixPod(mesh_cnt + aux_cnt);
        h_vs_dsl.MixPod(uint32_t{1u});
        h_vs_dsl.MixPod(bdl.has_task ? 2u : 1u);
        h_fs_dsl.MixPod(uint32_t{2u});
        h_fs_dsl.MixPod(fs_cnt);
        for (const auto& b : bdl.bindings) {
            const VkDescriptorType dtype = map_dtype(b.type);
            const uint32_t dcnt = b.count > 0 ? b.count : 1u;
            if ((b.stage_mask & 2u) != 0u) {
                const VkShaderStageFlags sf = VK_SHADER_STAGE_FRAGMENT_BIT;
                h_fs_dsl.MixPod(b.binding); h_fs_dsl.MixPod(dtype); h_fs_dsl.MixPod(dcnt); h_fs_dsl.MixPod(sf);
            } else if (bdl.has_task && (b.stage_mask & 1u) != 0u) {
                const VkShaderStageFlags sf = VK_SHADER_STAGE_COMPUTE_BIT;
                h_task_dsl.MixPod(b.binding); h_task_dsl.MixPod(dtype); h_task_dsl.MixPod(dcnt); h_task_dsl.MixPod(sf);
            } else {
                const VkShaderStageFlags sf = VK_SHADER_STAGE_COMPUTE_BIT;
                h_mesh_dsl.MixPod(b.binding); h_mesh_dsl.MixPod(dtype); h_mesh_dsl.MixPod(dcnt); h_mesh_dsl.MixPod(sf);
            }
        }
        if (bdl.has_task) {
            const VkDescriptorType ssbo_t = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const uint32_t one = 1u;
            const VkShaderStageFlags csf = VK_SHADER_STAGE_COMPUTE_BIT;
            h_task_dsl.MixPod(task_cnt); h_task_dsl.MixPod(ssbo_t); h_task_dsl.MixPod(one); h_task_dsl.MixPod(csf);
        }
        for (uint32_t a = 0; a < aux_cnt; ++a) {
            const uint32_t ab = bdl.output_binding + a;
            const VkDescriptorType ssbo_t = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const uint32_t one = 1u;
            const VkShaderStageFlags csf = VK_SHADER_STAGE_COMPUTE_BIT;
            h_mesh_dsl.MixPod(ab); h_mesh_dsl.MixPod(ssbo_t); h_mesh_dsl.MixPod(one); h_mesh_dsl.MixPod(csf);
        }
        for (uint32_t a = 0; a < (bdl.has_task ? 2u : 1u); ++a) {
            const VkDescriptorType ssbo_t = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const uint32_t one = 1u;
            const VkShaderStageFlags vsf = VK_SHADER_STAGE_VERTEX_BIT;
            h_vs_dsl.MixPod(a); h_vs_dsl.MixPod(ssbo_t); h_vs_dsl.MixPod(one); h_vs_dsl.MixPod(vsf);
        }
        const bool fs_use_sg32 = ctx_->has_subgroup_size_control &&
                                 (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                                 GplSpirvUsesSubgroup(bdl.fs_spirv);
        const bool mesh_use_sg32 = ctx_->has_subgroup_size_control &&
                                   (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                                   GplSpirvUsesSubgroup(bdl.mesh_cs_spirv);
        const bool task_use_sg32 = bdl.has_task && ctx_->has_subgroup_size_control &&
                                   (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                                   GplSpirvUsesSubgroup(bdl.task_cs_spirv);

        auto hash_single_layout = [](VkDescriptorSetLayout dsl) -> GplKey128 {
            GplHash128 h{};
            h.MixPod(uint32_t{0x534C4159u});
            const uint64_t dsl_u = reinterpret_cast<uint64_t>(dsl);
            h.MixPod(dsl_u);
            h.MixPod(uint32_t{48u});
            const VkShaderStageFlags sf = VK_SHADER_STAGE_COMPUTE_BIT;
            h.MixPod(sf);
            return {h.k0, h.k1};
        };
        auto hash_mesh_cs = [](const std::vector<uint32_t>& spv, VkPipelineLayout pl, bool sg32) -> GplKey128 {
            GplHash128 h{};
            h.MixPod(uint32_t{0x4D435350u});
            const uint64_t pl_u = reinterpret_cast<uint64_t>(pl);
            h.MixPod(pl_u);
            h.MixPod(static_cast<uint8_t>(sg32 ? 1u : 0u));
            h.MixPod(static_cast<uint32_t>(spv.size()));
            h.MixBytes(spv.data(), spv.size() * sizeof(uint32_t));
            return {h.k0, h.k1};
        };

        pthread_mutex_lock(&gpl_mtx_);
        auto it_md = gpl_dsl_cache_.find({h_mesh_dsl.k0, h_mesh_dsl.k1});
        auto it_vd = gpl_dsl_cache_.find({h_vs_dsl.k0, h_vs_dsl.k1});
        auto it_fd = gpl_dsl_cache_.find({h_fs_dsl.k0, h_fs_dsl.k1});
        bool ready = (it_md != gpl_dsl_cache_.end() && it_vd != gpl_dsl_cache_.end() && it_fd != gpl_dsl_cache_.end());
        if (ready && bdl.has_task) {
            auto it_td = gpl_dsl_cache_.find({h_task_dsl.k0, h_task_dsl.k1});
            if (it_td == gpl_dsl_cache_.end()) {
                ready = false;
            } else {
                auto it_tpl = gpl_single_layout_cache_.find(hash_single_layout(it_td->second));
                ready = (it_tpl != gpl_single_layout_cache_.end()) &&
                        (gpl_mesh_cs_cache_.find(hash_mesh_cs(bdl.task_cs_spirv, it_tpl->second, task_use_sg32)) !=
                         gpl_mesh_cs_cache_.end());
            }
        }
        if (ready) {
            auto it_mpl = gpl_single_layout_cache_.find(hash_single_layout(it_md->second));
            ready = (it_mpl != gpl_single_layout_cache_.end()) &&
                    (gpl_mesh_cs_cache_.find(hash_mesh_cs(bdl.mesh_cs_spirv, it_mpl->second, mesh_use_sg32)) !=
                     gpl_mesh_cs_cache_.end());
        }
        if (ready) {
            const uint64_t vs_dsl_u = reinterpret_cast<uint64_t>(it_vd->second);
            GplHash128 hv{};
            hv.MixPod(uint32_t{0x56534C49u});
            hv.MixPod(vs_dsl_u);
            hv.MixPod(static_cast<uint32_t>(bdl.emul_vs_spirv.size()));
            hv.MixBytes(bdl.emul_vs_spirv.data(), bdl.emul_vs_spirv.size() * sizeof(uint32_t));
            const uint64_t fs_dsl_u = reinterpret_cast<uint64_t>(it_fd->second);
            GplHash128 hf{};
            hf.MixPod(uint32_t{0x46534C49u});
            hf.MixPod(fs_dsl_u);
            const uint8_t flags = 1u | (fs_use_sg32 ? 2u : 0u);
            hf.MixPod(flags);
            const uint8_t eff_msaa = (job.msaa_samples == 2u || job.msaa_samples == 4u || job.msaa_samples == 8u) ? job.msaa_samples : 1u;
            if (eff_msaa > 1u) hf.MixPod(eff_msaa);
            hf.MixPod(static_cast<uint32_t>(bdl.fs_spirv.size()));
            hf.MixBytes(bdl.fs_spirv.data(), bdl.fs_spirv.size() * sizeof(uint32_t));
            ready = (gpl_vs_libs_.find({hv.k0, hv.k1}) != gpl_vs_libs_.end()) &&
                    (gpl_fs_libs_.find({hf.k0, hf.k1}) != gpl_fs_libs_.end());
        }
        pthread_mutex_unlock(&gpl_mtx_);
        return ready;
    }
    if (job.kind != PendingAcoKind::Graphics || !job.gfx_pair.split_descriptor_sets) {
        return false;
    }
    const auto& pair = job.gfx_pair;
    const bool has_fs = !pair.fs_spirv.empty();
    GplHash128 h_vs_dsl{};
    GplHash128 h_fs_dsl{};
    uint32_t vs_cnt = 0u, fs_cnt = 0u;
    for (const auto& b : pair.bindings) {
        if ((b.stage_mask & 2u) != 0u) ++fs_cnt;
        else ++vs_cnt;
    }
    h_vs_dsl.MixPod(uint32_t{1u});
    h_vs_dsl.MixPod(vs_cnt);
    h_fs_dsl.MixPod(uint32_t{2u});
    h_fs_dsl.MixPod(fs_cnt);
    for (const auto& b : pair.bindings) {
        VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (b.type == 0u) dtype = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) dtype = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) dtype = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) dtype = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        const uint32_t dcnt = b.count > 0 ? b.count : 1u;
        if ((b.stage_mask & 2u) != 0u) {
            const VkShaderStageFlags sf = VK_SHADER_STAGE_FRAGMENT_BIT;
            h_fs_dsl.MixPod(b.binding);
            h_fs_dsl.MixPod(dtype);
            h_fs_dsl.MixPod(dcnt);
            h_fs_dsl.MixPod(sf);
        } else {
            const VkShaderStageFlags sf = VK_SHADER_STAGE_VERTEX_BIT;
            h_vs_dsl.MixPod(b.binding);
            h_vs_dsl.MixPod(dtype);
            h_vs_dsl.MixPod(dcnt);
            h_vs_dsl.MixPod(sf);
        }
    }
    const GplKey128 vs_dsl_key{h_vs_dsl.k0, h_vs_dsl.k1};
    const GplKey128 fs_dsl_key{h_fs_dsl.k0, h_fs_dsl.k1};
    const bool fs_use_sg32 = has_fs && ctx_->has_subgroup_size_control &&
                             (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                             GplSpirvUsesSubgroup(pair.fs_spirv);

    pthread_mutex_lock(&gpl_mtx_);
    auto it_vd = gpl_dsl_cache_.find(vs_dsl_key);
    auto it_fd = gpl_dsl_cache_.find(fs_dsl_key);
    if (it_vd == gpl_dsl_cache_.end() || it_fd == gpl_dsl_cache_.end()) {
        pthread_mutex_unlock(&gpl_mtx_);
        return false;
    }
    const uint64_t vs_dsl_u = reinterpret_cast<uint64_t>(it_vd->second);
    const uint64_t fs_dsl_u = reinterpret_cast<uint64_t>(it_fd->second);
    const bool with_heap = pair.uses_bindless_tic_heap && bindless_heap_dsl_ != VK_NULL_HANDLE;
    GplHash128 hv{};
    hv.MixPod(uint32_t{0x56534C49u});
    hv.MixPod(vs_dsl_u);
    if (with_heap) hv.MixPod(uint8_t{0xB2u});
    hv.MixPod(static_cast<uint32_t>(pair.vs_spirv.size()));
    hv.MixBytes(pair.vs_spirv.data(), pair.vs_spirv.size() * sizeof(uint32_t));
    const GplKey128 vs_key{hv.k0, hv.k1};

    GplHash128 hf{};
    hf.MixPod(uint32_t{0x46534C49u});
    hf.MixPod(fs_dsl_u);
    const uint8_t flags = (has_fs ? 1u : 0u) | (fs_use_sg32 ? 2u : 0u) | (with_heap ? 8u : 0u);
    hf.MixPod(flags);
    const uint8_t eff_msaa = (job.msaa_samples == 2u || job.msaa_samples == 4u || job.msaa_samples == 8u) ? job.msaa_samples : 1u;
    if (eff_msaa > 1u) hf.MixPod(eff_msaa);
    if (has_fs) {
        hf.MixPod(static_cast<uint32_t>(pair.fs_spirv.size()));
        hf.MixBytes(pair.fs_spirv.data(), pair.fs_spirv.size() * sizeof(uint32_t));
    }
    const GplKey128 fs_key{hf.k0, hf.k1};

    const bool ready = (gpl_vs_libs_.find(vs_key) != gpl_vs_libs_.end()) &&
                       (gpl_fs_libs_.find(fs_key) != gpl_fs_libs_.end());
    pthread_mutex_unlock(&gpl_mtx_);
    return ready;
}


} // namespace mariachii::shader
