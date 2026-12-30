// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"
#include "host/native_test_program.h"

#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace mariachii::host {

// A deterministic, bounded fixture. No arbitrary harvested program runs here.
// Each implementation writes a separate guarded output using the same UBO.
struct ComputeReadback {
    static constexpr uint32_t kBytes = 65536, kCanary = 0xdcbd4832u;
    VkDevice device{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool pool{};
    VkDescriptorSet sets[2]{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    uint32_t* words{};

    explicit ComputeReadback(VkDevice dev) : device(dev) {}
    ComputeReadback(const ComputeReadback&) = delete;
    ComputeReadback& operator=(const ComputeReadback&) = delete;
    ~ComputeReadback() {
        if (words) vkUnmapMemory(device,memory);
        if (pool) vkDestroyDescriptorPool(device,pool,nullptr);
        if (layout) vkDestroyDescriptorSetLayout(device,layout,nullptr);
        if (buffer) vkDestroyBuffer(device,buffer,nullptr);
        if (memory) vkFreeMemory(device,memory,nullptr);
    }
    bool Init(VkPhysicalDevice physical, const shader::Switch2SpirvOutput& out) {
        if (out.bindings.size() != 2 || out.bindings[0].type || out.bindings[0].cbuf_index ||
            out.bindings[1].type != 1 || out.bindings[1].cbuf_index ||
            out.bindings[1].cbuf_offset != 48 || !out.bindings[1].is_written) return false;
        constexpr VkDescriptorSetLayoutBinding spec[]{
            {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr},
            {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr}};
        VkDescriptorSetLayoutCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ds.bindingCount = 2;
        ds.pBindings = spec;
        if (vkCreateDescriptorSetLayout(device,&ds,nullptr,&layout) != VK_SUCCESS) return false;
        const VkDescriptorPoolSize sizes[]{{spec[0].descriptorType,2},{spec[1].descriptorType,2}};
        VkDescriptorPoolCreateInfo dp{};
        dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp.maxSets = 2;
        dp.poolSizeCount = 2;
        dp.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(device,&dp,nullptr,&pool) != VK_SUCCESS) return false;
        const VkDescriptorSetLayout layouts[]{layout,layout};
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.pSetLayouts = layouts;
        ai.descriptorSetCount = 2;
        if (vkAllocateDescriptorSets(device,&ai,sets) != VK_SUCCESS) return false;
        VkBufferCreateInfo b{};
        b.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        b.size = 3*kBytes;
        b.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (vkCreateBuffer(device,&b,nullptr,&buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device,buffer,&req);
        VkPhysicalDeviceMemoryProperties prop{};
        vkGetPhysicalDeviceMemoryProperties(physical,&prop);
        constexpr uint32_t flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo a{};
        a.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        a.allocationSize = req.size;
        for (; a.memoryTypeIndex < prop.memoryTypeCount; ++a.memoryTypeIndex) {
            if ((req.memoryTypeBits & (1u << a.memoryTypeIndex)) &&
                (prop.memoryTypes[a.memoryTypeIndex].propertyFlags & flags) == flags) break;
        }
        if (a.memoryTypeIndex == prop.memoryTypeCount ||
            vkAllocateMemory(device,&a,nullptr,&memory) != VK_SUCCESS ||
            vkBindBufferMemory(device,buffer,memory,0) != VK_SUCCESS) return false;
        void* map{};
        if (vkMapMemory(device,memory,0,b.size,0,&map) != VK_SUCCESS) return false;
        words = static_cast<uint32_t*>(map);
        std::memset(words,0,kBytes);
        words[12] = 0x10000004;
        words[14] = kBytes-4;
        for (unsigned i = kBytes/4; i < 3*kBytes/4; ++i) words[i] = kCanary;
        for (unsigned i = 0; i < 2; ++i) {
            for (unsigned j = 0; j < 2; ++j) {
                VkDescriptorBufferInfo range{buffer,j ? (i+1)*kBytes : 0,kBytes};
                VkWriteDescriptorSet w{};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = sets[i];
                w.dstBinding = j;
                w.descriptorCount = 1;
                w.descriptorType = spec[j].descriptorType;
                w.pBufferInfo = &range;
                vkUpdateDescriptorSets(device,1,&w,0,nullptr);
            }
        }
        return true;
    }
    void ReadbackBarrier(VkCommandBuffer cmd) const {
        VkMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    }
    bool Check(uint32_t count, const void* code, bool repeated) const {
        if (!words) return false;
        for (uint32_t i = 0; i < kBytes/4; ++i) {
            const auto n = i-1;
            const uint32_t expected = n < count ? FixtureWord(code,n) : kCanary;
            const uint32_t ref = words[kBytes/4+i], candidate = words[2*kBytes/4+i];
            if (ref != expected || candidate != expected) {
                std::fprintf(stderr,"compute output word %u expected=%08x %s=%08x native=%08x\n",
                             i,expected,repeated ? "native-first" : "reference",ref,candidate);
                return false;
            }
        }
        std::printf("compare: %u results and %u guard words match on %s\n",count,kBytes/4-count,
                    repeated ? "both native runs" : "both backends");
        return true;
    }
};

} // namespace mariachii::host
