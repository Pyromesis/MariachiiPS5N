// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Switch 2 Memory Aliasing & Resource Reuse Conformance Test (OunceVK / Vulkan 1.3):
//   1. Aliased DEVICE_LOCAL VkDeviceMemory (VK_IMAGE_CREATE_ALIAS_BIT):
//      - Single block aligned to max(req_depth.alignment, req_rt.alignment) with shared
//        memoryTypeBits binds depth_alias_img (128x128 D32_SFLOAT) and rt_alias_img (128x128 RGBA8).
//      - Pass 1 renders depth-tested geometry (z=0.25) into depth_alias_img + 128x128 dummy color.
//      - Explicit aliasing barrier (LATE_FRAGMENT_TESTS -> COLOR_ATTACHMENT_OUTPUT) hands off to
//        rt_alias_img (UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL).
//      - Pass 2 clears rt_alias_img to Teal (20,180,190) and draws Coral (230,80,40) center tile.
//   2. SSBO-over-VB/IB aliasing (STORAGE_BUFFER | VERTEX_BUFFER | INDEX_BUFFER):
//      - Pass A (Compute) writes Q2 vertices+indices into alias_vb; Pass B draws Q2 via VB+IB.
//      - Pass C (Compute) overwrites SAME alias_vb offsets with Q3 vertices+indices; Pass D draws Q3.
//   3. Dynamic UBO ring reuse (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC):
//      - Single UBO with 4 aligned offsets renders 4 sub-tiles in Q1 with 1 pipeline & 1 desc set.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "alias_vb_frag_spv.h"
#include "alias_vb_vert_spv.h"
#include "badge_frag_spv.h"
#include "badge_vert_spv.h"
#include "compose_tex_frag_spv.h"
#include "compose_tex_vert_spv.h"
#include "coral_frag_spv.h"
#include "coral_vert_spv.h"
#include "depth_pass_frag_spv.h"
#include "depth_pass_vert_spv.h"
#include "dyn_ubo_frag_spv.h"
#include "dyn_ubo_vert_spv.h"
#include "gen_vb_comp_spv.h"

#define MAX_IMAGES 8u
#define RT_W 128u
#define RT_H 128u
#define ALIAS_VB_BYTES 1024u
#define ALIAS_IB_OFFSET 256u
#define CTEST_FRAMES 4u

typedef struct {
    float rect[4];
    float color[4];
} DynTileRecord;

typedef struct {
    uint32_t mode;
} GenPush;

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties phys_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t qfam;
    VkDevice dev;
    VkQueue queue;

    VkSwapchainKHR swapchain;
    VkFormat swap_fmt;
    VkExtent2D swap_ext;
    uint32_t image_count;
    VkImage images[MAX_IMAGES];
    VkImageView views[MAX_IMAGES];
    VkFramebuffer framebuffers[MAX_IMAGES];

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkSemaphore sem_acq;
    VkSemaphore sem_ren[MAX_IMAGES];
    VkFence fence;

    // Aliased depth + color RT memory block
    VkDeviceMemory alias_mem;
    VkDeviceSize alias_alloc_sz;
    VkDeviceSize alias_align;
    VkImage depth_alias_img;
    VkImageView depth_alias_view;
    VkImage rt_alias_img;
    VkImageView rt_alias_view;
    VkSampler sampler;

    // 128x128 dummy color attachment for Pass 1
    VkImage dummy_img;
    VkDeviceMemory dummy_mem;
    VkImageView dummy_view;

    // SSBO-over-VB/IB buffer
    VkBuffer alias_vb_buf;
    VkDeviceMemory alias_vb_mem;

    // Dynamic UBO buffer
    VkBuffer dyn_ubo_buf;
    VkDeviceMemory dyn_ubo_mem;
    uint32_t dyn_stride;

    // Render passes & FBs
    VkRenderPass pass1_rp;
    VkFramebuffer pass1_fb;
    VkRenderPass pass2_rp;
    VkFramebuffer pass2_fb;
    VkRenderPass swap_rp_clear;
    VkRenderPass swap_rp_load;

    // Pipelines & layouts
    VkPipelineLayout empty_pl;
    VkPipeline depth_pipe;
    VkPipeline coral_pipe;
    VkPipeline alias_vb_pipe;
    VkPipeline badge_pipe;

    VkDescriptorSetLayout gen_dsl;
    VkPipelineLayout gen_pl;
    VkPipeline gen_pipe;

    VkDescriptorSetLayout tex_dsl;
    VkPipelineLayout tex_pl;
    VkPipeline tex_pipe;

    VkDescriptorSetLayout dyn_dsl;
    VkPipelineLayout dyn_pl;
    VkPipeline dyn_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet gen_ds;
    VkDescriptorSet tex_ds;
    VkDescriptorSet dyn_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("mem_alias_cts: %s failed (%d)\n", what, (int)r);
        exit(1);
    }
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    printf("mem_alias_cts: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
    exit(1);
}

static VkShaderModule make_shader(VkDevice dev, const uint32_t *code, size_t bytes) {
    const VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    check_vk(vkCreateShaderModule(dev, &ci, NULL, &mod), "vkCreateShaderModule");
    return mod;
}

static void create_buffer(App *a, VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props, VkBuffer *out_buf,
                          VkDeviceMemory *out_mem) {
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    check_vk(vkCreateBuffer(a->dev, &bci, NULL, out_buf), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(a->dev, *out_buf, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(&a->mem_props, mr.memoryTypeBits, props),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, out_mem), "vkAllocateMemory(buf)");
    check_vk(vkBindBufferMemory(a->dev, *out_buf, *out_mem, 0), "vkBindBufferMemory");
}

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "mem_alias_cts",
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    check_vk(vkCreateInstance(&ici, NULL, &a->instance), "vkCreateInstance");

    const VkViSurfaceCreateInfoNN sci = {
        .sType = VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN,
        .window = nwindowGetDefault(),
    };
    check_vk(vkCreateViSurfaceNN(a->instance, &sci, NULL, &a->surface), "vkCreateViSurfaceNN");

    uint32_t pcnt = 1;
    check_vk(vkEnumeratePhysicalDevices(a->instance, &pcnt, &a->phys),
             "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceProperties(a->phys, &a->phys_props);
    vkGetPhysicalDeviceMemoryProperties(a->phys, &a->mem_props);
    a->qfam = 0;

    const float qprio = 1.0f;
    const VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = a->qfam,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    const VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    check_vk(vkCreateDevice(a->phys, &dci, NULL, &a->dev), "vkCreateDevice");
    vkGetDeviceQueue(a->dev, a->qfam, 0, &a->queue);

    VkSurfaceCapabilitiesKHR caps;
    check_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(a->phys, a->surface, &caps),
             "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    uint32_t fcnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(a->phys, a->surface, &fcnt, NULL);
    VkSurfaceFormatKHR fmts[16];
    if (fcnt > 16) fcnt = 16;
    vkGetPhysicalDeviceSurfaceFormatsKHR(a->phys, a->surface, &fcnt, fmts);
    VkSurfaceFormatKHR chosen = fmts[0];
    for (uint32_t i = 0; i < fcnt; ++i) {
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM ||
            fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen = fmts[i];
            break;
        }
    }
    a->swap_fmt = chosen.format;
    a->swap_ext = caps.currentExtent;

    const VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = a->surface,
        .minImageCount = caps.minImageCount,
        .imageFormat = chosen.format,
        .imageColorSpace = chosen.colorSpace,
        .imageExtent = caps.currentExtent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    check_vk(vkCreateSwapchainKHR(a->dev, &swci, NULL, &a->swapchain), "vkCreateSwapchainKHR");
    a->image_count = MAX_IMAGES;
    check_vk(vkGetSwapchainImagesKHR(a->dev, a->swapchain, &a->image_count, a->images),
             "vkGetSwapchainImagesKHR");

    const VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = a->qfam,
    };
    check_vk(vkCreateCommandPool(a->dev, &cpci, NULL, &a->cmd_pool), "vkCreateCommandPool");
    const VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    check_vk(vkAllocateCommandBuffers(a->dev, &cbai, &a->cmd), "vkAllocateCommandBuffers");

    const VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_acq), "vkCreateSemaphore(acq)");
    for (uint32_t i = 0; i < a->image_count; ++i) {
        check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_ren[i]), "vkCreateSemaphore(ren)");
    }
    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    check_vk(vkCreateFence(a->dev, &fci, NULL, &a->fence), "vkCreateFence");
}

static VkPipeline build_gfx_pipeline(App *a, const uint32_t *vs_code, size_t vs_sz,
                                     const uint32_t *fs_code, size_t fs_sz,
                                     const VkPipelineVertexInputStateCreateInfo *vi,
                                     uint32_t w, uint32_t h, bool depth_test,
                                     VkPipelineLayout layout, VkRenderPass rp) {
    VkShaderModule vs = make_shader(a->dev, vs_code, vs_sz);
    VkShaderModule fs = make_shader(a->dev, fs_code, fs_sz);
    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         fs, "main", NULL},
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport vp = {0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f};
    const VkRect2D sc = {{0, 0}, {w, h}};
    const VkPipelineViewportStateCreateInfo vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    const VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = depth_test ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    const VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cb,
        .layout = layout,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe),
             "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(a->dev, vs, NULL);
    vkDestroyShaderModule(a->dev, fs, NULL);
    return pipe;
}

static void setup_resources_and_pipelines(App *a) {
    // 1. Aliased D32_SFLOAT depth image + RGBA8_UNORM color RT sharing one VkDeviceMemory block
    const VkImageCreateInfo depth_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = VK_IMAGE_CREATE_ALIAS_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .extent = {RT_W, RT_H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VkImageCreateInfo rt_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = VK_IMAGE_CREATE_ALIAS_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {RT_W, RT_H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(a->dev, &depth_ci, NULL, &a->depth_alias_img),
             "vkCreateImage(depth_alias)");
    check_vk(vkCreateImage(a->dev, &rt_ci, NULL, &a->rt_alias_img), "vkCreateImage(rt_alias)");

    VkMemoryRequirements req_depth, req_rt;
    vkGetImageMemoryRequirements(a->dev, a->depth_alias_img, &req_depth);
    vkGetImageMemoryRequirements(a->dev, a->rt_alias_img, &req_rt);

    a->alias_align = (req_depth.alignment > req_rt.alignment) ? req_depth.alignment
                                                              : req_rt.alignment;
    const VkDeviceSize raw_sz = (req_depth.size > req_rt.size) ? req_depth.size : req_rt.size;
    a->alias_alloc_sz = ((raw_sz + a->alias_align - 1u) / a->alias_align) * a->alias_align;
    const uint32_t shared_bits = req_depth.memoryTypeBits & req_rt.memoryTypeBits;

    const VkMemoryAllocateInfo alias_mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = a->alias_alloc_sz,
        .memoryTypeIndex =
            find_mem_type(&a->mem_props, shared_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &alias_mai, NULL, &a->alias_mem),
             "vkAllocateMemory(alias)");
    check_vk(vkBindImageMemory(a->dev, a->depth_alias_img, a->alias_mem, 0),
             "vkBindImageMemory(depth_alias)");
    check_vk(vkBindImageMemory(a->dev, a->rt_alias_img, a->alias_mem, 0),
             "vkBindImageMemory(rt_alias)");

    const VkImageViewCreateInfo dv_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = a->depth_alias_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &dv_ci, NULL, &a->depth_alias_view),
             "vkCreateImageView(depth_alias)");
    const VkImageViewCreateInfo rv_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = a->rt_alias_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &rv_ci, NULL, &a->rt_alias_view),
             "vkCreateImageView(rt_alias)");

    // 128x128 dummy color target for Pass 1
    const VkImageCreateInfo dum_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {RT_W, RT_H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(a->dev, &dum_ci, NULL, &a->dummy_img), "vkCreateImage(dummy)");
    VkMemoryRequirements req_dum;
    vkGetImageMemoryRequirements(a->dev, a->dummy_img, &req_dum);
    const VkMemoryAllocateInfo dum_mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req_dum.size,
        .memoryTypeIndex = find_mem_type(&a->mem_props, req_dum.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &dum_mai, NULL, &a->dummy_mem), "vkAllocateMemory(dummy)");
    check_vk(vkBindImageMemory(a->dev, a->dummy_img, a->dummy_mem, 0), "vkBindImageMemory(dummy)");
    const VkImageViewCreateInfo dum_vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = a->dummy_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &dum_vci, NULL, &a->dummy_view),
             "vkCreateImageView(dummy)");

    const VkSamplerCreateInfo samp_ci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    check_vk(vkCreateSampler(a->dev, &samp_ci, NULL, &a->sampler), "vkCreateSampler");

    // 2. SSBO-over-VB/IB buffer
    create_buffer(a, ALIAS_VB_BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                      VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->alias_vb_buf, &a->alias_vb_mem);

    // 3. Dynamic UBO buffer (4 aligned records)
    VkDeviceSize min_align = a->phys_props.limits.minUniformBufferOffsetAlignment;
    if (min_align < 256u) min_align = 256u;
    a->dyn_stride = (uint32_t)(((256u + min_align - 1u) / min_align) * min_align);
    const VkDeviceSize ubo_sz = (VkDeviceSize)a->dyn_stride * 4u;
    create_buffer(a, ubo_sz, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &a->dyn_ubo_buf, &a->dyn_ubo_mem);
    uint8_t *ubo_ptr = NULL;
    check_vk(vkMapMemory(a->dev, a->dyn_ubo_mem, 0, ubo_sz, 0, (void **)&ubo_ptr),
             "vkMapMemory(dyn_ubo)");
    memset(ubo_ptr, 0, (size_t)ubo_sz);
    const DynTileRecord recs[4] = {
        {{0.0f, -1.0f, 0.5f, -0.5f}, {228.0f / 255.0f, 36.0f / 255.0f, 44.0f / 255.0f, 1.0f}},
        {{0.5f, -1.0f, 1.0f, -0.5f}, {32.0f / 255.0f, 220.0f / 255.0f, 64.0f / 255.0f, 1.0f}},
        {{0.0f, -0.5f, 0.5f,  0.0f}, {36.0f / 255.0f, 84.0f / 255.0f, 232.0f / 255.0f, 1.0f}},
        {{0.5f, -0.5f, 1.0f,  0.0f}, {236.0f / 255.0f, 140.0f / 255.0f, 28.0f / 255.0f, 1.0f}},
    };
    for (uint32_t i = 0; i < 4u; ++i) {
        memcpy(ubo_ptr + (size_t)i * a->dyn_stride, &recs[i], sizeof(recs[i]));
    }
    vkUnmapMemory(a->dev, a->dyn_ubo_mem);

    // 4. Render passes
    // Pass 1: dummy color + depth_alias_img
    const VkAttachmentDescription p1_atts[2] = {
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {0, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
    };
    const VkAttachmentReference p1_col = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference p1_dep = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription p1_sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &p1_col,
        .pDepthStencilAttachment = &p1_dep,
    };
    const VkRenderPassCreateInfo p1_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = p1_atts,
        .subpassCount = 1,
        .pSubpasses = &p1_sub,
    };
    check_vk(vkCreateRenderPass(a->dev, &p1_rpci, NULL, &a->pass1_rp), "vkCreateRenderPass(p1)");
    const VkImageView p1_views[2] = {a->dummy_view, a->depth_alias_view};
    const VkFramebufferCreateInfo p1_fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = a->pass1_rp,
        .attachmentCount = 2,
        .pAttachments = p1_views,
        .width = RT_W,
        .height = RT_H,
        .layers = 1,
    };
    check_vk(vkCreateFramebuffer(a->dev, &p1_fbci, NULL, &a->pass1_fb), "vkCreateFramebuffer(p1)");

    // Pass 2: rt_alias_img (COLOR_ATTACHMENT_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL)
    const VkAttachmentDescription p2_att = {
        0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkAttachmentReference p2_col = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription p2_sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &p2_col,
    };
    const VkRenderPassCreateInfo p2_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &p2_att,
        .subpassCount = 1,
        .pSubpasses = &p2_sub,
    };
    check_vk(vkCreateRenderPass(a->dev, &p2_rpci, NULL, &a->pass2_rp), "vkCreateRenderPass(p2)");
    const VkFramebufferCreateInfo p2_fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = a->pass2_rp,
        .attachmentCount = 1,
        .pAttachments = &a->rt_alias_view,
        .width = RT_W,
        .height = RT_H,
        .layers = 1,
    };
    check_vk(vkCreateFramebuffer(a->dev, &p2_fbci, NULL, &a->pass2_fb), "vkCreateFramebuffer(p2)");

    // Swapchain render passes (Pass B clears -> COLOR_ATTACHMENT_OPTIMAL, Pass D loads -> PRESENT_SRC_KHR)
    const VkAttachmentDescription sw_att_clear = {
        0, a->swap_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkAttachmentDescription sw_att_load = {
        0, a->swap_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD,
        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    const VkSubpassDependency sw_dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };
    const VkRenderPassCreateInfo sw_clear_ci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att_clear,
        .subpassCount = 1,
        .pSubpasses = &p2_sub,
        .dependencyCount = 1,
        .pDependencies = &sw_dep,
    };
    const VkRenderPassCreateInfo sw_load_ci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att_load,
        .subpassCount = 1,
        .pSubpasses = &p2_sub,
        .dependencyCount = 1,
        .pDependencies = &sw_dep,
    };
    check_vk(vkCreateRenderPass(a->dev, &sw_clear_ci, NULL, &a->swap_rp_clear),
             "vkCreateRenderPass(sw_clear)");
    check_vk(vkCreateRenderPass(a->dev, &sw_load_ci, NULL, &a->swap_rp_load),
             "vkCreateRenderPass(sw_load)");

    for (uint32_t i = 0; i < a->image_count; ++i) {
        const VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = a->images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = a->swap_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        check_vk(vkCreateImageView(a->dev, &vci, NULL, &a->views[i]), "vkCreateImageView(swap)");
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = a->swap_rp_clear,
            .attachmentCount = 1,
            .pAttachments = &a->views[i],
            .width = a->swap_ext.width,
            .height = a->swap_ext.height,
            .layers = 1,
        };
        check_vk(vkCreateFramebuffer(a->dev, &fbci, NULL, &a->framebuffers[i]),
                 "vkCreateFramebuffer(swap)");
    }

    // 5. Pipelines
    const VkPipelineLayoutCreateInfo empty_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &empty_plci, NULL, &a->empty_pl),
             "vkCreatePipelineLayout(empty)");

    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    a->depth_pipe = build_gfx_pipeline(a, depth_pass_vert_spv, sizeof(depth_pass_vert_spv),
                                       depth_pass_frag_spv, sizeof(depth_pass_frag_spv),
                                       &empty_vi, RT_W, RT_H, true, a->empty_pl, a->pass1_rp);
    a->coral_pipe = build_gfx_pipeline(a, coral_vert_spv, sizeof(coral_vert_spv),
                                       coral_frag_spv, sizeof(coral_frag_spv),
                                       &empty_vi, RT_W, RT_H, false, a->empty_pl, a->pass2_rp);

    const VkVertexInputBindingDescription vb_bind = {0, 32, VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription vb_attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    const VkPipelineVertexInputStateCreateInfo vb_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vb_bind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vb_attrs,
    };
    a->alias_vb_pipe = build_gfx_pipeline(a, alias_vb_vert_spv, sizeof(alias_vb_vert_spv),
                                          alias_vb_frag_spv, sizeof(alias_vb_frag_spv),
                                          &vb_vi, a->swap_ext.width, a->swap_ext.height, false,
                                          a->empty_pl, a->swap_rp_clear);
    a->badge_pipe = build_gfx_pipeline(a, badge_vert_spv, sizeof(badge_vert_spv),
                                       badge_frag_spv, sizeof(badge_frag_spv),
                                       &empty_vi, a->swap_ext.width, a->swap_ext.height, false,
                                       a->empty_pl, a->swap_rp_load);

    // Compute gen_vb pipeline
    const VkDescriptorSetLayoutBinding gen_bind = {
        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
    };
    const VkDescriptorSetLayoutCreateInfo gen_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &gen_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &gen_dslci, NULL, &a->gen_dsl),
             "vkCreateDescriptorSetLayout(gen)");
    const VkPushConstantRange gen_pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GenPush)};
    const VkPipelineLayoutCreateInfo gen_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->gen_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &gen_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &gen_plci, NULL, &a->gen_pl),
             "vkCreatePipelineLayout(gen)");
    VkShaderModule g_mod = make_shader(a->dev, gen_vb_comp_spv, sizeof(gen_vb_comp_spv));
    const VkComputePipelineCreateInfo gen_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, g_mod, "main", NULL},
        .layout = a->gen_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &gen_cpci, NULL, &a->gen_pipe),
             "vkCreateComputePipelines(gen)");
    vkDestroyShaderModule(a->dev, g_mod, NULL);

    // compose_tex pipeline (samples rt_alias_img)
    const VkDescriptorSetLayoutBinding tex_bind = {
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
    };
    const VkDescriptorSetLayoutCreateInfo tex_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &tex_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &tex_dslci, NULL, &a->tex_dsl),
             "vkCreateDescriptorSetLayout(tex)");
    const VkPipelineLayoutCreateInfo tex_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->tex_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &tex_plci, NULL, &a->tex_pl),
             "vkCreatePipelineLayout(tex)");
    a->tex_pipe = build_gfx_pipeline(a, compose_tex_vert_spv, sizeof(compose_tex_vert_spv),
                                     compose_tex_frag_spv, sizeof(compose_tex_frag_spv),
                                     &empty_vi, a->swap_ext.width, a->swap_ext.height, false,
                                     a->tex_pl, a->swap_rp_clear);

    // dyn_ubo pipeline (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
    const VkDescriptorSetLayoutBinding dyn_bind = {
        0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL,
    };
    const VkDescriptorSetLayoutCreateInfo dyn_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dyn_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &dyn_dslci, NULL, &a->dyn_dsl),
             "vkCreateDescriptorSetLayout(dyn)");
    const VkPipelineLayoutCreateInfo dyn_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->dyn_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &dyn_plci, NULL, &a->dyn_pl),
             "vkCreatePipelineLayout(dyn)");
    a->dyn_pipe = build_gfx_pipeline(a, dyn_ubo_vert_spv, sizeof(dyn_ubo_vert_spv),
                                     dyn_ubo_frag_spv, sizeof(dyn_ubo_frag_spv),
                                     &empty_vi, a->swap_ext.width, a->swap_ext.height, false,
                                     a->dyn_pl, a->swap_rp_clear);

    // Descriptor pool & sets
    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 3,
        .poolSizeCount = 3,
        .pPoolSizes = pool_sizes,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");

    const VkDescriptorSetLayout dsls[3] = {a->gen_dsl, a->tex_dsl, a->dyn_dsl};
    VkDescriptorSet sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 3,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, sets), "vkAllocateDescriptorSets");
    a->gen_ds = sets[0];
    a->tex_ds = sets[1];
    a->dyn_ds = sets[2];

    const VkDescriptorBufferInfo bi_gen = {a->alias_vb_buf, 0, ALIAS_VB_BYTES};
    const VkDescriptorImageInfo ii_rt = {a->sampler, a->rt_alias_view,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo bi_dyn = {a->dyn_ubo_buf, 0, sizeof(DynTileRecord)};
    const VkWriteDescriptorSet writes[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->gen_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_gen, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->tex_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii_rt, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->dyn_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, NULL, &bi_dyn, NULL},
    };
    vkUpdateDescriptorSets(a->dev, 3, writes, 0, NULL);
}

static void draw_frame(App *a) {
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(pre)");
    check_vk(vkResetFences(a->dev, 1, &a->fence), "vkResetFences");

    uint32_t img_idx = 0;
    VkResult acq = vkAcquireNextImageKHR(a->dev, a->swapchain, UINT64_MAX, a->sem_acq,
                                         VK_NULL_HANDLE, &img_idx);
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        check_vk(acq, "vkAcquireNextImageKHR");
    }

    const VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    check_vk(vkResetCommandBuffer(a->cmd, 0), "vkResetCommandBuffer");
    check_vk(vkBeginCommandBuffer(a->cmd, &cbbi), "vkBeginCommandBuffer");

    // Pass 1: Depth-tested draw into depth_alias_img + 128x128 dummy color
    const VkClearValue p1_clears[2] = {
        {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
        {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    const VkRenderPassBeginInfo p1_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->pass1_rp,
        .framebuffer = a->pass1_fb,
        .renderArea = {{0, 0}, {RT_W, RT_H}},
        .clearValueCount = 2,
        .pClearValues = p1_clears,
    };
    vkCmdBeginRenderPass(a->cmd, &p1_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->depth_pipe);
    vkCmdDraw(a->cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    // Explicit aliasing handoff: depth_alias_img -> rt_alias_img (UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL)
    const VkMemoryBarrier alias_mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };
    const VkImageMemoryBarrier rt_init_bar = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->rt_alias_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 1, &alias_mbar, 0, NULL,
                         1, &rt_init_bar);

    // Pass 2: Clear rt_alias_img to Teal (20,180,190) and draw Coral (230,80,40) center tile
    const VkClearValue teal_clear = {
        .color = {.float32 = {20.0f / 255.0f, 180.0f / 255.0f, 190.0f / 255.0f, 1.0f}},
    };
    const VkRenderPassBeginInfo p2_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->pass2_rp,
        .framebuffer = a->pass2_fb,
        .renderArea = {{0, 0}, {RT_W, RT_H}},
        .clearValueCount = 1,
        .pClearValues = &teal_clear,
    };
    vkCmdBeginRenderPass(a->cmd, &p2_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->coral_pipe);
    vkCmdDraw(a->cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    const VkImageMemoryBarrier rt_read_bar = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = a->rt_alias_img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1,
                         &rt_read_bar);

    // Pass A (Compute): populate alias_vb with Q2 Indigo vertices + indices
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gen_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gen_pl, 0, 1, &a->gen_ds, 0,
                            NULL);
    const GenPush gp0 = {.mode = 0u};
    vkCmdPushConstants(a->cmd, a->gen_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp0), &gp0);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    const VkBufferMemoryBarrier vb_to_gfx = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->alias_vb_buf,
        .offset = 0,
        .size = ALIAS_VB_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, NULL, 1, &vb_to_gfx, 0, NULL);

    // Pass B (Swapchain Pass 1): draw Q0 (rt_alias_img), Q1 (4 dynamic UBO offsets), Q2 (alias_vb)
    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo sw_p1 = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp_clear,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &sw_p1, VK_SUBPASS_CONTENTS_INLINE);

    // Q0: sample aliased color RT
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->tex_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->tex_pl, 0, 1, &a->tex_ds,
                            0, NULL);
    vkCmdDraw(a->cmd, 6, 1, 0, 0);

    // Q1: 4 sub-tiles via dynamic UBO ring offsets
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->dyn_pipe);
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t dyn_off = i * a->dyn_stride;
        vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->dyn_pl, 0, 1,
                                &a->dyn_ds, 1, &dyn_off);
        vkCmdDraw(a->cmd, 6, 1, 0, 0);
    }

    // Q2: indexed draw from alias_vb
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->alias_vb_pipe);
    const VkDeviceSize vb_off = 0;
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->alias_vb_buf, &vb_off);
    vkCmdBindIndexBuffer(a->cmd, a->alias_vb_buf, ALIAS_IB_OFFSET, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(a->cmd, 6, 1, 0, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    // Barrier VERTEX_INPUT -> COMPUTE before overwriting alias_vb
    const VkBufferMemoryBarrier vb_to_comp = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->alias_vb_buf,
        .offset = 0,
        .size = ALIAS_VB_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &vb_to_comp, 0, NULL);

    // Pass C (Compute): overwrite SAME alias_vb offsets with Q3 Gold vertices + indices
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gen_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->gen_pl, 0, 1, &a->gen_ds, 0,
                            NULL);
    const GenPush gp1 = {.mode = 1u};
    vkCmdPushConstants(a->cmd, a->gen_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp1), &gp1);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, NULL, 1, &vb_to_gfx, 0, NULL);

    // Pass D (Swapchain Pass 2): load previous quadrants, draw Q3 from overwritten alias_vb + badge
    const VkRenderPassBeginInfo sw_p2 = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp_load,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 0,
        .pClearValues = NULL,
    };
    vkCmdBeginRenderPass(a->cmd, &sw_p2, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->alias_vb_pipe);
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->alias_vb_buf, &vb_off);
    vkCmdBindIndexBuffer(a->cmd, a->alias_vb_buf, ALIAS_IB_OFFSET, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(a->cmd, 6, 1, 0, 0, 0);

    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->badge_pipe);
    vkCmdDraw(a->cmd, 6, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    check_vk(vkEndCommandBuffer(a->cmd), "vkEndCommandBuffer");

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_acq,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_ren[img_idx],
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub, a->fence), "vkQueueSubmit");

    const VkPresentInfoKHR pres = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_ren[img_idx],
        .swapchainCount = 1,
        .pSwapchains = &a->swapchain,
        .pImageIndices = &img_idx,
    };
    VkResult pr = vkQueuePresentKHR(a->queue, &pres);
    if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
        check_vk(pr, "vkQueuePresentKHR");
    }
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->dyn_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->dyn_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->dyn_dsl, NULL);
    vkDestroyPipeline(a->dev, a->tex_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->tex_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->tex_dsl, NULL);
    vkDestroyPipeline(a->dev, a->gen_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->gen_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->gen_dsl, NULL);
    vkDestroyPipeline(a->dev, a->badge_pipe, NULL);
    vkDestroyPipeline(a->dev, a->alias_vb_pipe, NULL);
    vkDestroyPipeline(a->dev, a->coral_pipe, NULL);
    vkDestroyPipeline(a->dev, a->depth_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->empty_pl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp_load, NULL);
    vkDestroyRenderPass(a->dev, a->swap_rp_clear, NULL);
    vkDestroyFramebuffer(a->dev, a->pass2_fb, NULL);
    vkDestroyRenderPass(a->dev, a->pass2_rp, NULL);
    vkDestroyFramebuffer(a->dev, a->pass1_fb, NULL);
    vkDestroyRenderPass(a->dev, a->pass1_rp, NULL);
    vkDestroyBuffer(a->dev, a->dyn_ubo_buf, NULL);
    vkFreeMemory(a->dev, a->dyn_ubo_mem, NULL);
    vkDestroyBuffer(a->dev, a->alias_vb_buf, NULL);
    vkFreeMemory(a->dev, a->alias_vb_mem, NULL);
    vkDestroySampler(a->dev, a->sampler, NULL);
    vkDestroyImageView(a->dev, a->dummy_view, NULL);
    vkDestroyImage(a->dev, a->dummy_img, NULL);
    vkFreeMemory(a->dev, a->dummy_mem, NULL);
    vkDestroyImageView(a->dev, a->rt_alias_view, NULL);
    vkDestroyImage(a->dev, a->rt_alias_img, NULL);
    vkDestroyImageView(a->dev, a->depth_alias_view, NULL);
    vkDestroyImage(a->dev, a->depth_alias_img, NULL);
    vkFreeMemory(a->dev, a->alias_mem, NULL);
    vkDestroyFence(a->dev, a->fence, NULL);
    vkDestroySemaphore(a->dev, a->sem_acq, NULL);
    vkDestroyCommandPool(a->dev, a->cmd_pool, NULL);
    vkDestroySwapchainKHR(a->dev, a->swapchain, NULL);
    vkDestroyDevice(a->dev, NULL);
    vkDestroySurfaceKHR(a->instance, a->surface, NULL);
    vkDestroyInstance(a->instance, NULL);
}

int main(int argc, char *argv[]) {
    bool ctest_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ctest") == 0) {
            ctest_mode = true;
        }
    }

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    App app;
    memset(&app, 0, sizeof(app));
    init_vulkan(&app);
    setup_resources_and_pipelines(&app);

    uint32_t frames_done = 0;
    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        draw_frame(&app);
        frames_done = frame + 1u;
        if (ctest_mode && frames_done >= CTEST_FRAMES) {
            break;
        }
    }

    const bool ok = (frames_done >= CTEST_FRAMES);
    FILE *fp = fopen("sdmc:/mem_alias_cts.txt", "w");
    if (fp) {
        fprintf(fp, "%s frames=%u ext=%ux%u alias_bytes=%llu alias_align=%llu dyn_stride=%u\n",
                ok ? "MEM_ALIAS_CTS_PASS" : "MEM_ALIAS_CTS_FAIL", frames_done,
                app.swap_ext.width, app.swap_ext.height,
                (unsigned long long)app.alias_alloc_sz, (unsigned long long)app.alias_align,
                app.dyn_stride);
        fclose(fp);
    }

    cleanup(&app);
    return ok ? 0 : 1;
}
