// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Switch 2 4x MSAA, MRT & Partial Scissor Clear Conformance Test (OunceVK / Vulkan 1.3):
//   1. Queries physical device MSAA support (4x preferred, 2x fallback).
//   2. 128x128 4x MSAA MRT render pass (2 RGBA8 color + D32 depth):
//      - Clears MRT0 to Blue (20,40,220) and MRT1 to Gold (220,200,20).
//      - Sets dynamic scissor to right half [64,0,64,128] and issues vkCmdClearAttachments
//        on MRT0 ONLY to Green (30,220,60).
//      - Restores full scissor and draws a diagonal Red triangle in the bottom strip with
//        4x MSAA (colorWriteMask=0 on MRT1 so MRT1 stays Gold).
//   3. Resolves 4x MRT0 -> 1x res0 and 4x MRT1 -> 1x res1 via vkCmdResolveImage.
//   4. Compute shader verifies res0 left/right/edge-blend & res1 preservation; Swapchain compose
//      pass renders 4 deterministic quadrants + center green/red status badge.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "compose_frag_spv.h"
#include "compose_vert_spv.h"
#include "edge_frag_spv.h"
#include "edge_vert_spv.h"
#include "verify_msaa_comp_spv.h"

#define MAX_IMAGES 8u
#define RT_W 128u
#define RT_H 128u
#define VERIFY_BYTES 16u
#define CTEST_FRAMES 4u

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties phys_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t qfam;
    VkDevice dev;
    VkQueue queue;
    VkSampleCountFlagBits msaa_samples;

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

    // 4x MSAA offscreen MRT + depth
    VkImage mrt0_img, mrt1_img, depth_img;
    VkDeviceMemory mrt0_mem, mrt1_mem, depth_mem;
    VkImageView mrt0_view, mrt1_view, depth_view;

    // 1x resolved images
    VkImage res0_img, res1_img;
    VkDeviceMemory res0_mem, res1_mem;
    VkImageView res0_view, res1_view;
    VkSampler sampler;

    // Host-visible verification SSBO
    VkBuffer verify_buf;
    VkDeviceMemory verify_mem;
    volatile uint32_t *verify_words;

    // Offscreen MSAA pass
    VkRenderPass off_rp;
    VkFramebuffer off_fb;
    VkPipelineLayout edge_pl;
    VkPipeline edge_pipe;

    // Compute verification
    VkDescriptorSetLayout ver_dsl;
    VkPipelineLayout ver_pl;
    VkPipeline ver_pipe;

    // Swapchain compose pass
    VkRenderPass swap_rp;
    VkDescriptorSetLayout comp_dsl;
    VkPipelineLayout comp_pl;
    VkPipeline comp_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet ver_ds;
    VkDescriptorSet comp_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("msaa_resolve_cts: %s failed (%d)\n", what, (int)r);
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
    printf("msaa_resolve_cts: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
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

static void create_image2d(App *a, uint32_t w, uint32_t h, VkFormat fmt,
                           VkSampleCountFlagBits samples, VkImageUsageFlags usage,
                           VkImageAspectFlags aspect, VkImage *out_img, VkDeviceMemory *out_mem,
                           VkImageView *out_view) {
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = samples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    check_vk(vkCreateImage(a->dev, &ici, NULL, out_img), "vkCreateImage");
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(a->dev, *out_img, &mr);
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex =
            find_mem_type(&a->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    check_vk(vkAllocateMemory(a->dev, &mai, NULL, out_mem), "vkAllocateMemory(img)");
    check_vk(vkBindImageMemory(a->dev, *out_img, *out_mem, 0), "vkBindImageMemory");

    const VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    check_vk(vkCreateImageView(a->dev, &vci, NULL, out_view), "vkCreateImageView");
}

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "msaa_resolve_cts",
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

    const VkSampleCountFlags both = a->phys_props.limits.framebufferColorSampleCounts &
                                    a->phys_props.limits.framebufferDepthSampleCounts;
    if (both & VK_SAMPLE_COUNT_4_BIT) {
        a->msaa_samples = VK_SAMPLE_COUNT_4_BIT;
    } else if (both & VK_SAMPLE_COUNT_2_BIT) {
        a->msaa_samples = VK_SAMPLE_COUNT_2_BIT;
    } else {
        printf("msaa_resolve_cts: no 4x or 2x MSAA support (color=0x%x depth=0x%x)\n",
               a->phys_props.limits.framebufferColorSampleCounts,
               a->phys_props.limits.framebufferDepthSampleCounts);
        FILE *fp = fopen("sdmc:/msaa_resolve_cts.txt", "w");
        if (fp) {
            fprintf(fp, "MSAA_RESOLVE_CTS_FAIL no_msaa_support\n");
            fclose(fp);
        }
        exit(1);
    }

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

static void setup_resources_and_pipelines(App *a) {
    create_image2d(a, RT_W, RT_H, VK_FORMAT_R8G8B8A8_UNORM, a->msaa_samples,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &a->mrt0_img, &a->mrt0_mem, &a->mrt0_view);
    create_image2d(a, RT_W, RT_H, VK_FORMAT_R8G8B8A8_UNORM, a->msaa_samples,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &a->mrt1_img, &a->mrt1_mem, &a->mrt1_view);
    create_image2d(a, RT_W, RT_H, VK_FORMAT_D32_SFLOAT, a->msaa_samples,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                   &a->depth_img, &a->depth_mem, &a->depth_view);

    create_image2d(a, RT_W, RT_H, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &a->res0_img, &a->res0_mem, &a->res0_view);
    create_image2d(a, RT_W, RT_H, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &a->res1_img, &a->res1_mem, &a->res1_view);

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

    create_buffer(a, VERIFY_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &a->verify_buf, &a->verify_mem);
    void *vmapped = NULL;
    check_vk(vkMapMemory(a->dev, a->verify_mem, 0, VERIFY_BYTES, 0, &vmapped),
             "vkMapMemory(verify)");
    memset(vmapped, 0, VERIFY_BYTES);
    a->verify_words = (volatile uint32_t *)vmapped;

    // Offscreen 4x MSAA MRT render pass
    const VkAttachmentDescription off_atts[3] = {
        {0, VK_FORMAT_R8G8B8A8_UNORM, a->msaa_samples, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {0, VK_FORMAT_R8G8B8A8_UNORM, a->msaa_samples, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {0, VK_FORMAT_D32_SFLOAT, a->msaa_samples, VK_ATTACHMENT_LOAD_OP_CLEAR,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
    };
    const VkAttachmentReference col_refs[2] = {
        {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    };
    const VkAttachmentReference depth_ref = {2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription off_sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 2,
        .pColorAttachments = col_refs,
        .pDepthStencilAttachment = &depth_ref,
    };
    const VkRenderPassCreateInfo off_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 3,
        .pAttachments = off_atts,
        .subpassCount = 1,
        .pSubpasses = &off_sub,
    };
    check_vk(vkCreateRenderPass(a->dev, &off_rpci, NULL, &a->off_rp), "vkCreateRenderPass(off)");

    const VkImageView off_views[3] = {a->mrt0_view, a->mrt1_view, a->depth_view};
    const VkFramebufferCreateInfo off_fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = a->off_rp,
        .attachmentCount = 3,
        .pAttachments = off_views,
        .width = RT_W,
        .height = RT_H,
        .layers = 1,
    };
    check_vk(vkCreateFramebuffer(a->dev, &off_fbci, NULL, &a->off_fb), "vkCreateFramebuffer(off)");

    // Edge triangle MSAA pipeline (writes MRT0 only; MRT1 colorWriteMask=0)
    const VkPipelineLayoutCreateInfo empty_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &empty_plci, NULL, &a->edge_pl),
             "vkCreatePipelineLayout(edge)");
    VkShaderModule e_vs = make_shader(a->dev, edge_vert_spv, sizeof(edge_vert_spv));
    VkShaderModule e_fs = make_shader(a->dev, edge_frag_spv, sizeof(edge_frag_spv));
    const VkPipelineShaderStageCreateInfo e_stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         e_vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         e_fs, "main", NULL},
    };
    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkViewport off_vp = {0.0f, 0.0f, (float)RT_W, (float)RT_H, 0.0f, 1.0f};
    const VkPipelineViewportStateCreateInfo off_vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &off_vp,
        .scissorCount = 1,
        .pScissors = NULL,
    };
    const VkDynamicState dyn_sc = VK_DYNAMIC_STATE_SCISSOR;
    const VkPipelineDynamicStateCreateInfo dyn_st = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 1,
        .pDynamicStates = &dyn_sc,
    };
    const VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms_off = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = a->msaa_samples,
    };
    const VkPipelineDepthStencilStateCreateInfo ds_off = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState off_cbas[2] = {
        {.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT},
        {.colorWriteMask = 0},
    };
    const VkPipelineColorBlendStateCreateInfo off_cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = off_cbas,
    };
    const VkGraphicsPipelineCreateInfo off_gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = e_stages,
        .pVertexInputState = &empty_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &off_vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms_off,
        .pDepthStencilState = &ds_off,
        .pColorBlendState = &off_cb,
        .pDynamicState = &dyn_st,
        .layout = a->edge_pl,
        .renderPass = a->off_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &off_gpci, NULL, &a->edge_pipe),
             "vkCreateGraphicsPipelines(edge)");
    vkDestroyShaderModule(a->dev, e_vs, NULL);
    vkDestroyShaderModule(a->dev, e_fs, NULL);

    // Swapchain render pass + framebuffers
    const VkAttachmentDescription sw_att = {
        .format = a->swap_fmt,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    };
    const VkAttachmentReference sw_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription sw_sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &sw_ref,
    };
    const VkSubpassDependency sw_dep = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    };
    const VkRenderPassCreateInfo sw_rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att,
        .subpassCount = 1,
        .pSubpasses = &sw_sub,
        .dependencyCount = 1,
        .pDependencies = &sw_dep,
    };
    check_vk(vkCreateRenderPass(a->dev, &sw_rpci, NULL, &a->swap_rp), "vkCreateRenderPass(swap)");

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
            .renderPass = a->swap_rp,
            .attachmentCount = 1,
            .pAttachments = &a->views[i],
            .width = a->swap_ext.width,
            .height = a->swap_ext.height,
            .layers = 1,
        };
        check_vk(vkCreateFramebuffer(a->dev, &fbci, NULL, &a->framebuffers[i]),
                 "vkCreateFramebuffer(swap)");
    }

    // Compute verify pipeline
    const VkDescriptorSetLayoutBinding ver_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    const VkDescriptorSetLayoutCreateInfo ver_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = ver_binds,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &ver_dslci, NULL, &a->ver_dsl),
             "vkCreateDescriptorSetLayout(ver)");
    const VkPipelineLayoutCreateInfo ver_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->ver_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &ver_plci, NULL, &a->ver_pl),
             "vkCreatePipelineLayout(ver)");
    VkShaderModule v_mod = make_shader(a->dev, verify_msaa_comp_spv, sizeof(verify_msaa_comp_spv));
    const VkComputePipelineCreateInfo ver_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, v_mod, "main", NULL},
        .layout = a->ver_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &ver_cpci, NULL, &a->ver_pipe),
             "vkCreateComputePipelines(ver)");
    vkDestroyShaderModule(a->dev, v_mod, NULL);

    // Compose graphics pipeline
    const VkDescriptorSetLayoutBinding comp_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
    };
    const VkDescriptorSetLayoutCreateInfo comp_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = comp_binds,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &comp_dslci, NULL, &a->comp_dsl),
             "vkCreateDescriptorSetLayout(comp)");
    const VkPipelineLayoutCreateInfo comp_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->comp_dsl,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &comp_plci, NULL, &a->comp_pl),
             "vkCreatePipelineLayout(comp)");

    VkShaderModule c_vs = make_shader(a->dev, compose_vert_spv, sizeof(compose_vert_spv));
    VkShaderModule c_fs = make_shader(a->dev, compose_frag_spv, sizeof(compose_frag_spv));
    const VkPipelineShaderStageCreateInfo c_stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         c_vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         c_fs, "main", NULL},
    };
    const VkViewport sw_vp = {0.0f, 0.0f, (float)a->swap_ext.width, (float)a->swap_ext.height, 0.0f,
                              1.0f};
    const VkRect2D sw_sc = {{0, 0}, a->swap_ext};
    const VkPipelineViewportStateCreateInfo sw_vpst = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &sw_vp,
        .scissorCount = 1,
        .pScissors = &sw_sc,
    };
    const VkPipelineMultisampleStateCreateInfo ms_1x = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineColorBlendAttachmentState sw_cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo sw_cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_cba,
    };
    const VkGraphicsPipelineCreateInfo comp_gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = c_stages,
        .pVertexInputState = &empty_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &sw_vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms_1x,
        .pColorBlendState = &sw_cb,
        .layout = a->comp_pl,
        .renderPass = a->swap_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &comp_gpci, NULL, &a->comp_pipe),
             "vkCreateGraphicsPipelines(comp)");
    vkDestroyShaderModule(a->dev, c_vs, NULL);
    vkDestroyShaderModule(a->dev, c_fs, NULL);

    // Descriptors
    const VkDescriptorPoolSize pool_sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");

    const VkDescriptorSetLayout dsls[2] = {a->ver_dsl, a->comp_dsl};
    VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 2,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, sets), "vkAllocateDescriptorSets");
    a->ver_ds = sets[0];
    a->comp_ds = sets[1];

    const VkDescriptorImageInfo ii0 = {a->sampler, a->res0_view,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ii1 = {a->sampler, a->res1_view,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo vbi = {a->verify_buf, 0, VERIFY_BYTES};
    const VkWriteDescriptorSet writes[6] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->ver_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii0, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->ver_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii1, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->ver_ds, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &vbi, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->comp_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii0, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->comp_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii1, NULL, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->comp_ds, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &vbi, NULL},
    };
    vkUpdateDescriptorSets(a->dev, 6, writes, 0, NULL);
}

static bool draw_frame(App *a, uint32_t frame) {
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

    // 1. 4x MSAA MRT render pass
    const VkClearValue off_clears[3] = {
        {.color = {.float32 = {20.0f / 255.0f, 40.0f / 255.0f, 220.0f / 255.0f, 1.0f}}},
        {.color = {.float32 = {220.0f / 255.0f, 200.0f / 255.0f, 20.0f / 255.0f, 1.0f}}},
        {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    const VkRenderPassBeginInfo off_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->off_rp,
        .framebuffer = a->off_fb,
        .renderArea = {{0, 0}, {RT_W, RT_H}},
        .clearValueCount = 3,
        .pClearValues = off_clears,
    };
    vkCmdBeginRenderPass(a->cmd, &off_rpbi, VK_SUBPASS_CONTENTS_INLINE);

    // Partial scissor clear on MRT0 right half ONLY
    const VkRect2D right_half = {{(int32_t)(RT_W / 2u), 0}, {RT_W / 2u, RT_H}};
    vkCmdSetScissor(a->cmd, 0, 1, &right_half);
    const VkClearAttachment ca_mrt0 = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .colorAttachment = 0,
        .clearValue = {.color = {.float32 = {30.0f / 255.0f, 220.0f / 255.0f, 60.0f / 255.0f, 1.0f}}},
    };
    const VkClearRect cr_right = {right_half, 0, 1};
    vkCmdClearAttachments(a->cmd, 1, &ca_mrt0, 1, &cr_right);

    // Full scissor + MSAA edge-coverage triangle draw
    const VkRect2D full_rect = {{0, 0}, {RT_W, RT_H}};
    vkCmdSetScissor(a->cmd, 0, 1, &full_rect);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->edge_pipe);
    vkCmdDraw(a->cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd);

    // 2. Barriers before vkCmdResolveImage
    const VkImageMemoryBarrier pre_resolve[4] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         a->mrt0_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         a->mrt1_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED,
         VK_QUEUE_FAMILY_IGNORED, a->res0_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED,
         VK_QUEUE_FAMILY_IGNORED, a->res1_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 4, pre_resolve);

    const VkImageResolve resolve_reg = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffset = {0, 0, 0},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffset = {0, 0, 0},
        .extent = {RT_W, RT_H, 1},
    };
    vkCmdResolveImage(a->cmd, a->mrt0_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, a->res0_img,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &resolve_reg);
    vkCmdResolveImage(a->cmd, a->mrt1_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, a->res1_img,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &resolve_reg);

    // 3. Barrier resolved images -> COMPUTE | FRAGMENT shader read
    const VkImageMemoryBarrier post_resolve[2] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         a->res0_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
         a->res1_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, NULL, 0, NULL, 2, post_resolve);

    // 4. Compute verification pass
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->ver_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->ver_pl, 0, 1, &a->ver_ds,
                            0, NULL);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    const VkBufferMemoryBarrier ver_bar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->verify_buf,
        .offset = 0,
        .size = VERIFY_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                         NULL, 1, &ver_bar, 0, NULL);

    // 5. Swapchain compose pass
    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo sw_rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &sw_rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->comp_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->comp_pl, 0, 1, &a->comp_ds,
                            0, NULL);
    vkCmdDraw(a->cmd, 3, 1, 0, 0);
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

    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences(post)");
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    const uint32_t ok = a->verify_words[0];
    const uint32_t flags = a->verify_words[1];
    const uint32_t blends = a->verify_words[2];
    const uint32_t reds = a->verify_words[3];
    printf("msaa_resolve_cts: frame=%u samples=%u ok=%u flags=0x%x blends=%u reds=%u\n", frame,
           (unsigned)a->msaa_samples, ok, flags, blends, reds);
    return ok == 1u;
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->comp_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->comp_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->comp_dsl, NULL);
    vkDestroyPipeline(a->dev, a->ver_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->ver_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->ver_dsl, NULL);
    vkDestroyPipeline(a->dev, a->edge_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->edge_pl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    vkDestroyFramebuffer(a->dev, a->off_fb, NULL);
    vkDestroyRenderPass(a->dev, a->off_rp, NULL);
    vkUnmapMemory(a->dev, a->verify_mem);
    vkDestroyBuffer(a->dev, a->verify_buf, NULL);
    vkFreeMemory(a->dev, a->verify_mem, NULL);
    vkDestroySampler(a->dev, a->sampler, NULL);
    vkDestroyImageView(a->dev, a->res1_view, NULL);
    vkDestroyImage(a->dev, a->res1_img, NULL);
    vkFreeMemory(a->dev, a->res1_mem, NULL);
    vkDestroyImageView(a->dev, a->res0_view, NULL);
    vkDestroyImage(a->dev, a->res0_img, NULL);
    vkFreeMemory(a->dev, a->res0_mem, NULL);
    vkDestroyImageView(a->dev, a->depth_view, NULL);
    vkDestroyImage(a->dev, a->depth_img, NULL);
    vkFreeMemory(a->dev, a->depth_mem, NULL);
    vkDestroyImageView(a->dev, a->mrt1_view, NULL);
    vkDestroyImage(a->dev, a->mrt1_img, NULL);
    vkFreeMemory(a->dev, a->mrt1_mem, NULL);
    vkDestroyImageView(a->dev, a->mrt0_view, NULL);
    vkDestroyImage(a->dev, a->mrt0_img, NULL);
    vkFreeMemory(a->dev, a->mrt0_mem, NULL);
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

    bool all_ok = true;
    uint32_t frames_done = 0;

    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        if (!draw_frame(&app, frame)) {
            all_ok = false;
        }
        frames_done = frame + 1u;
        if (ctest_mode && frames_done >= CTEST_FRAMES) {
            break;
        }
    }

    all_ok = all_ok && (frames_done >= CTEST_FRAMES);
    FILE *fp = fopen("sdmc:/msaa_resolve_cts.txt", "w");
    if (fp) {
        fprintf(fp, "%s frames=%u samples=%u flags=0x%x blends=%u reds=%u\n",
                all_ok ? "MSAA_RESOLVE_CTS_PASS" : "MSAA_RESOLVE_CTS_FAIL", frames_done,
                (unsigned)app.msaa_samples, app.verify_words[1], app.verify_words[2],
                app.verify_words[3]);
        fclose(fp);
    }

    cleanup(&app);
    return all_ok ? 0 : 1;
}
