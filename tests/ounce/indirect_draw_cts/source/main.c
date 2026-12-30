// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Switch 2 Indirect Draw Edge-Case Conformance Test (OunceVK / Vulkan 1.3):
//   1. Queries vkGetPhysicalDeviceFeatures2 + VkPhysicalDeviceVulkan12Features for
//      multiDrawIndirect, drawIndirectFirstInstance, and drawIndirectCount.
//   2. Strided vkCmdDrawIndirect (drawCount=3, stride=32, firstInstance={1,2,3}) skipping
//      poison slot 0 in instance-rate VB.
//   3. vkCmdDrawIndexedIndirect (firstIndex=3, vertexOffset=4, UINT16) skipping poison [0..3].
//   4. vkCmdDrawIndirectCount edge cases:
//      - count=0 (maxDrawCount=4) with fullscreen poison red quads -> 0 draws execute.
//      - count=2 < maxDrawCount=4 -> slots 0..1 draw Cyan/Magenta, slots 2..3 poison skipped.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "badge_frag_spv.h"
#include "badge_vert_spv.h"
#include "gen_indirect_comp_spv.h"
#include "idx_draw_frag_spv.h"
#include "idx_draw_vert_spv.h"
#include "inst_draw_frag_spv.h"
#include "inst_draw_vert_spv.h"

#define MAX_IMAGES 8u
#define CTEST_FRAMES 4u

typedef struct {
    float v0[4];
    float v1[4];
} Vec4Pair;

typedef struct {
    uint32_t check_nonzero_inst;
} InstPush;

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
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

    // Indirect & count buffers (compute-populated)
    VkBuffer strided_ind_buf;
    VkDeviceMemory strided_ind_mem;
    VkBuffer idx_ind_buf;
    VkDeviceMemory idx_ind_mem;
    VkBuffer poison_ind_buf;
    VkDeviceMemory poison_ind_mem;
    VkBuffer partial_ind_buf;
    VkDeviceMemory partial_ind_mem;
    VkBuffer count_buf;
    VkDeviceMemory count_mem;

    // Vertex / index buffers
    VkBuffer inst_vb1_buf;
    VkDeviceMemory inst_vb1_mem;
    VkBuffer inst_vb2_buf;
    VkDeviceMemory inst_vb2_mem;
    VkBuffer poison_vb3_buf;
    VkDeviceMemory poison_vb3_mem;
    VkBuffer idx_vb_buf;
    VkDeviceMemory idx_vb_mem;
    VkBuffer idx_ib_buf;
    VkDeviceMemory idx_ib_mem;

    VkRenderPass swap_rp;
    VkDescriptorSetLayout comp_dsl;
    VkPipelineLayout comp_pl;
    VkPipeline comp_pipe;

    VkPipelineLayout inst_pl;
    VkPipeline inst_pipe;
    VkPipelineLayout empty_pl;
    VkPipeline idx_pipe;
    VkPipeline badge_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet comp_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("indirect_draw_cts: %s failed (%d)\n", what, (int)r);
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
    printf("indirect_draw_cts: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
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

static void upload_host_buf(App *a, VkDeviceSize size, VkBufferUsageFlags usage, const void *src,
                            VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    create_buffer(a, size, usage,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  out_buf, out_mem);
    void *p = NULL;
    check_vk(vkMapMemory(a->dev, *out_mem, 0, size, 0, &p), "vkMapMemory");
    memcpy(p, src, (size_t)size);
    vkUnmapMemory(a->dev, *out_mem);
}

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "indirect_draw_cts",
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
    vkGetPhysicalDeviceMemoryProperties(a->phys, &a->mem_props);
    a->qfam = 0;

    VkPhysicalDeviceVulkan12Features q_v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    };
    VkPhysicalDeviceFeatures2 q_f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &q_v12,
    };
    vkGetPhysicalDeviceFeatures2(a->phys, &q_f2);
    if (!q_f2.features.multiDrawIndirect || !q_f2.features.drawIndirectFirstInstance ||
        !q_v12.drawIndirectCount) {
        printf("indirect_draw_cts: FAIL missing required features "
               "(multiDrawIndirect=%u firstInstance=%u drawIndirectCount=%u)\n",
               q_f2.features.multiDrawIndirect, q_f2.features.drawIndirectFirstInstance,
               q_v12.drawIndirectCount);
        FILE *fp = fopen("sdmc:/indirect_draw_cts.txt", "w");
        if (fp) {
            fprintf(fp,
                    "INDIRECT_DRAW_CTS_FAIL missing_features multi=%u firstInst=%u count=%u\n",
                    q_f2.features.multiDrawIndirect, q_f2.features.drawIndirectFirstInstance,
                    q_v12.drawIndirectCount);
            fclose(fp);
        }
        exit(1);
    }

    VkPhysicalDeviceVulkan12Features en_v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .drawIndirectCount = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 en_f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &en_v12,
        .features =
            {
                .multiDrawIndirect = VK_TRUE,
                .drawIndirectFirstInstance = VK_TRUE,
            },
    };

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
        .pNext = &en_f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
        .pEnabledFeatures = NULL,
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

static VkPipeline build_gfx_pipe(App *a, const uint32_t *vs_code, size_t vs_sz,
                                   const uint32_t *fs_code, size_t fs_sz,
                                   const VkPipelineVertexInputStateCreateInfo *vi,
                                   VkPipelineLayout pl) {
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
    const VkViewport vp = {0.0f, 0.0f, (float)a->swap_ext.width, (float)a->swap_ext.height, 0.0f,
                           1.0f};
    const VkRect2D sc = {{0, 0}, a->swap_ext};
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
        .pColorBlendState = &cb,
        .layout = pl,
        .renderPass = a->swap_rp,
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
    // 1. Indirect & count buffers
    const VkBufferUsageFlags ind_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    create_buffer(a, 96, ind_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->strided_ind_buf,
                  &a->strided_ind_mem);
    create_buffer(a, 64, ind_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->idx_ind_buf,
                  &a->idx_ind_mem);
    create_buffer(a, 64, ind_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->poison_ind_buf,
                  &a->poison_ind_mem);
    create_buffer(a, 64, ind_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->partial_ind_buf,
                  &a->partial_ind_mem);
    create_buffer(a, 512, ind_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->count_buf,
                  &a->count_mem);

    // 2. Instance-rate VBs
    const Vec4Pair vb1_data[4] = {
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}}, // slot 0: POISON fullscreen red
        {{-1.0f, -1.0f, 0.0f, -0.66f},
         {230.0f / 255.0f, 60.0f / 255.0f, 40.0f / 255.0f, 1.0f}}, // slot 1: Q0 top
        {{-1.0f, -0.66f, 0.0f, -0.33f},
         {40.0f / 255.0f, 220.0f / 255.0f, 70.0f / 255.0f, 1.0f}}, // slot 2: Q0 mid
        {{-1.0f, -0.33f, 0.0f, 0.0f},
         {40.0f / 255.0f, 90.0f / 255.0f, 230.0f / 255.0f, 1.0f}}, // slot 3: Q0 bot
    };
    upload_host_buf(a, sizeof(vb1_data), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb1_data,
                    &a->inst_vb1_buf, &a->inst_vb1_mem);

    const Vec4Pair vb2_data[4] = {
        {{-1.0f, 0.0f, 0.0f, 1.0f},
         {30.0f / 255.0f, 210.0f / 255.0f, 220.0f / 255.0f, 1.0f}}, // slot 0: Q2 Cyan
        {{0.0f, 0.0f, 1.0f, 1.0f},
         {215.0f / 255.0f, 50.0f / 255.0f, 210.0f / 255.0f, 1.0f}}, // slot 1: Q3 Magenta
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},     // slot 2: POISON
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},     // slot 3: POISON
    };
    upload_host_buf(a, sizeof(vb2_data), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb2_data,
                    &a->inst_vb2_buf, &a->inst_vb2_mem);

    const Vec4Pair vb3_poison[4] = {
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f, -1.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
    };
    upload_host_buf(a, sizeof(vb3_poison), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb3_poison,
                    &a->poison_vb3_buf, &a->poison_vb3_mem);

    // 3. Indexed VB & IB (vertices 0..3 poison red, 4..7 Q1 Gold)
    const Vec4Pair idx_vb_data[8] = {
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ 1.0f,  1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-1.0f,  1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{0.0f, -1.0f, 0.0f, 1.0f}, {235.0f / 255.0f, 195.0f / 255.0f, 30.0f / 255.0f, 1.0f}},
        {{1.0f, -1.0f, 0.0f, 1.0f}, {235.0f / 255.0f, 195.0f / 255.0f, 30.0f / 255.0f, 1.0f}},
        {{1.0f,  0.0f, 0.0f, 1.0f}, {235.0f / 255.0f, 195.0f / 255.0f, 30.0f / 255.0f, 1.0f}},
        {{0.0f,  0.0f, 0.0f, 1.0f}, {235.0f / 255.0f, 195.0f / 255.0f, 30.0f / 255.0f, 1.0f}},
    };
    upload_host_buf(a, sizeof(idx_vb_data), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, idx_vb_data,
                    &a->idx_vb_buf, &a->idx_vb_mem);

    const uint16_t idx_ib_data[10] = {0, 1, 2, 0, 1, 2, 2, 3, 0, 0};
    upload_host_buf(a, sizeof(idx_ib_data), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, idx_ib_data,
                    &a->idx_ib_buf, &a->idx_ib_mem);

    // 4. Swapchain render pass + FBs
    const VkAttachmentDescription sw_att = {
        0, a->swap_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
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
    check_vk(vkCreateRenderPass(a->dev, &sw_rpci, NULL, &a->swap_rp), "vkCreateRenderPass");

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

    // 5. Compute pipeline
    VkDescriptorSetLayoutBinding comp_binds[5];
    for (uint32_t b = 0; b < 5u; ++b) {
        comp_binds[b] = (VkDescriptorSetLayoutBinding){
            b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
        };
    }
    const VkDescriptorSetLayoutCreateInfo comp_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 5,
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
    VkShaderModule c_mod = make_shader(a->dev, gen_indirect_comp_spv, sizeof(gen_indirect_comp_spv));
    const VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, c_mod, "main", NULL},
        .layout = a->comp_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &a->comp_pipe),
             "vkCreateComputePipelines");
    vkDestroyShaderModule(a->dev, c_mod, NULL);

    // 6. Graphics pipelines
    const VkPushConstantRange inst_pcr = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(InstPush)};
    const VkPipelineLayoutCreateInfo inst_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &inst_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &inst_plci, NULL, &a->inst_pl),
             "vkCreatePipelineLayout(inst)");

    const VkPipelineLayoutCreateInfo empty_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &empty_plci, NULL, &a->empty_pl),
             "vkCreatePipelineLayout(empty)");

    const VkVertexInputBindingDescription inst_bind = {0, sizeof(Vec4Pair),
                                                       VK_VERTEX_INPUT_RATE_INSTANCE};
    const VkVertexInputAttributeDescription v_attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
    };
    const VkPipelineVertexInputStateCreateInfo inst_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &inst_bind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = v_attrs,
    };
    a->inst_pipe = build_gfx_pipe(a, inst_draw_vert_spv, sizeof(inst_draw_vert_spv),
                                  inst_draw_frag_spv, sizeof(inst_draw_frag_spv), &inst_vi,
                                  a->inst_pl);

    const VkVertexInputBindingDescription vert_bind = {0, sizeof(Vec4Pair),
                                                       VK_VERTEX_INPUT_RATE_VERTEX};
    const VkPipelineVertexInputStateCreateInfo idx_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vert_bind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = v_attrs,
    };
    a->idx_pipe = build_gfx_pipe(a, idx_draw_vert_spv, sizeof(idx_draw_vert_spv),
                                 idx_draw_frag_spv, sizeof(idx_draw_frag_spv), &idx_vi,
                                 a->empty_pl);

    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    a->badge_pipe = build_gfx_pipe(a, badge_vert_spv, sizeof(badge_vert_spv),
                                   badge_frag_spv, sizeof(badge_frag_spv), &empty_vi,
                                   a->empty_pl);

    // Descriptors
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &a->comp_dsl,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, &a->comp_ds), "vkAllocateDescriptorSets");

    const VkDescriptorBufferInfo bis[5] = {
        {a->strided_ind_buf, 0, 96},
        {a->idx_ind_buf, 0, 64},
        {a->poison_ind_buf, 0, 64},
        {a->partial_ind_buf, 0, 64},
        {a->count_buf, 0, 512},
    };
    VkWriteDescriptorSet writes[5];
    for (uint32_t b = 0; b < 5u; ++b) {
        writes[b] = (VkWriteDescriptorSet){
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->comp_ds, b, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bis[b], NULL,
        };
    }
    vkUpdateDescriptorSets(a->dev, 5, writes, 0, NULL);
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

    // 1. Compute generates all indirect & count buffers
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->comp_pipe);
    vkCmdBindDescriptorSets(a->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, a->comp_pl, 0, 1, &a->comp_ds,
                            0, NULL);
    vkCmdDispatch(a->cmd, 1, 1, 1);

    const VkMemoryBarrier mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
    };
    vkCmdPipelineBarrier(a->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mbar, 0, NULL, 0, NULL);

    // 2. Swapchain render pass
    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    const VkDeviceSize zero_off = 0;

    // Test 1: Strided DrawIndirect (drawCount=3, stride=32, firstInstance={1,2,3})
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->inst_pipe);
    const InstPush ip1 = {.check_nonzero_inst = 1u};
    vkCmdPushConstants(a->cmd, a->inst_pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ip1), &ip1);
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->inst_vb1_buf, &zero_off);
    vkCmdDrawIndirect(a->cmd, a->strided_ind_buf, 0, 3, 32);

    // Test 2: DrawIndexedIndirect (firstIndex=3, vertexOffset=4, UINT16)
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->idx_pipe);
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->idx_vb_buf, &zero_off);
    vkCmdBindIndexBuffer(a->cmd, a->idx_ib_buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexedIndirect(a->cmd, a->idx_ind_buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));

    // Test 3a: DrawIndirectCount with count=0 (maxDrawCount=4) -> must draw NOTHING
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->inst_pipe);
    const InstPush ip0 = {.check_nonzero_inst = 0u};
    vkCmdPushConstants(a->cmd, a->inst_pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ip0), &ip0);
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->poison_vb3_buf, &zero_off);
    vkCmdDrawIndirectCount(a->cmd, a->poison_ind_buf, 0, a->count_buf, 0, 4,
                           sizeof(VkDrawIndirectCommand));

    // Test 3b: DrawIndirectCount with count=2 < maxDrawCount=4 -> slots 0..1 only
    vkCmdBindVertexBuffers(a->cmd, 0, 1, &a->inst_vb2_buf, &zero_off);
    vkCmdDrawIndirectCount(a->cmd, a->partial_ind_buf, 0, a->count_buf, 256, 4,
                           sizeof(VkDrawIndirectCommand));

    // Center badge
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
    vkDestroyPipeline(a->dev, a->badge_pipe, NULL);
    vkDestroyPipeline(a->dev, a->idx_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->empty_pl, NULL);
    vkDestroyPipeline(a->dev, a->inst_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->inst_pl, NULL);
    vkDestroyPipeline(a->dev, a->comp_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->comp_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->comp_dsl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    vkDestroyBuffer(a->dev, a->idx_ib_buf, NULL);
    vkFreeMemory(a->dev, a->idx_ib_mem, NULL);
    vkDestroyBuffer(a->dev, a->idx_vb_buf, NULL);
    vkFreeMemory(a->dev, a->idx_vb_mem, NULL);
    vkDestroyBuffer(a->dev, a->poison_vb3_buf, NULL);
    vkFreeMemory(a->dev, a->poison_vb3_mem, NULL);
    vkDestroyBuffer(a->dev, a->inst_vb2_buf, NULL);
    vkFreeMemory(a->dev, a->inst_vb2_mem, NULL);
    vkDestroyBuffer(a->dev, a->inst_vb1_buf, NULL);
    vkFreeMemory(a->dev, a->inst_vb1_mem, NULL);
    vkDestroyBuffer(a->dev, a->count_buf, NULL);
    vkFreeMemory(a->dev, a->count_mem, NULL);
    vkDestroyBuffer(a->dev, a->partial_ind_buf, NULL);
    vkFreeMemory(a->dev, a->partial_ind_mem, NULL);
    vkDestroyBuffer(a->dev, a->poison_ind_buf, NULL);
    vkFreeMemory(a->dev, a->poison_ind_mem, NULL);
    vkDestroyBuffer(a->dev, a->idx_ind_buf, NULL);
    vkFreeMemory(a->dev, a->idx_ind_mem, NULL);
    vkDestroyBuffer(a->dev, a->strided_ind_buf, NULL);
    vkFreeMemory(a->dev, a->strided_ind_mem, NULL);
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
    FILE *fp = fopen("sdmc:/indirect_draw_cts.txt", "w");
    if (fp) {
        fprintf(fp, "%s frames=%u ext=%ux%u\n",
                ok ? "INDIRECT_DRAW_CTS_PASS" : "INDIRECT_DRAW_CTS_FAIL", frames_done,
                app.swap_ext.width, app.swap_ext.height);
        fclose(fp);
    }

    cleanup(&app);
    return ok ? 0 : 1;
}
