// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Switch 2 Syncpoint & Multi-Submit Ordering Conformance Test (OunceVK / Vulkan 1.3):
//   1. 3-Submit semaphore chain per frame:
//      - Submit 1: compute writes monotonic payload into host-visible buf_a (64 B) & seed into
//        DEVICE_LOCAL buf_b (256 B); signals sem_1.
//      - Submit 2 (waits sem_1 @ COMPUTE_SHADER_BIT): vkCmdFillBuffer sentinel on buf_c ->
//        barrier (TRANSFER -> COMPUTE) -> compute verifies buf_b + sentinel & writes buf_c ->
//        barrier (COMPUTE -> TRANSFER) -> vkCmdCopyBuffer(buf_c -> buf_d) ->
//        barrier (TRANSFER -> VERTEX | FRAGMENT); signals sem_2.
//      - Submit 3 (waits sem_2 & sem_acq): graphics pass binds buf_d SSBO, renders 4 quadrants +
//        center green/red status badge; signals sem_ren[img_idx] + fence.
//   2. 6-slot timestamp VkQueryPool with per-frame vkCmdResetQueryPool + pre-acquire fence wait.
//   3. Immediate CPU readback verification of buf_a after vkWaitForFences.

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
#include "sub1_write_comp_spv.h"
#include "sub2_verify_comp_spv.h"

#define MAX_IMAGES 8u
#define BUF_A_BYTES 64u
#define BUF_BCD_BYTES 256u
#define QUERY_SLOTS 6u
#define CTEST_FRAMES 4u

typedef struct {
    uint32_t frame_idx;
} SubPush;

typedef struct {
    uint32_t frame_idx;
    uint32_t status_ok;
} ComposePush;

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
    VkCommandBuffer cmd1;
    VkCommandBuffer cmd2;
    VkCommandBuffer cmd3;
    VkSemaphore sem_acq;
    VkSemaphore sem_1;
    VkSemaphore sem_2;
    VkSemaphore sem_ren[MAX_IMAGES];
    VkFence fence;
    VkQueryPool query_pool;

    VkBuffer buf_a;
    VkDeviceMemory mem_a;
    volatile uint32_t *words_a;

    VkBuffer buf_b;
    VkDeviceMemory mem_b;
    VkBuffer buf_c;
    VkDeviceMemory mem_c;
    VkBuffer buf_d;
    VkDeviceMemory mem_d;

    VkRenderPass swap_rp;
    VkDescriptorSetLayout sub1_dsl;
    VkPipelineLayout sub1_pl;
    VkPipeline sub1_pipe;

    VkDescriptorSetLayout sub2_dsl;
    VkPipelineLayout sub2_pl;
    VkPipeline sub2_pipe;

    VkDescriptorSetLayout comp_dsl;
    VkPipelineLayout comp_pl;
    VkPipeline comp_pipe;

    VkDescriptorPool desc_pool;
    VkDescriptorSet sub1_ds;
    VkDescriptorSet sub2_ds;
    VkDescriptorSet comp_ds;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("syncpoint_order: %s failed (%d)\n", what, (int)r);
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
    printf("syncpoint_order: memory type not found (bits=0x%x req=0x%x)\n", bits, req);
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
        .pApplicationName = "syncpoint_order",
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

    VkCommandBuffer cmds[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = a->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 3,
    };
    check_vk(vkAllocateCommandBuffers(a->dev, &cbai, cmds), "vkAllocateCommandBuffers");
    a->cmd1 = cmds[0];
    a->cmd2 = cmds[1];
    a->cmd3 = cmds[2];

    const VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_acq), "vkCreateSemaphore(acq)");
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_1), "vkCreateSemaphore(1)");
    check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_2), "vkCreateSemaphore(2)");
    for (uint32_t i = 0; i < a->image_count; ++i) {
        check_vk(vkCreateSemaphore(a->dev, &semci, NULL, &a->sem_ren[i]), "vkCreateSemaphore(ren)");
    }

    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    check_vk(vkCreateFence(a->dev, &fci, NULL, &a->fence), "vkCreateFence");

    const VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = QUERY_SLOTS,
    };
    check_vk(vkCreateQueryPool(a->dev, &qpci, NULL, &a->query_pool), "vkCreateQueryPool");
}

static void setup_resources_and_pipelines(App *a) {
    create_buffer(a, BUF_A_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                  &a->buf_a, &a->mem_a);
    void *mapped_a = NULL;
    check_vk(vkMapMemory(a->dev, a->mem_a, 0, BUF_A_BYTES, 0, &mapped_a), "vkMapMemory(buf_a)");
    memset(mapped_a, 0, BUF_A_BYTES);
    a->words_a = (volatile uint32_t *)mapped_a;

    create_buffer(a, BUF_BCD_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->buf_b, &a->mem_b);
    create_buffer(a, BUF_BCD_BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->buf_c, &a->mem_c);
    create_buffer(a, BUF_BCD_BYTES,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &a->buf_d, &a->mem_d);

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
    const VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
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
        .pSubpasses = &subpass,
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

    // Compute 1 layout (buf_a, buf_b)
    const VkDescriptorSetLayoutBinding two_ssbo_binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    const VkDescriptorSetLayoutCreateInfo dsl_two_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = two_ssbo_binds,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &dsl_two_ci, NULL, &a->sub1_dsl),
             "vkCreateDescriptorSetLayout(sub1)");
    check_vk(vkCreateDescriptorSetLayout(a->dev, &dsl_two_ci, NULL, &a->sub2_dsl),
             "vkCreateDescriptorSetLayout(sub2)");

    const VkPushConstantRange sub_pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SubPush)};
    const VkPipelineLayoutCreateInfo sub1_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->sub1_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &sub_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &sub1_plci, NULL, &a->sub1_pl),
             "vkCreatePipelineLayout(sub1)");
    VkShaderModule s1_mod = make_shader(a->dev, sub1_write_comp_spv, sizeof(sub1_write_comp_spv));
    const VkComputePipelineCreateInfo s1_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, s1_mod, "main", NULL},
        .layout = a->sub1_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &s1_cpci, NULL, &a->sub1_pipe),
             "vkCreateComputePipelines(sub1)");
    vkDestroyShaderModule(a->dev, s1_mod, NULL);

    const VkPipelineLayoutCreateInfo sub2_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->sub2_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &sub_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &sub2_plci, NULL, &a->sub2_pl),
             "vkCreatePipelineLayout(sub2)");
    VkShaderModule s2_mod = make_shader(a->dev, sub2_verify_comp_spv, sizeof(sub2_verify_comp_spv));
    const VkComputePipelineCreateInfo s2_cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, s2_mod, "main", NULL},
        .layout = a->sub2_pl,
    };
    check_vk(vkCreateComputePipelines(a->dev, VK_NULL_HANDLE, 1, &s2_cpci, NULL, &a->sub2_pipe),
             "vkCreateComputePipelines(sub2)");
    vkDestroyShaderModule(a->dev, s2_mod, NULL);

    // Compose graphics pipeline (buf_d in fragment shader)
    const VkDescriptorSetLayoutBinding comp_bind = {
        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
    };
    const VkDescriptorSetLayoutCreateInfo comp_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &comp_bind,
    };
    check_vk(vkCreateDescriptorSetLayout(a->dev, &comp_dslci, NULL, &a->comp_dsl),
             "vkCreateDescriptorSetLayout(comp)");
    const VkPushConstantRange comp_pcr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ComposePush)};
    const VkPipelineLayoutCreateInfo comp_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &a->comp_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &comp_pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &comp_plci, NULL, &a->comp_pl),
             "vkCreatePipelineLayout(comp)");

    VkShaderModule c_vs = make_shader(a->dev, compose_vert_spv, sizeof(compose_vert_spv));
    VkShaderModule c_fs = make_shader(a->dev, compose_frag_spv, sizeof(compose_frag_spv));
    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         c_vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         c_fs, "main", NULL},
    };
    const VkPipelineVertexInputStateCreateInfo empty_vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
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
        .pVertexInputState = &empty_vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vpst,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pColorBlendState = &cb,
        .layout = a->comp_pl,
        .renderPass = a->swap_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &a->comp_pipe),
             "vkCreateGraphicsPipelines(comp)");
    vkDestroyShaderModule(a->dev, c_vs, NULL);
    vkDestroyShaderModule(a->dev, c_fs, NULL);

    // Descriptors
    const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 3,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    check_vk(vkCreateDescriptorPool(a->dev, &dpci, NULL, &a->desc_pool), "vkCreateDescriptorPool");

    const VkDescriptorSetLayout dsls[3] = {a->sub1_dsl, a->sub2_dsl, a->comp_dsl};
    VkDescriptorSet sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = a->desc_pool,
        .descriptorSetCount = 3,
        .pSetLayouts = dsls,
    };
    check_vk(vkAllocateDescriptorSets(a->dev, &dsai, sets), "vkAllocateDescriptorSets");
    a->sub1_ds = sets[0];
    a->sub2_ds = sets[1];
    a->comp_ds = sets[2];

    const VkDescriptorBufferInfo bi_a = {a->buf_a, 0, BUF_A_BYTES};
    const VkDescriptorBufferInfo bi_b = {a->buf_b, 0, BUF_BCD_BYTES};
    const VkDescriptorBufferInfo bi_c = {a->buf_c, 0, BUF_BCD_BYTES};
    const VkDescriptorBufferInfo bi_d = {a->buf_d, 0, BUF_BCD_BYTES};
    const VkWriteDescriptorSet writes[5] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->sub1_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_a, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->sub1_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_b, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->sub2_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_b, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->sub2_ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_c, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, a->comp_ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi_d, NULL},
    };
    vkUpdateDescriptorSets(a->dev, 5, writes, 0, NULL);
}

typedef struct {
    bool cpu_ok;
    bool ts_ok;
    uint32_t frame_val;
    uint64_t ts[5];
} FrameRes;

static FrameRes run_frame(App *a, uint32_t frame, bool status_so_far, uint64_t prev_ts4) {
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

    // Submit 1: write buf_a + buf_b, reset query pool, record ts[0], ts[1]
    check_vk(vkResetCommandBuffer(a->cmd1, 0), "vkResetCommandBuffer(1)");
    check_vk(vkBeginCommandBuffer(a->cmd1, &cbbi), "vkBeginCommandBuffer(1)");
    vkCmdResetQueryPool(a->cmd1, a->query_pool, 0, QUERY_SLOTS);
    vkCmdWriteTimestamp(a->cmd1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, a->query_pool, 0);
    vkCmdBindPipeline(a->cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, a->sub1_pipe);
    vkCmdBindDescriptorSets(a->cmd1, VK_PIPELINE_BIND_POINT_COMPUTE, a->sub1_pl, 0, 1, &a->sub1_ds,
                            0, NULL);
    const SubPush sp = {.frame_idx = frame};
    vkCmdPushConstants(a->cmd1, a->sub1_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
    vkCmdDispatch(a->cmd1, 1, 1, 1);

    const VkBufferMemoryBarrier bar_a = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->buf_a,
        .offset = 0,
        .size = BUF_A_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd1, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 0, NULL, 1, &bar_a, 0, NULL);
    vkCmdWriteTimestamp(a->cmd1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, a->query_pool, 1);
    check_vk(vkEndCommandBuffer(a->cmd1), "vkEndCommandBuffer(1)");

    const VkSubmitInfo sub1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd1,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_1,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub1, VK_NULL_HANDLE), "vkQueueSubmit(1)");

    // Submit 2: FillBuffer(buf_c) -> barrier -> Compute verify(buf_b, buf_c) -> Copy(buf_c -> buf_d)
    check_vk(vkResetCommandBuffer(a->cmd2, 0), "vkResetCommandBuffer(2)");
    check_vk(vkBeginCommandBuffer(a->cmd2, &cbbi), "vkBeginCommandBuffer(2)");
    vkCmdFillBuffer(a->cmd2, a->buf_c, 0, BUF_BCD_BYTES, 0xDEADBEEFu);
    const VkBufferMemoryBarrier bar_fill = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->buf_c,
        .offset = 0,
        .size = BUF_BCD_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd2, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bar_fill, 0, NULL);

    vkCmdBindPipeline(a->cmd2, VK_PIPELINE_BIND_POINT_COMPUTE, a->sub2_pipe);
    vkCmdBindDescriptorSets(a->cmd2, VK_PIPELINE_BIND_POINT_COMPUTE, a->sub2_pl, 0, 1, &a->sub2_ds,
                            0, NULL);
    vkCmdPushConstants(a->cmd2, a->sub2_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
    vkCmdDispatch(a->cmd2, 1, 1, 1);

    const VkBufferMemoryBarrier bar_c_copy = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->buf_c,
        .offset = 0,
        .size = BUF_BCD_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd2, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &bar_c_copy, 0, NULL);

    const VkBufferCopy copy_reg = {0, 0, BUF_BCD_BYTES};
    vkCmdCopyBuffer(a->cmd2, a->buf_c, a->buf_d, 1, &copy_reg);

    const VkBufferMemoryBarrier bar_d_gfx = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = a->buf_d,
        .offset = 0,
        .size = BUF_BCD_BYTES,
    };
    vkCmdPipelineBarrier(a->cmd2, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, NULL, 1, &bar_d_gfx, 0, NULL);
    vkCmdWriteTimestamp(a->cmd2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, a->query_pool, 2);
    check_vk(vkEndCommandBuffer(a->cmd2), "vkEndCommandBuffer(2)");

    const VkPipelineStageFlags wait_s2 = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkSubmitInfo sub2 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &a->sem_1,
        .pWaitDstStageMask = &wait_s2,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd2,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_2,
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub2, VK_NULL_HANDLE), "vkQueueSubmit(2)");

    // Submit 3: graphics render pass consuming buf_d
    check_vk(vkResetCommandBuffer(a->cmd3, 0), "vkResetCommandBuffer(3)");
    check_vk(vkBeginCommandBuffer(a->cmd3, &cbbi), "vkBeginCommandBuffer(3)");
    vkCmdWriteTimestamp(a->cmd3, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, a->query_pool, 3);

    const VkClearValue clear_black = {{{0.0f, 0.0f, 0.0f, 1.0f}}};
    const VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = a->swap_rp,
        .framebuffer = a->framebuffers[img_idx],
        .renderArea = {{0, 0}, a->swap_ext},
        .clearValueCount = 1,
        .pClearValues = &clear_black,
    };
    vkCmdBeginRenderPass(a->cmd3, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(a->cmd3, VK_PIPELINE_BIND_POINT_GRAPHICS, a->comp_pipe);
    vkCmdBindDescriptorSets(a->cmd3, VK_PIPELINE_BIND_POINT_GRAPHICS, a->comp_pl, 0, 1, &a->comp_ds,
                            0, NULL);
    const ComposePush cp = {.frame_idx = frame, .status_ok = status_so_far ? 1u : 0u};
    vkCmdPushConstants(a->cmd3, a->comp_pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(cp), &cp);
    vkCmdDraw(a->cmd3, 3, 1, 0, 0);
    vkCmdEndRenderPass(a->cmd3);

    vkCmdWriteTimestamp(a->cmd3, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, a->query_pool, 4);
    check_vk(vkEndCommandBuffer(a->cmd3), "vkEndCommandBuffer(3)");

    const VkSemaphore wait_sems3[2] = {a->sem_2, a->sem_acq};
    const VkPipelineStageFlags wait_stages3[2] = {
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
    };
    const VkSubmitInfo sub3 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 2,
        .pWaitSemaphores = wait_sems3,
        .pWaitDstStageMask = wait_stages3,
        .commandBufferCount = 1,
        .pCommandBuffers = &a->cmd3,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &a->sem_ren[img_idx],
    };
    check_vk(vkQueueSubmit(a->queue, 1, &sub3, a->fence), "vkQueueSubmit(3)");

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

    FrameRes fr;
    memset(&fr, 0, sizeof(fr));
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    const uint32_t f1 = frame + 1u;
    const uint32_t want_hash = (f1 * 0x9E3779B1u) ^ 0xA5A55A5Au;
    const uint32_t w0 = a->words_a[0];
    const uint32_t w1 = a->words_a[1];
    const uint32_t w2 = a->words_a[2];
    const uint32_t w3 = a->words_a[3];
    fr.frame_val = w1;
    fr.cpu_ok = (w0 == 0x53504F52u) && (w1 == f1) && (w2 == want_hash) &&
                (w3 == (w0 ^ w1 ^ w2));
    for (uint32_t i = 4u; i < 16u; ++i) {
        if (a->words_a[i] != (want_hash ^ (i * 0x01010101u))) {
            fr.cpu_ok = false;
        }
    }

    VkResult qr = vkGetQueryPoolResults(a->dev, a->query_pool, 0, 5, sizeof(fr.ts), fr.ts,
                                        sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    const bool period_ok = a->phys_props.limits.timestampPeriod > 0.0f;
    const bool intra_ok = (fr.ts[0] > 0ull) && (fr.ts[1] >= fr.ts[0]) &&
                          (fr.ts[4] >= fr.ts[3]) && (fr.ts[4] > fr.ts[0]);
    const bool inter_ok = (frame == 0u) || (fr.ts[0] >= prev_ts4);
    fr.ts_ok = (qr == VK_SUCCESS) && period_ok && intra_ok && inter_ok;

    printf("syncpoint_order: frame=%u cpu_ok=%d val=%u ts_ok=%d ts=[%llu,%llu,%llu,%llu,%llu]\n",
           frame, fr.cpu_ok ? 1 : 0, fr.frame_val, fr.ts_ok ? 1 : 0,
           (unsigned long long)fr.ts[0], (unsigned long long)fr.ts[1],
           (unsigned long long)fr.ts[2], (unsigned long long)fr.ts[3],
           (unsigned long long)fr.ts[4]);
    return fr;
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyDescriptorPool(a->dev, a->desc_pool, NULL);
    vkDestroyPipeline(a->dev, a->comp_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->comp_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->comp_dsl, NULL);
    vkDestroyPipeline(a->dev, a->sub2_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->sub2_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->sub2_dsl, NULL);
    vkDestroyPipeline(a->dev, a->sub1_pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->sub1_pl, NULL);
    vkDestroyDescriptorSetLayout(a->dev, a->sub1_dsl, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
    vkDestroyBuffer(a->dev, a->buf_d, NULL);
    vkFreeMemory(a->dev, a->mem_d, NULL);
    vkDestroyBuffer(a->dev, a->buf_c, NULL);
    vkFreeMemory(a->dev, a->mem_c, NULL);
    vkDestroyBuffer(a->dev, a->buf_b, NULL);
    vkFreeMemory(a->dev, a->mem_b, NULL);
    vkUnmapMemory(a->dev, a->mem_a);
    vkDestroyBuffer(a->dev, a->buf_a, NULL);
    vkFreeMemory(a->dev, a->mem_a, NULL);
    vkDestroyQueryPool(a->dev, a->query_pool, NULL);
    vkDestroyFence(a->dev, a->fence, NULL);
    vkDestroySemaphore(a->dev, a->sem_2, NULL);
    vkDestroySemaphore(a->dev, a->sem_1, NULL);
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

    bool all_cpu_ok = true;
    bool all_ts_ok = true;
    uint64_t prev_ts4 = 0;
    uint32_t frames_done = 0;

    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        const bool ok_so_far = all_cpu_ok && all_ts_ok;
        const FrameRes fr = run_frame(&app, frame, ok_so_far, prev_ts4);
        if (!fr.cpu_ok) all_cpu_ok = false;
        if (!fr.ts_ok) all_ts_ok = false;
        prev_ts4 = fr.ts[4];
        frames_done = frame + 1u;

        if (ctest_mode && frames_done >= CTEST_FRAMES) {
            break;
        }
    }

    const bool all_ok = all_cpu_ok && all_ts_ok && (frames_done >= CTEST_FRAMES);
    FILE *fp = fopen("sdmc:/syncpoint_order.txt", "w");
    if (fp) {
        fprintf(fp, "%s frames=%u ext=%ux%u ts_period=%.3f cpu_ok=%d ts_ok=%d\n",
                all_ok ? "SYNCPOINT_ORDER_PASS" : "SYNCPOINT_ORDER_FAIL", frames_done,
                app.swap_ext.width, app.swap_ext.height,
                (double)app.phys_props.limits.timestampPeriod, all_cpu_ok ? 1 : 0,
                all_ts_ok ? 1 : 0);
        fclose(fp);
    }

    cleanup(&app);
    return all_ok ? 0 : 1;
}
