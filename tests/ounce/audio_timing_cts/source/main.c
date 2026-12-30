// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// Switch 2 Audio & Kernel Timing Conformance Test (libounce + OunceVK):
//   1. audout:u lifecycle & cadence:
//      - Calls audoutInitialize() ONLY (libounce opens audout internally).
//      - Asserts 48000 Hz, 2 channels, PcmFormat_Int16, initial state AudioOutState_Stopped.
//      - Starts audio out, queues 3 page-aligned (0x1000) 960-frame S16LE sine AudioOutBuffers.
//      - Verifies audoutContainsAudioOutBuffer & audoutGetAudioOutBufferCount.
//      - Waits via bounded audoutWaitPlayFinish (< 500 ms) until >= 2 buffers release.
//      - Verifies audoutGetAudioOutPlayedSampleCount >= 960.
//   2. CNTVCT_EL0 / svcSleepThread timing:
//      - Asserts armGetSystemTickFreq() > 0, 256-sample armGetSystemTick() monotonicity, and
//        svcSleepThread(5'000'000ULL) produces positive elapsed delta (>= 1000 us).
//   3. Renders 4 swapchain frames (Emerald Green + contrasting center square on pass, Red on fail)
//      and writes sdmc:/audio_timing_cts.txt.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#include "status_frag_spv.h"
#include "status_vert_spv.h"

#define MAX_IMAGES 8u
#define CTEST_FRAMES 4u
#define AUDIO_BUFS 3u
#define AUDIO_FRAMES 960u
#define AUDIO_DATA_BYTES (AUDIO_FRAMES * 2u * sizeof(int16_t))
#define AUDIO_BUF_ALIGN 0x1000u

typedef struct {
    uint32_t pass_ok;
} StatusPush;

typedef struct {
    bool aud_ok;
    bool tim_ok;
    u32 sample_rate;
    u32 channels;
    PcmFormat fmt;
    u32 initial_count;
    u32 released_count;
    u64 played_samples;
    u64 tick_freq;
    u64 sleep_us;
} CheckReport;

typedef struct {
    VkInstance instance;
    VkSurfaceKHR surface;
    VkPhysicalDevice phys;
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

    VkRenderPass swap_rp;
    VkPipelineLayout pipe_layout;
    VkPipeline pipe;
} App;

static void check_vk(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        printf("audio_timing_cts: %s failed (%d)\n", what, (int)r);
        exit(1);
    }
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

static CheckReport run_audio_and_timing_checks(void) {
    CheckReport rep;
    memset(&rep, 0, sizeof(rep));

    // 1. Kernel timing checks
    rep.tick_freq = armGetSystemTickFreq();
    bool mono_ok = (rep.tick_freq > 0ULL);
    u64 prev_tick = armGetSystemTick();
    for (u32 i = 0; i < 256u; ++i) {
        u64 cur = armGetSystemTick();
        if (cur < prev_tick) {
            mono_ok = false;
        }
        prev_tick = cur;
    }

    const u64 t_before = armGetSystemTick();
    svcSleepThread(5000000ULL);
    const u64 t_after = armGetSystemTick();
    const u64 delta_ticks = (t_after > t_before) ? (t_after - t_before) : 0ULL;
    rep.sleep_us = (rep.tick_freq > 0ULL) ? ((delta_ticks * 1000000ULL) / rep.tick_freq) : 0ULL;
    rep.tim_ok = mono_ok && (t_after > t_before) && (rep.sleep_us >= 1000ULL);

    // 2. Audio (audout:u) checks - call audoutInitialize() ONLY
    Result rc = audoutInitialize();
    bool aud_init_ok = R_SUCCEEDED(rc);
    if (!aud_init_ok) {
        printf("audio_timing_cts: audoutInitialize failed 0x%x\n", rc);
        rep.aud_ok = false;
        return rep;
    }

    rep.sample_rate = audoutGetSampleRate();
    rep.channels = audoutGetChannelCount();
    rep.fmt = audoutGetPcmFormat();
    AudioOutState st_init = AudioOutState_Started;
    Result st_rc = audoutGetAudioOutState(&st_init);
    const AudioOutState dev_st = audoutGetDeviceState();

    bool cfg_ok = (rep.sample_rate == 48000u) && (rep.channels == 2u) &&
                  (rep.fmt == PcmFormat_Int16) && R_SUCCEEDED(st_rc) &&
                  (st_init == AudioOutState_Stopped) && (dev_st == AudioOutState_Stopped);

    AudioOutBuffer bufs[AUDIO_BUFS];
    void *mem_ptrs[AUDIO_BUFS] = {NULL, NULL, NULL};
    memset(bufs, 0, sizeof(bufs));
    const double two_pi = 6.283185307179586;
    for (u32 b = 0; b < AUDIO_BUFS; ++b) {
        mem_ptrs[b] = aligned_alloc(AUDIO_BUF_ALIGN, AUDIO_BUF_ALIGN);
        if (!mem_ptrs[b]) {
            cfg_ok = false;
            continue;
        }
        memset(mem_ptrs[b], 0, AUDIO_BUF_ALIGN);
        int16_t *pcm = (int16_t *)mem_ptrs[b];
        for (u32 f = 0; f < AUDIO_FRAMES; ++f) {
            const double t = (double)(b * AUDIO_FRAMES + f) / 48000.0;
            pcm[f * 2u + 0u] = (int16_t)(8000.0 * sin(two_pi * 440.0 * t));
            pcm[f * 2u + 1u] = (int16_t)(8000.0 * sin(two_pi * 880.0 * t));
        }
        bufs[b].next = NULL;
        bufs[b].buffer = mem_ptrs[b];
        bufs[b].buffer_size = AUDIO_BUF_ALIGN;
        bufs[b].data_size = AUDIO_DATA_BYTES;
        bufs[b].data_offset = 0;
    }

    Result start_rc = audoutStartAudioOut();
    bool start_ok = R_SUCCEEDED(start_rc);

    bool append_ok = true;
    for (u32 b = 0; b < AUDIO_BUFS; ++b) {
        if (!mem_ptrs[b] || R_FAILED(audoutAppendAudioOutBuffer(&bufs[b]))) {
            append_ok = false;
        }
    }

    bool contains = false;
    Result cont_rc = audoutContainsAudioOutBuffer(&bufs[0], &contains);
    u32 buf_cnt = 0;
    Result cnt_rc = audoutGetAudioOutBufferCount(&buf_cnt);
    rep.initial_count = buf_cnt;
    bool queue_ok = R_SUCCEEDED(cont_rc) && contains && R_SUCCEEDED(cnt_rc) && (buf_cnt >= 1u);

    // Bounded wait (< 500 ms total) until >= 2 buffers release
    const u64 wait_start = armGetSystemTick();
    const u64 max_wait_ticks = (rep.tick_freq * 450ULL) / 1000ULL;
    bool ptr_match_ok = true;
    while (rep.released_count < 2u) {
        const u64 now = armGetSystemTick();
        if (now - wait_start >= max_wait_ticks) {
            break;
        }
        AudioOutBuffer *rel = NULL;
        u32 rcnt = 0;
        Result wrc = audoutWaitPlayFinish(&rel, &rcnt, 100000000ULL);
        if (R_SUCCEEDED(wrc) && rcnt > 0u) {
            if (rel != &bufs[0] && rel != &bufs[1] && rel != &bufs[2]) {
                ptr_match_ok = false;
            }
            rep.released_count += rcnt;
        }
    }

    Result play_rc = audoutGetAudioOutPlayedSampleCount(&rep.played_samples);
    bool played_ok = R_SUCCEEDED(play_rc) && (rep.played_samples >= (u64)AUDIO_FRAMES);

    bool flushed = false;
    (void)audoutFlushAudioOutBuffers(&flushed);
    (void)audoutStopAudioOut();
    audoutExit();
    for (u32 b = 0; b < AUDIO_BUFS; ++b) {
        free(mem_ptrs[b]);
    }

    rep.aud_ok = cfg_ok && start_ok && append_ok && queue_ok && (rep.released_count >= 2u) &&
                 ptr_match_ok && played_ok;

    printf("audio_timing_cts: aud_ok=%d (cfg=%d start=%d app=%d q=%d rel=%u ptr=%d played=%llu) "
           "| tim_ok=%d (freq=%llu sleep_us=%llu)\n",
           rep.aud_ok ? 1 : 0, cfg_ok ? 1 : 0, start_ok ? 1 : 0, append_ok ? 1 : 0,
           queue_ok ? 1 : 0, rep.released_count, ptr_match_ok ? 1 : 0,
           (unsigned long long)rep.played_samples, rep.tim_ok ? 1 : 0,
           (unsigned long long)rep.tick_freq, (unsigned long long)rep.sleep_us);
    return rep;
}

static void init_vulkan(App *a) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "audio_timing_cts",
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

    const VkAttachmentDescription sw_att = {
        0, a->swap_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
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
    const VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &sw_att,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = 1,
        .pDependencies = &sw_dep,
    };
    check_vk(vkCreateRenderPass(a->dev, &rpci, NULL, &a->swap_rp), "vkCreateRenderPass");

    for (uint32_t i = 0; i < a->image_count; ++i) {
        const VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = a->images[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = a->swap_fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        check_vk(vkCreateImageView(a->dev, &vci, NULL, &a->views[i]), "vkCreateImageView");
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
                 "vkCreateFramebuffer");
    }

    const VkPushConstantRange pcr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(StatusPush)};
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    check_vk(vkCreatePipelineLayout(a->dev, &plci, NULL, &a->pipe_layout),
             "vkCreatePipelineLayout");

    VkShaderModule vs = make_shader(a->dev, status_vert_spv, sizeof(status_vert_spv));
    VkShaderModule fs = make_shader(a->dev, status_frag_spv, sizeof(status_frag_spv));
    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT,
         vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
         fs, "main", NULL},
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
        .layout = a->pipe_layout,
        .renderPass = a->swap_rp,
        .subpass = 0,
    };
    check_vk(vkCreateGraphicsPipelines(a->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &a->pipe),
             "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(a->dev, vs, NULL);
    vkDestroyShaderModule(a->dev, fs, NULL);
}

static void draw_frame(App *a, bool pass_ok) {
    check_vk(vkWaitForFences(a->dev, 1, &a->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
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
    vkCmdBindPipeline(a->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, a->pipe);
    const StatusPush sp = {.pass_ok = pass_ok ? 1u : 0u};
    vkCmdPushConstants(a->cmd, a->pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(sp), &sp);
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
}

static void cleanup(App *a) {
    vkDeviceWaitIdle(a->dev);
    vkDestroyPipeline(a->dev, a->pipe, NULL);
    vkDestroyPipelineLayout(a->dev, a->pipe_layout, NULL);
    for (uint32_t i = 0; i < a->image_count; ++i) {
        vkDestroyFramebuffer(a->dev, a->framebuffers[i], NULL);
        vkDestroyImageView(a->dev, a->views[i], NULL);
        vkDestroySemaphore(a->dev, a->sem_ren[i], NULL);
    }
    vkDestroyRenderPass(a->dev, a->swap_rp, NULL);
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

    const CheckReport rep = run_audio_and_timing_checks();
    const bool checks_ok = rep.aud_ok && rep.tim_ok;

    App app;
    memset(&app, 0, sizeof(app));
    init_vulkan(&app);

    uint32_t frames_done = 0;
    for (uint32_t frame = 0; appletMainLoop(); ++frame) {
        padUpdate(&pad);
        if (padGetButtonsDown(&pad) & HidNpadButton_Plus) {
            break;
        }
        draw_frame(&app, checks_ok);
        frames_done = frame + 1u;
        if (ctest_mode && frames_done >= CTEST_FRAMES) {
            break;
        }
    }

    const bool all_ok = checks_ok && (frames_done >= CTEST_FRAMES);
    FILE *fp = fopen("sdmc:/audio_timing_cts.txt", "w");
    if (fp) {
        fprintf(fp,
                "%s frames=%u aud=%d tim=%d hz=%u ch=%u fmt=%d rel=%u played=%llu freq=%llu "
                "sleep_us=%llu\n",
                all_ok ? "AUDIO_TIMING_CTS_PASS" : "AUDIO_TIMING_CTS_FAIL", frames_done,
                rep.aud_ok ? 1 : 0, rep.tim_ok ? 1 : 0, rep.sample_rate, rep.channels,
                (int)rep.fmt, rep.released_count, (unsigned long long)rep.played_samples,
                (unsigned long long)rep.tick_freq, (unsigned long long)rep.sleep_us);
        fclose(fp);
    }

    cleanup(&app);
    return all_ok ? 0 : 1;
}
