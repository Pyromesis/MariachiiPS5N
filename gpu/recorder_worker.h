// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/recorder_contracts.h"
#include <vulkan/vulkan.h>
#include <pthread.h>

namespace mariachii::gpu::recorder {

struct Worker {
    ParallelRecorder* owner = nullptr;
    uint32_t id = 0;
    pthread_t thread{};
    bool running = false;
    VkCommandPool pools[kFramesInFlight]{};
    VkCommandBuffer sec_cbs[kFramesInFlight][kMaxSecCbsPerWorker]{};
    uint32_t sec_cb_allocated[kFramesInFlight]{};
    static constexpr size_t kCisCacheSize = 1024;
    struct CisCacheEntry {
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        uint32_t epoch = 0;
        uint8_t bytes[96]{};
    };
    static constexpr size_t kBufCacheSize = 512;
    struct BufCacheEntry {
        uint64_t va = 0;
        uint32_t range = 0;
        uint32_t type = 0; // 1=UBO, 2=SSBO
        uint8_t bytes[32]{};
    };
    static constexpr size_t kDescSetCacheSize = 256;
    struct DescSetCacheEntry {
        uint64_t hash = 0;
        uint32_t pipe_id = 0;
        uint32_t src_draw_idx = 0;
        uint32_t desc_off = 0;
        uint32_t epoch = 0;
    };
    CisCacheEntry cis_cache[kCisCacheSize]{};
    BufCacheEntry buf_cache[kBufCacheSize]{};
    DescSetCacheEntry desc_set_cache[kDescSetCacheSize]{};
};

} // namespace mariachii::gpu::recorder
