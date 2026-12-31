// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/memory_account.h"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <pthread.h>
#include <unordered_map>

namespace mariachii::gpu::rt_internal {

extern uint32_t g_constructing_rt_slot;
extern uint32_t g_constructing_dp_slot;

struct ConstructingSlotGuard {
    uint32_t& ref;
    uint32_t prev;
    ConstructingSlotGuard(uint32_t& target, uint32_t slot) noexcept : ref(target), prev(target) {
        ref = slot;
    }
    ~ConstructingSlotGuard() noexcept { ref = prev; }
};

// Tracks exact Direct Memory bytes owned by dedicated VolPool and non-arena DepthDedicated
// VkDeviceMemory allocations without altering ParallelRecorder's public layout.
struct DedicatedMemAccount {
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint64_t, uint64_t> vol_bytes;
    std::unordered_map<uint64_t, uint64_t> depth_bytes;
    uint64_t vol_total = 0;
    uint64_t depth_total = 0;

    DedicatedMemAccount() {
        pthread_mutexattr_t attr{};
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        pthread_mutex_init(&mtx, &attr);
        pthread_mutexattr_destroy(&attr);
    }

    static uint64_t Key(VkDeviceMemory mem) {
        return reinterpret_cast<uint64_t>(mem);
    }

    void AddVol(VkDeviceMemory mem, uint64_t bytes) {
        if (mem == VK_NULL_HANDLE || bytes == 0ull) return;
        pthread_mutex_lock(&mtx);
        auto it = vol_bytes.find(Key(mem));
        if (it != vol_bytes.end()) {
            vol_total -= it->second;
            it->second = bytes;
        } else {
            vol_bytes.emplace(Key(mem), bytes);
        }
        vol_total += bytes;
        const uint64_t tot = vol_total;
        pthread_mutex_unlock(&mtx);
        platform::MemoryAccount::SetPoolBytes(platform::MemPool::VolPool, tot);
    }

    void RemoveVol(VkDeviceMemory mem) {
        if (mem == VK_NULL_HANDLE) return;
        pthread_mutex_lock(&mtx);
        auto it = vol_bytes.find(Key(mem));
        if (it != vol_bytes.end()) {
            vol_total = (vol_total >= it->second) ? (vol_total - it->second) : 0ull;
            vol_bytes.erase(it);
            const uint64_t tot = vol_total;
            pthread_mutex_unlock(&mtx);
            platform::MemoryAccount::SetPoolBytes(platform::MemPool::VolPool, tot);
            return;
        }
        pthread_mutex_unlock(&mtx);
    }

    void AddDepth(VkDeviceMemory mem, uint64_t bytes) {
        if (mem == VK_NULL_HANDLE || bytes == 0ull) return;
        pthread_mutex_lock(&mtx);
        auto it = depth_bytes.find(Key(mem));
        if (it != depth_bytes.end()) {
            depth_total -= it->second;
            it->second = bytes;
        } else {
            depth_bytes.emplace(Key(mem), bytes);
        }
        depth_total += bytes;
        const uint64_t tot = depth_total;
        pthread_mutex_unlock(&mtx);
        platform::MemoryAccount::SetPoolBytes(platform::MemPool::DepthDedicated, tot);
    }

    void RemoveDepth(VkDeviceMemory mem) {
        if (mem == VK_NULL_HANDLE) return;
        pthread_mutex_lock(&mtx);
        auto it = depth_bytes.find(Key(mem));
        if (it != depth_bytes.end()) {
            depth_total = (depth_total >= it->second) ? (depth_total - it->second) : 0ull;
            depth_bytes.erase(it);
            const uint64_t tot = depth_total;
            pthread_mutex_unlock(&mtx);
            platform::MemoryAccount::SetPoolBytes(platform::MemPool::DepthDedicated, tot);
            return;
        }
        pthread_mutex_unlock(&mtx);
    }
};

DedicatedMemAccount& GlobalDedicatedMemAccount();

} // namespace mariachii::gpu::rt_internal
