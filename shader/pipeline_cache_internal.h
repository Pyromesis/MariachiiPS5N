// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "shader/pipeline_cache.h"
#include "shader/descriptor_plan.h"
#include "gpu/tegra_regs.h"
#include "platform/ps5/log.h"
#include "platform/shader_reserve.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/kernel.h>
#include <pthread.h>
#endif

namespace mariachii::shader::pipeline_cache_detail {

inline bool SpirvUsesDescriptorSet2(const std::vector<uint32_t>& spv) {
    if (spv.size() < 6u || spv[0] != 0x07230203u) return false;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size() || op == 54u) break;
        if (op == 71u && wc >= 4u && spv[i + 2u] == 34u && spv[i + 3u] == 2u) return true;
        i += wc;
    }
    return false;
}


inline bool GplSpirvUsesSubgroup(const std::vector<uint32_t>& spv) {
    if (spv.size() < 6u) return false;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u) {
            const uint32_t cap = spv[i + 1u];
            if (cap >= 61u && cap <= 69u) return true;
        } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
            break;
        }
        i += wc;
    }
    return false;
}


void PlanTicAccess(CompiledPipeline& cp, const Switch2GraphicsSpirvPair& pair);
void PlanTicAccess(CompiledPipeline& cp, const Switch2MeshSpirvBundle& bundle);
void PopulateBindingResolveMeta(CompiledPipeline& cp);

#ifndef MARIACHII_HOST_BUILD
inline void ReleaseReserve(int64_t base, size_t bytes) {
    if (sceKernelReleaseDirectMemory(base, bytes) != 0)
        platform::Log("pipe_cache: could not return unused shader arena memory");
}
#endif


// Bind the fallback to the compiler thread for one Vulkan call. A cache hit
// leaves the reservation intact even if every free kernel extent is tiny.
class ShaderArenaGuard {
public:
    ShaderArenaGuard() {
#ifndef MARIACHII_HOST_BUILD
        slot_ = platform::shader_dm_reserve.Claim((uintptr_t)pthread_self());
        if (slot_ == platform::ShaderReserve::kNone) {
            int64_t start = -1;
            size_t available = 0;
            ready_ = sceKernelAvailableDirectMemorySize(0, sceKernelGetDirectMemorySize(),
                platform::ShaderReserve::kAlignment, &start, &available) == 0 &&
                available >= platform::ShaderReserve::kArena;
        }
#endif
    }
    ShaderArenaGuard(const ShaderArenaGuard&) = delete;
    ShaderArenaGuard& operator=(const ShaderArenaGuard&) = delete;
    ~ShaderArenaGuard() { Finish(); }
    explicit operator bool() const { return ready_; }
    void Finish() {
#ifndef MARIACHII_HOST_BUILD
        platform::shader_dm_reserve.Return(slot_, ReleaseReserve);
        slot_ = platform::ShaderReserve::kNone;
#endif
    }

private:
    bool ready_ = true;
#ifndef MARIACHII_HOST_BUILD
    size_t slot_ = platform::ShaderReserve::kNone;
#endif
};

inline bool TransientAllocationFailure(VkResult result) {
    return result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY;
}


} // namespace mariachii::shader::pipeline_cache_detail
