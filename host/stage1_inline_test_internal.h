// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "gpu/mme64_jit.h"
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/tegra_regs.h"
#include "kernel/deadline_sched.h"
#include "kernel/vertex_preflight.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>


namespace mariachii::stage1_inline_test {
using namespace mariachii::gpu;

constexpr uint32_t base = 0x120000;
constexpr uint64_t ring_base = 0x40000000;
extern std::array<uint8_t, 128 * 1024> guest;
extern std::array<uint8_t, 128 * 1024> ring;
extern size_t cursor;

inline void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "stage1 inline check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) ::mariachii::stage1_inline_test::check((expr), __LINE__)

constexpr uint32_t packet(uint32_t method, uint32_t count, uint32_t mode = 1) {
    return (mode << 29) | (count << 16) | method;
}

inline uint32_t snapshot(const DrawResources& draw, uint32_t stage, uint32_t slot, uint32_t offset) {
    CHECK(draw.CbufValidMask(stage) & (1u << slot));
    CHECK(offset + 4 <= draw.CbufSize(stage, slot));
    const uint64_t start = draw.CbufGpuVa(stage, slot) - ring_base;
    CHECK(start < ring.size() && start + offset + 4 <= ring.size());
    uint32_t word;
    std::memcpy(&word, ring.data() + start + offset, 4);
    return word;
}

void RunStage1InlineMacroTests(DeviceBumpBuffer& ubo, Stage1FrontEnd* fe);

} // namespace mariachii::stage1_inline_test
