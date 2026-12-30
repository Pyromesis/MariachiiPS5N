// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstddef>

namespace mariachii::host {

// Each subgroup takes a divergent branch, then all lanes count up to
// three in a loop. Store to a guest range starting one word past base.
inline constexpr uint32_t kComputeStore[]{
    0x00007919u,0,0x2100u,0, // lane x
    0x00017919u,0,0x2500u,0, // group x
    0x00027919u,0,0x2600u,0, // group y
    0x02017824u,3,0x078e0201u,0,
    0x01027824u,32,0x078e0200u,0,
    0x02067824u,4,0x078e02ffu,0,
    0x00077802u,0,0x0f00u,0,
    0x02047824u,37,0x078e0201u,0,
    0x0000780cu,16,0x03f01070u,0, // P0 = lane < 16
    0x00008947u,16,0x03800000u,0, // @!P0 skip the add
    0x04047810u,13,0x07ffe0ffu,0,
    0x00057802u,0,0x0f00u,0,
    0x04047810u,7,0x07ffe0ffu,0,  // loop
    0x05057810u,1,0x07ffe0ffu,0,
    0x0500780cu,3,0x03f01070u,0,
    0x00000947u,0xffffffc0u,0x0383ffffu,0,
    0x00087ab9u,0xc00u,0xa00u,0,
    0x06007986u,4,0x0c10a908u,0,
    0x0000794du,0,7u<<23,0,
};

// Only original, bounded instruction sequences enter the execution test.
// R0 is the local lane, R6:R7 the destination offset, R4 the result.
template<size_t N>
constexpr auto StoreFixture(const uint32_t (&body)[N]) {
    static_assert(N % 4 == 0);
    std::array<uint32_t,40+N> code{};
    for (size_t i = 0; i < 28; ++i) code[i] = kComputeStore[i];
    for (size_t i = 0; i < N; ++i) code[i+28] = body[i];
    for (size_t i = 0; i < 12; ++i) code[i+28+N] = kComputeStore[64+i];
    return code;
}

// The vector form takes both arms within a subgroup. The uniform form
// forces the second arm. Both offsets are relative to the first case.
inline constexpr auto kIndexedBranch = StoreFixture({
    0x00057802u,0,0xf00u,0,
    0x0000780cu,16,0x03f01070u,0,
    0x00058802u,32,0xf00u,0,
    0x05007949u,0,0x03800000u,0,
    0x00047802u,17,0xf00u,0,
    0x00007947u,16,0x03800000u,0,
    0x00047802u,31,0xf00u,0,
});
inline constexpr auto kIndexedUniform = StoreFixture({
    0x00057882u,32,0,0,
    0x05007958u,0,0x0b800000u,0,
    0x00047802u,17,0xf00u,0,
    0x00007947u,16,0x03800000u,0,
    0x00047802u,31,0xf00u,0,
});

// Load a storage image selector through a pointer 16 bytes into a
// descriptor block. Resolution must use the live dispatch's base.
inline constexpr std::array<uint32_t,16> kImageSelector{
    0x00047ab9u,0x1800u,0xa00u,0,
    0xff067981u,0xfffff004u,0x0c1ea900u,0,
    0x0000799cu,0x60000008u,0x00100f06u,0,
    0x0000794du,0,7u<<23,0,
};

inline constexpr auto kLoopEscape = StoreFixture({
    0x00047802u,5,0x0f00u,0,
    0x00057802u,0,0x0f00u,0,
    0x04047810u,7,0x07ffe0ffu,0,
    0x0000780cu,16,0x03f01070u,0,
    0x00000947u,64,0x03800000u,0, // half the lanes leave after one iteration
    0x05057810u,1,0x07ffe0ffu,0,
    0x0500780cu,3,0x03f01070u,0,
    0x00000947u,0xffffffa0u,0x0383ffffu,0,
    0x04047810u,2,0x07ffe0ffu,0,
});

// Row r of the 8x8 matrix contains eight copies of 1+r/8 in binary16.
constexpr auto MatrixFixture(uint32_t opcode, uint32_t parameter) {
    const uint32_t body[]{
        0x00087824u,4,0x078e02ffu,0,
        0x00097824u,16,0x078e02ffu,0,
        0x000a7819u,2,0x000016ffu,0,
        0x000b7802u,0x3c003c00u,0x0f00u,0,
        0x0a0a7824u,0x00800080u,0x078e020bu,0,
        0x08007388u,10,0x00000800u,0,
        0x00007b1du,0,0,0,
        0x090c783bu,0,0,0,
        0x000d7202u,12,0x0f00u,0,
        0x000e7202u,12,0x0f00u,0,
        0x000f7202u,12,0x0f00u,0,
        0x00107802u,0x3c003c00u,0x0f00u,0,
        0x00117802u,0x3c003c00u,0x0f00u,0,
        opcode,parameter,opcode == 0x0c04723cu ? 0x8ffu : 0u,0,
    };
    return StoreFixture(body);
}
inline constexpr auto kTranspose = MatrixFixture(0x0c04723au,0);
inline constexpr auto kMultiplyOnes = MatrixFixture(0x0c04723cu,16);
inline constexpr auto kMultiply = MatrixFixture(0x0c04723cu,12);

inline uint32_t FixtureWord(const void* code, uint32_t index) {
    const auto lane = index%32;
    if (code == kIndexedBranch.data()) return lane < 16 ? 17 : 31;
    if (code == kIndexedUniform.data()) return 31;
    if (code == kLoopEscape.data()) return lane < 16 ? 12 : 28;
    if (code == kTranspose.data() || code == kMultiply.data() || code == kMultiplyOnes.data()) {
        auto half = [&](uint32_t column) {
            if (code == kTranspose.data()) return 0x3c00u + 128u*column;
            const auto product = float((8+lane/4)*(code == kMultiplyOnes.data() ? 8 : 8+column)) * 0.25f;
            return (std::bit_cast<uint32_t>(product) >> 13) - (112u << 10);
        };
        const auto col = lane%4*2;
        return half(col) | (half(col+1) << 16);
    }
    return index*37+index/32+(lane<16 ? 13 : 0)+21;
}

} // namespace mariachii::host
