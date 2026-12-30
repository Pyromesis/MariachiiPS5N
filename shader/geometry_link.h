// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <spirv/unified1/spirv.hpp11>
#include <bit>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::shader::geometry {

inline constexpr uint32_t kNumGenerics = 32u;

enum class Attribute : uint32_t {
    PositionX = 0,
    PositionY = 1,
    PositionZ = 2,
    PositionW = 3,
    Generic0X = 4,
    LegacyFlag = Generic0X + kNumGenerics * 4u,
    MaxAttributes = LegacyFlag + 1u,
};

constexpr Attribute operator+(Attribute attr, uint32_t offset) noexcept {
    return static_cast<Attribute>(static_cast<uint32_t>(attr) + offset);
}

struct VaryingState {
    std::bitset<static_cast<size_t>(Attribute::MaxAttributes)> mask{};

    bool operator==(const VaryingState&) const = default;

    void Set(Attribute attr, bool state = true) noexcept {
        const auto idx = static_cast<size_t>(attr);
        if (idx < mask.size()) mask[idx] = state;
    }

    bool operator[](Attribute attr) const noexcept {
        const auto idx = static_cast<size_t>(attr);
        return idx < mask.size() && mask[idx];
    }

    bool Generic(size_t index, size_t component) const noexcept {
        if (index >= kNumGenerics || component >= 4u) return false;
        return mask[static_cast<size_t>(Attribute::Generic0X) + index * 4u + component];
    }

    bool Generic(size_t index) const noexcept {
        return Generic(index, 0) || Generic(index, 1) || Generic(index, 2) || Generic(index, 3);
    }

    void ClearGeneric(size_t index) noexcept {
        if (index >= kNumGenerics) return;
        for (size_t c = 0; c < 4u; ++c) {
            mask[static_cast<size_t>(Attribute::Generic0X) + index * 4u + c] = false;
        }
    }

    bool Legacy() const noexcept {
        return mask[static_cast<size_t>(Attribute::LegacyFlag)];
    }
};

struct StageInfo {
    VaryingState loads{};
    VaryingState passthrough{};
};

// Keep whole vectors, all fixed-function outputs and the original guest indices.
template <typename Varying = VaryingState, typename Consumer = StageInfo>
inline void Prune(Varying& stores, const Consumer* consumer) {
    if (consumer && consumer->loads.Legacy()) return;
    for (uint32_t i = 0; i < kNumGenerics; ++i) {
        if (consumer && (consumer->loads.Generic(i) || consumer->passthrough.Generic(i))) continue;
        if constexpr (requires { stores.ClearGeneric(i); }) {
            stores.ClearGeneric(i);
        } else {
            static const size_t generic0x = [] {
                Varying probe{};
                for (size_t bit = 0; bit < probe.mask.size(); ++bit) {
                    probe.mask.set(bit);
                    if (probe.Generic(0, 0)) return bit;
                    probe.mask.reset(bit);
                }
                return size_t(0);
            }();
            for (uint32_t c = 0; c < 4u; ++c) stores.mask.reset(generic0x + i * 4u + c);
        }
    }
}

template <typename Varying = VaryingState>
inline void Prune(Varying& stores, std::nullptr_t) {
    Prune<Varying, StageInfo>(stores, nullptr);
}

template <typename Varying = VaryingState>
inline uint32_t GenericMask(const Varying* stores) {
    uint32_t mask = 0;
    if (stores) {
        for (uint32_t i = 0; i < kNumGenerics; ++i)
            if (stores->Generic(i)) mask |= 1u << i;
    }
    return mask;
}

// Change only the link Location decorations, after indexed attribute accesses
// and interpolation are lowered. Preserve Patch-decorated variables.
template <typename Varying = VaryingState>
inline void Pack(std::vector<uint32_t>& code, const Varying* inputs, const Varying* outputs) {
    const uint32_t in = GenericMask(inputs), out = GenericMask(outputs);
    if (!(in | out) || code.size() <= 5) return;
    std::vector<uint32_t> locations(code[3]);
    std::vector<uint8_t> is_patch(code[3], 0u);
    for (size_t i = 5; i < code.size();) {
        const auto op = static_cast<spv::Op>(code[i] & 0xffffu);
        const uint32_t size = code[i] >> 16;
        if (op == spv::Op::OpFunction || !size || size > code.size() - i) break;
        if (op == spv::Op::OpDecorate && size == 4 &&
            code[i + 2] == static_cast<uint32_t>(spv::Decoration::Location)) {
            if (code[i + 1] < locations.size()) locations[code[i + 1]] = static_cast<uint32_t>(i + 3);
        } else if (op == spv::Op::OpDecorate && size >= 3 &&
                   code[i + 2] == static_cast<uint32_t>(spv::Decoration::Patch)) {
            if (code[i + 1] < is_patch.size()) is_patch[code[i + 1]] = 1u;
        } else if (op == spv::Op::OpVariable && size >= 4) {
            const auto storage = static_cast<spv::StorageClass>(code[i + 3]);
            const uint32_t mask = storage == spv::StorageClass::Input ? in :
                                  storage == spv::StorageClass::Output ? out : 0u;
            const uint32_t id = code[i + 2];
            if (id < locations.size() && !is_patch[id]) {
                const uint32_t word = locations[id];
                if (word && code[word] < 32 && (mask & (1u << code[word])))
                    code[word] = static_cast<uint32_t>(std::popcount(mask & ((1u << code[word]) - 1u)));
            }
        }
        i += size;
    }
}

inline void Pack(std::vector<uint32_t>&, std::nullptr_t, std::nullptr_t) {}

template <typename Varying = VaryingState>
inline void Pack(std::vector<uint32_t>& code, std::nullptr_t, const Varying* outputs) {
    Pack<Varying>(code, static_cast<const Varying*>(nullptr), outputs);
}

template <typename Varying = VaryingState>
inline void Pack(std::vector<uint32_t>& code, const Varying* inputs, std::nullptr_t) {
    Pack<Varying>(code, inputs, static_cast<const Varying*>(nullptr));
}

} // namespace mariachii::shader::geometry
