// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace mariachii::shader {
struct DescriptorBindingSpec;

// Indices into the pipeline's resolved slots, not shader-local binding numbers.
// An incomplete proof always selects the full heap.
struct TicAccessPlan {
    static constexpr unsigned kMaxSources = 8;
    uint8_t sources[kMaxSources]{};
    struct Read {
        uint8_t source, stage;
        std::vector<uint32_t> program;
    };
    std::vector<Read> reads;
    uint8_t count = 0, whole_mask = 0;
    bool complete = false;

    bool Whole(unsigned slot) const { return (whole_mask & (1u << slot)) != 0; }
    bool Append(const TicAccessPlan& other);
    bool Record(uint8_t source, uint8_t stage, std::vector<uint32_t> program);
};

TicAccessPlan AnalyzeTicAccess(std::span<const uint32_t> words,
                               std::span<const DescriptorBindingSpec> bindings,
                               uint32_t stage_mask, uint32_t local_set);
} // namespace mariachii::shader
