// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

// Shared bounds for command recording, pass construction and vertex preflight.
namespace mariachii::gpu::frame_limits {

inline constexpr uint32_t kMaxPassesPerFrame = 4096;
inline constexpr uint32_t kRtWidth = 1920;
inline constexpr uint32_t kRtHeight = 1080;
inline constexpr uint32_t kMaxRtDimW = 16384;
inline constexpr uint32_t kMaxRtDimH = 16384;

} // namespace mariachii::gpu::frame_limits
