// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>

namespace mariachii::kernel {

// Explicit classification of Horizon services routed through account, social,
// network, peripheral, and GenericStub handlers. Used for audit/diagnostics
// and unit tests without altering guest-visible IPC return semantics.
enum class FallbackPolicy : uint8_t {
    Implemented = 0,
    Approximate = 1,
    CompatFallback = 2,
    ExplicitlyUnsupported = 3,
    Unclassified = 4,
};

const char* FallbackPolicyName(FallbackPolicy policy) noexcept;
FallbackPolicy ClassifyFallbackService(const char* name, uint32_t cmd_id) noexcept;

} // namespace mariachii::kernel
