// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdint>

namespace mariachii::kernel {

enum class HidCommandDisposition : uint8_t {
    Implemented = 0,
    CompatFallback = 1,
    Unclassified = 2,
};

// Explicit classification for HID IPC commands across session and domain dispatch.
// object_kind is the numeric value of IpcHle::DomainObjKind (0 == Root).
HidCommandDisposition ClassifyHidCommand(uint32_t cmd_id, bool is_domain,
                                         uint32_t object_kind,
                                         const char* handle_name) noexcept;

} // namespace mariachii::kernel
