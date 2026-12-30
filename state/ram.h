// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "state/archive.h"
namespace mariachii::kernel {
class Microkernel;
}
namespace mariachii::memory {
class GuestMemory;
}
namespace mariachii::state {

// Captured once just after the loader has seeded guest memory. An unchanged
// loader page is reconstructed by that same loader, never from host pointers.
class Ram {
public:
    static uint64_t LayoutFingerprint();
    uint64_t Baseline(memory::GuestMemory& mem);
    bool Transfer(Archive& ar, kernel::Microkernel& kernel);

private:
    struct Scratch;
    struct Alias {
        uint64_t va;
        size_t unit;
    };
    bool Topology(Archive& ar, kernel::Microkernel& kernel, Scratch& s);
    bool Cold(memory::GuestMemory& mem, size_t u, Scratch& s);
    bool FlushCold(memory::GuestMemory& mem, Scratch& s);
    void PublishCold(memory::GuestMemory& mem, size_t u, uint32_t index);
    bool Copy(memory::GuestMemory& mem, size_t u, uint64_t va, uint8_t* dst);
    bool Units(Archive& ar, memory::GuestMemory& mem, Scratch& s);
    std::vector<std::pair<size_t, uint64_t>> base_;
    uint64_t digest_ = 0;
};
} // namespace mariachii::state
