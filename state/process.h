// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include "state/archive.h"
namespace mariachii::cpu {
struct CpuState;
}
namespace mariachii::kernel {
class Microkernel;
}
namespace mariachii::state {

// Dispatch state only. Native stacks, locks, JIT addresses and CPU-local
// caches are created by the new session, never read from a checkpoint.
class Process {
public:
    static uint64_t LayoutFingerprint();
    bool Transfer(Archive& a, kernel::Microkernel& k, cpu::CpuState& main);
    bool Prepare(kernel::Microkernel& k, cpu::CpuState& main);
    void Start(kernel::Microkernel& k, cpu::CpuState& main);

private:
    bool Thread(Archive& a, kernel::Microkernel& k, cpu::CpuState& state, size_t id);
    bool Queue(kernel::Microkernel& k, cpu::CpuState& main);
    uint64_t tick_ = 0;
    bool loaded_ = false;
};
} // namespace mariachii::state
