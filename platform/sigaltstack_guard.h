// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <csignal>
#include <cstddef>
#include <sys/mman.h>

namespace mariachii::platform {

// Per-thread 64 KiB POSIX sigaltstack guard so stack overflows on worker/guest/GPU
// threads still execute SigsegvHandler (SA_ONSTACK) and write latest.mcrash cleanly.
class ScopedSigAltStack {
public:
    static constexpr size_t kAltStackBytes = 65536u;

    ScopedSigAltStack() {
        void* mem = mmap(nullptr, kAltStackBytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED || mem == nullptr) return;
        stack_t ss{};
        ss.ss_sp = mem;
        ss.ss_size = kAltStackBytes;
        ss.ss_flags = 0;
        if (sigaltstack(&ss, &prev_) == 0) {
            mem_ = mem;
            installed_ = true;
        } else {
            munmap(mem, kAltStackBytes);
        }
    }

    ~ScopedSigAltStack() {
        if (installed_) {
            stack_t disable{};
            disable.ss_flags = SS_DISABLE;
            (void)sigaltstack((prev_.ss_sp != nullptr && (prev_.ss_flags & SS_DISABLE) == 0)
                                  ? &prev_ : &disable,
                              nullptr);
            installed_ = false;
        }
        if (mem_ != nullptr) {
            munmap(mem_, kAltStackBytes);
            mem_ = nullptr;
        }
    }

    ScopedSigAltStack(const ScopedSigAltStack&) = delete;
    ScopedSigAltStack& operator=(const ScopedSigAltStack&) = delete;

private:
    void* mem_ = nullptr;
    stack_t prev_{};
    bool installed_ = false;
};

} // namespace mariachii::platform
