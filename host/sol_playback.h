// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "kernel/microkernel.h"
#include "platform/ps5/clock.h"

namespace mariachii {
struct SolPlayback {
    cpu::CpuState* main = nullptr;
    uint64_t next = 0, previous = 0, previous_host = 0;
    unsigned stage = 0;
    bool failed = false;

    // Return true when the ticker is owned by the menu.
    bool Tick(kernel::Microkernel& k) {
        if (!main || stage == 3 || failed) return false;
        auto now = platform::NowNs();
        if (!next) next = now + 10000000;
        if (now < next) return k.Frozen();
        auto tick = k.Ipc().GuestNowNs();
        if (!k.Frozen()) {
            if (!k.Pausing()) {
                if (stage) {
                    const auto elapsed = now - previous_host;
                    const auto diff = tick - previous;
                    const auto expected = elapsed * k.GuestRate();
                    if (diff < expected * 8 / 10 || diff > expected * 12 / 10) {
                        failed = true;
                        return false;
                    }
                }
                k.RequestPause();
            }
            if (!k.TryFreeze(*main)) return false;
            previous = k.Ipc().GuestNowNs();
            next = now + 13000000;
            return true;
        }
        if (previous != tick) failed = true;
        constexpr unsigned rates[]{2,3,1};
        k.ResumeGuest(rates[stage++]);
        previous = k.Ipc().GuestNowNs();
        previous_host = platform::NowNs();
        if (previous < tick) failed = true;
        next = previous_host + 7500000;
        return false;
    }
};
} // namespace mariachii
