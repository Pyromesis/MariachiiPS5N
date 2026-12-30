// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)

#include <atomic>
#include <cstdint>

namespace mariachii::platform::tester {

// One writer, the current game's display ticker. Presence can read the
// cumulative launch total without sharing the ticker or menu locks.
class TesterPlayClock {
public:
    struct Game {
        uint64_t picture = 0;
        uint64_t tick_ns = 0;
        uint64_t shown_ns = 0;
        bool anchored = false;

        // Ignore pictures already submitted when leaving the game for a
        // menu or advancing a Step, even if the marker arrives afterwards.
        void Interrupt(uint64_t submitted) { *this = Game{submitted}; }
    };

    void Observe(Game& game, uint64_t now_ns, uint64_t shown) {
        // A missing ticker may indicate suspend. Allow a much slower
        // game while the ticker is alive, but never extrapolate a stall.
        constexpr uint64_t max_tick_gap = 250'000'000;
        constexpr uint64_t max_picture_gap = 2'000'000'000;
        if (now_ns < game.tick_ns || now_ns - game.tick_ns > max_tick_gap || shown < game.picture)
            game.anchored = false;
        game.tick_ns = now_ns;
        if (shown <= game.picture) return;
        if (game.anchored && now_ns - game.shown_ns <= max_picture_gap) {
            const auto ns = active_ns_.load(std::memory_order_relaxed) + (now_ns - game.shown_ns);
            active_ns_.store(ns < kLimitNs ? ns : kLimitNs, std::memory_order_relaxed);
        }
        game.picture = shown;
        game.shown_ns = now_ns;
        game.anchored = true;
    }

    uint64_t ActiveMs() const { return active_ns_.load(std::memory_order_relaxed) / 1'000'000; }

private:
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    static constexpr uint64_t kLimitNs = 365ull * 24 * 3600 * 1'000'000'000;
    std::atomic<uint64_t> active_ns_{0};
};

} // namespace mariachii::platform::tester

#endif
