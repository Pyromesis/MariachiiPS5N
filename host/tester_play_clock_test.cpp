// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/tester_play_clock.h"

#include <cstdio>

using mariachii::platform::tester::TesterPlayClock;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "play clock test failed at line %d\n", __LINE__); return 1; \
} } while (0)

int main() {
    TesterPlayClock clock;
    TesterPlayClock::Game game;
    uint64_t now = 0;
    auto tick = [&](uint64_t us, uint64_t shown) {
        now += us * 1000;
        clock.Observe(game, now, shown);
    };
    // Launch and the first real picture do not establish an interval.
    tick(9'000'000, 0);
    tick(2'000'000, 1);
    tick(16'667, 1);
    CHECK(clock.ActiveMs() == 0);
    // Repeated display samples and skipped IDs at a faster guest rate
    // both count wall time. Rounding each frame would lose a millisecond.
    tick(16'667, 2);
    tick(16'667, 6);
    CHECK(clock.ActiveMs() == 50);
    tick(500, 7);
    tick(500, 8);
    CHECK(clock.ActiveMs() == 51);

    // Paused work, six explicit steps and a late output marker must not
    // start the timer. Resume needs two new pictures.
    game.Interrupt(9);
    now += 500'000'000;
    for (uint64_t n = 10; n <= 15; ++n) game.Interrupt(n);
    tick(10'000, 14);
    tick(10'000, 15);
    tick(10'000, 16);
    CHECK(clock.ActiveMs() == 51);
    tick(10'000, 17);
    CHECK(clock.ActiveMs() == 61);

    // A game running at one frame per second still gets the full second.
    for (int i = 0; i < 9; ++i) tick(100'000, 17);
    CHECK(clock.ActiveMs() == 61);
    tick(100'000, 18);
    CHECK(clock.ActiveMs() == 1061);
    // An indefinite freeze adds nothing, including on the recovery marker.
    for (int i = 0; i < 300; ++i) tick(20'000, 18);
    tick(20'000, 19);
    CHECK(clock.ActiveMs() == 1061);
    tick(20'000, 20);
    CHECK(clock.ActiveMs() == 1081);

    // A missing ticker, backwards monotonic reading or stale sequence
    // cannot bridge two play intervals.
    tick(400'000, 21);
    CHECK(clock.ActiveMs() == 1081);
    tick(12'000, 22);
    now -= 5'000'000;
    tick(0, 23);
    tick(12'000, 21);
    tick(12'000, 23);
    tick(12'000, 24);
    CHECK(clock.ActiveMs() == 1093);
    tick(20'000, 25);
    CHECK(clock.ActiveMs() == 1113);

    // Home and a new guest (including a restored sequence) start a fresh
    // observation window while the launch total keeps its earlier value.
    TesterPlayClock::Game restored;
    now += 20'000'000'000ull;
    clock.Observe(restored, now, 8000);
    CHECK(clock.ActiveMs() == 1113);
    clock.Observe(restored, now + 20'000'000, 8001);
    CHECK(clock.ActiveMs() == 1133);
    // Advancing a full audio clip and leaving the menu do not turn
    // background or late pictures into active play.
    for (uint64_t id = 8002; id <= 8061; ++id) {
        now += 20'000'000;
        restored.Interrupt(id);
    }
    clock.Observe(restored, now, 8061);
    clock.Observe(restored, now + 20'000'000, 8062);
    CHECK(clock.ActiveMs() == 1133);
    clock.Observe(restored, now + 40'000'000, 8063);
    CHECK(clock.ActiveMs() == 1153);
    TesterPlayClock next_launch;
    CHECK(next_launch.ActiveMs() == 0);
    return 0;
}
