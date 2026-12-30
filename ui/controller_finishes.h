// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <cstdint>

namespace mariachii::ui {
struct Finish {
    const char* title;
    uint32_t primary, accent = 0;
};
inline constexpr Finish kFinishes[3][8]{{{"Glacier White", 0xeff0f7},
                               {"Midnight Black", 0x26262b},
                               {"Cosmic Red", 0xb51c43},
                               {"Starlight Blue", 0x36b5e1},
                               {"Galactic Purple", 0x7253a6},
                               {"Nova Pink", 0xe83f8a}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}},
                              {{"Light Blue & Light Red", 0x84cefb, 0xff866c},
                               {"Light Purple & Light Green", 0xb8a3e3, 0xb3edbc},
                               {"Poppy & Azure", 0xf45243, 0x4caaeb},
                               {"Mint & Rose", 0x74e5cb, 0xf3a7c2},
                               {"Pearl White", 0xe9ecf4},
                               {"Graphite", 0x393b41}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}},
                              {{"Graphite", 0x323337},
                               {"Pearl White", 0xe5e5e9},
                               {"Slate Blue", 0x335176},
                               {"Berry", 0x822739},
                               {"Forest", 0x245247},
                               {"Lavender", 0x8d80a8}, {"Oro", 0xffbe43}, {"Aurora", 0x51e4d0, 0x7752e1}}};
} // namespace mariachii::ui
