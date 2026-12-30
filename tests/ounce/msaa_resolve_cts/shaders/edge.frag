#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) out vec4 out_mrt0;

void main() {
    out_mrt0 = vec4(230.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0);
}
