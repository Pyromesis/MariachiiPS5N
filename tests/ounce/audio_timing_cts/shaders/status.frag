#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(push_constant) uniform StatusPush {
    uint pass_ok;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    bool in_center = (abs(v_uv.x - 0.5) < 0.12) && (abs(v_uv.y - 0.5) < 0.15);
    if (in_center) {
        out_color = vec4(240.0 / 255.0, 240.0 / 255.0, 240.0 / 255.0, 1.0);
        return;
    }
    if (pc.pass_ok != 0u) {
        out_color = vec4(24.0 / 255.0, 212.0 / 255.0, 88.0 / 255.0, 1.0);
    } else {
        out_color = vec4(220.0 / 255.0, 32.0 / 255.0, 32.0 / 255.0, 1.0);
    }
}
