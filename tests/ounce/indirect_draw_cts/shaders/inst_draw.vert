#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) in vec4 in_rect;  // (x0, y0, x1, y1)
layout(location = 1) in vec4 in_color;

layout(push_constant) uniform InstPush {
    uint check_nonzero_inst;
} pc;

layout(location = 0) out vec4 v_color;

void main() {
    vec2 corners[6] = vec2[6](
        vec2(in_rect.x, in_rect.y),
        vec2(in_rect.z, in_rect.y),
        vec2(in_rect.z, in_rect.w),
        vec2(in_rect.z, in_rect.w),
        vec2(in_rect.x, in_rect.w),
        vec2(in_rect.x, in_rect.y)
    );
    gl_Position = vec4(corners[gl_VertexIndex], 0.0, 1.0);
    if (pc.check_nonzero_inst != 0u && gl_InstanceIndex == 0) {
        v_color = vec4(1.0, 0.0, 0.0, 1.0);
    } else {
        v_color = in_color;
    }
}
