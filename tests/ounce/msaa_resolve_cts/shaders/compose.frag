#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(set = 0, binding = 0) uniform sampler2D u_res0;
layout(set = 0, binding = 1) uniform sampler2D u_res1;

layout(std430, set = 0, binding = 2) readonly buffer VerifyBuf {
    uint ok;
    uint flags;
    uint edge_blends;
    uint interior_reds;
} vbuf;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    bool in_center = (abs(v_uv.x - 0.5) < 0.08) && (abs(v_uv.y - 0.5) < 0.10);
    if (in_center) {
        if (vbuf.ok == 1u) {
            out_color = vec4(20.0 / 255.0, 224.0 / 255.0, 120.0 / 255.0, 1.0);
        } else {
            out_color = vec4(230.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0);
        }
        return;
    }

    vec2 local_uv = fract(v_uv * 2.0);
    if (v_uv.x < 0.5 && v_uv.y < 0.5) {
        // Quadrant 0: res0 left half (Blue)
        vec2 uv = vec2(mix(0.06, 0.44, local_uv.x), mix(0.06, 0.44, local_uv.y));
        out_color = vec4(texture(u_res0, uv).rgb, 1.0);
    } else if (v_uv.x >= 0.5 && v_uv.y < 0.5) {
        // Quadrant 1: res0 right half (Green)
        vec2 uv = vec2(mix(0.56, 0.94, local_uv.x), mix(0.06, 0.44, local_uv.y));
        out_color = vec4(texture(u_res0, uv).rgb, 1.0);
    } else if (v_uv.x < 0.5 && v_uv.y >= 0.5) {
        // Quadrant 2: res1 (Gold)
        vec2 uv = vec2(mix(0.06, 0.94, local_uv.x), mix(0.06, 0.94, local_uv.y));
        out_color = vec4(texture(u_res1, uv).rgb, 1.0);
    } else {
        // Quadrant 3: res0 MSAA edge-coverage strip
        vec2 uv = vec2(mix(0.15, 0.85, local_uv.x), mix(0.60, 0.94, local_uv.y));
        out_color = vec4(texture(u_res0, uv).rgb, 1.0);
    }
}
