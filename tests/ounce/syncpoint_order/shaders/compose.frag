#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(std430, set = 0, binding = 0) readonly buffer BufD {
    uint words[64];
} buf_d;

layout(push_constant) uniform ComposePush {
    uint frame_idx;
    uint status_ok;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    uint f1 = pc.frame_idx + 1u;
    bool d_ok = (buf_d.words[0] == 0xCAFEBABEu) &&
                (buf_d.words[1] == f1) &&
                (buf_d.words[2] == f1 * 31u + 0x1357u) &&
                (buf_d.words[3] == 3u);

    bool in_center = (abs(v_uv.x - 0.5) < 0.08) && (abs(v_uv.y - 0.5) < 0.10);
    if (in_center) {
        if (d_ok && pc.status_ok != 0u) {
            out_color = vec4(20.0 / 255.0, 224.0 / 255.0, 120.0 / 255.0, 1.0);
        } else {
            out_color = vec4(230.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0);
        }
        return;
    }

    if (!d_ok) {
        out_color = vec4(24.0 / 255.0, 12.0 / 255.0, 12.0 / 255.0, 1.0);
        return;
    }

    uint qx = (v_uv.x >= 0.5) ? 1u : 0u;
    uint qy = (v_uv.y >= 0.5) ? 1u : 0u;
    uint q = qy * 2u + qx;
    vec4 c = unpackUnorm4x8(buf_d.words[4u + q]);
    out_color = vec4(c.rgb, 1.0);
}
