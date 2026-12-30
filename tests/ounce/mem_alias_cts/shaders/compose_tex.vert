#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(location = 0) out vec2 v_uv;

void main() {
    // Top-Left quadrant: NDC x in [-1, 0], y in [-1, 0]
    vec2 pos[6] = vec2[6](
        vec2(-1.0, -1.0), vec2(0.0, -1.0), vec2(0.0, 0.0),
        vec2( 0.0,  0.0), vec2(-1.0, 0.0), vec2(-1.0, -1.0)
    );
    vec2 uv[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(1.0, 1.0), vec2(0.0, 1.0), vec2(0.0, 0.0)
    );
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
    v_uv = uv[gl_VertexIndex];
}
