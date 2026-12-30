#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

void main() {
    vec2 pos[6] = vec2[6](
        vec2(-0.16, -0.20), vec2(0.16, -0.20), vec2(0.16, 0.20),
        vec2( 0.16,  0.20), vec2(-0.16, 0.20), vec2(-0.16, -0.20)
    );
    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}
