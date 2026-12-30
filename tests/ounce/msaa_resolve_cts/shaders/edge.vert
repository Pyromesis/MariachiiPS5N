#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

void main() {
    vec2 verts[3] = vec2[3](
        vec2(-0.45, 0.32),
        vec2( 0.55, 0.38),
        vec2( 0.00, 0.90)
    );
    gl_Position = vec4(verts[gl_VertexIndex], 0.25, 1.0);
}
