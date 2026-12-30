#version 450
// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
layout(std140, set = 0, binding = 0) uniform DynTile {
    vec4 rect; // (x0, y0, x1, y1) in NDC
    vec4 color;
} u_tile;

layout(location = 0) out vec4 v_color;

void main() {
    vec2 corners[6] = vec2[6](
        vec2(u_tile.rect.x, u_tile.rect.y),
        vec2(u_tile.rect.z, u_tile.rect.y),
        vec2(u_tile.rect.z, u_tile.rect.w),
        vec2(u_tile.rect.z, u_tile.rect.w),
        vec2(u_tile.rect.x, u_tile.rect.w),
        vec2(u_tile.rect.x, u_tile.rect.y)
    );
    gl_Position = vec4(corners[gl_VertexIndex], 0.0, 1.0);
    v_color = u_tile.color;
}
