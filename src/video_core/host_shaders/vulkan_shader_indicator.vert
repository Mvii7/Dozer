// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460

layout(push_constant, std140) uniform PushConstants {
    vec2 viewport_size;
    vec2 pill_origin;
    vec2 pill_size;
    float opacity;
    float angle;
    uint encoding;
    float reference_white;
};

layout(location = 0) out vec2 out_local_pos;

const vec2 CORNERS[4] = vec2[4](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 1.0)
);

void main() {
    vec2 uv = CORNERS[gl_VertexIndex];
    vec2 px = pill_origin + uv * pill_size;
    vec2 ndc = (px / viewport_size) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    out_local_pos = uv * pill_size;
}
