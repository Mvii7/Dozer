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

layout(location = 0) in vec2 in_local_pos;
layout(location = 0) out vec4 frag_color;

const float LOGICAL_W = 92.0;
const float LOGICAL_H = 26.0;
const float TWO_PI = 6.28318530718;

// 5x7 bitmap glyphs for "Shaders" (bit 4 = leftmost pixel, row 0 = top).
const uint GLYPHS[49] = uint[49](
    14u, 17u, 16u, 14u,  1u, 17u, 14u, // S
    16u, 16u, 22u, 25u, 17u, 17u, 17u, // h
     0u,  0u, 14u,  1u, 15u, 17u, 15u, // a
     1u,  1u, 13u, 19u, 17u, 17u, 15u, // d
     0u,  0u, 14u, 17u, 31u, 16u, 14u, // e
     0u,  0u, 22u, 25u, 16u, 16u, 16u, // r
     0u,  0u, 15u, 16u, 14u,  1u, 30u  // s
);

float SdRoundedBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float SampleText(vec2 p) {
    vec2 text_origin = vec2(31.0, 8.625);
    const float pixel_size = 1.25;
    vec2 rel = (p - text_origin) / pixel_size;
    if (rel.x < 0.0 || rel.y < 0.0 || rel.x >= 41.0 || rel.y >= 7.0) {
        return 0.0;
    }

    int gx = int(floor(rel.x));
    int glyph_idx = gx / 6;
    int col = gx - glyph_idx * 6;
    int row = int(floor(rel.y));
    if (glyph_idx < 0 || glyph_idx >= 7 || col >= 5 || row < 0 || row >= 7) {
        return 0.0;
    }

    uint bits = GLYPHS[glyph_idx * 7 + row];
    uint mask = 1u << uint(4 - col);
    return (bits & mask) != 0u ? 1.0 : 0.0;
}

void main() {
    float scale = pill_size.y / LOGICAL_H;
    vec2 p = in_local_pos / scale;

    float aa = 1.0 / max(scale, 0.5);
    vec2 center = vec2(LOGICAL_W * 0.5, LOGICAL_H * 0.5);
    vec2 half_ext = vec2(LOGICAL_W * 0.5 - 0.5, LOGICAL_H * 0.5 - 0.5);
    float pill_dist = SdRoundedBox(p - center, half_ext, LOGICAL_H * 0.5 - 0.5);

    float pill_alpha = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, pill_dist);
    if (pill_alpha <= 0.001) {
        discard;
    }

    // Dark translucent background
    vec4 color = vec4(12.0 / 255.0, 14.0 / 255.0, 18.0 / 255.0, 0.72 * pill_alpha);

    // Subtle 1px light border
    float border = (1.0 - smoothstep(-aa * 0.5, aa * 0.5, abs(pill_dist + 0.5) - 0.5)) * pill_alpha;
    vec3 border_rgb = vec3(1.0);
    float border_a = 0.14 * border;
    color.rgb = mix(color.rgb, border_rgb, border_a);
    color.a = max(color.a, border_a);

    // Spinner ring (track + rotating 90-degree blue arc)
    vec2 sp = p - vec2(17.0, 13.0);
    float sp_r = length(sp);
    float ring = 1.0 - smoothstep(0.9 - aa * 0.5, 0.9 + aa * 0.5, abs(sp_r - 6.0));
    if (ring > 0.001) {
        float track_a = 0.22 * ring;
        color.rgb = mix(color.rgb, vec3(1.0), track_a);
        color.a = max(color.a, track_a);

        float theta = mod(atan(sp.y, sp.x) - angle + TWO_PI * 2.0, TWO_PI);
        float arc_mask = smoothstep(0.0, 0.08, theta) * (1.0 - smoothstep(1.50, 1.62, theta));
        float arc_a = ring * arc_mask;
        vec3 arc_rgb = vec3(96.0 / 255.0, 165.0 / 255.0, 250.0 / 255.0);
        color.rgb = mix(color.rgb, arc_rgb, arc_a);
        color.a = max(color.a, arc_a);
    }

    // "Shaders" label
    float text_a = SampleText(p) * 0.92 * pill_alpha;
    if (text_a > 0.001) {
        vec3 text_rgb = vec3(248.0 / 255.0, 250.0 / 255.0, 252.0 / 255.0);
        color.rgb = mix(color.rgb, text_rgb, text_a);
        color.a = max(color.a, text_a);
    }

    vec3 out_rgb = color.rgb;
    if (encoding != 0u) {
        // Convert sRGB BT.709 into linear BT.709 nits, then match vulkan_hdr_convert.frag.
        vec3 linear = mix(out_rgb / 12.92, pow((out_rgb + 0.055) / 1.055, vec3(2.4)),
                          step(0.04045, out_rgb));
        vec3 nits = linear * reference_white;
        if (encoding == 1u) {
            const mat3 bt709_to_bt2020 = mat3(
                0.6274, 0.0691, 0.0164,
                0.3293, 0.9195, 0.0880,
                0.0433, 0.0114, 0.8956);
            const float pq_m1 = 0.1593017578125;
            const float pq_m2 = 78.84375;
            const float pq_c1 = 0.8359375;
            const float pq_c2 = 18.8515625;
            const float pq_c3 = 18.6875;
            vec3 y = pow(clamp(max(bt709_to_bt2020 * nits, 0.0) / 10000.0, 0.0, 1.0), vec3(pq_m1));
            out_rgb = pow((pq_c1 + pq_c2 * y) / (1.0 + pq_c3 * y), vec3(pq_m2));
        } else {
            out_rgb = nits / 80.0;
        }
    }

    frag_color = vec4(out_rgb, color.a * opacity);
}
