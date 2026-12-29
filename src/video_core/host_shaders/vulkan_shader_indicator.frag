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

const float LOGICAL_W = 80.0;
const float LOGICAL_H = 26.0;
const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;

float SdRoundedBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float SdSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

float SdRingArc(vec2 p, vec2 c, float r, float a0, float a1) {
    vec2 d = p - c;
    float ang = atan(d.y, d.x);
    float rel = mod(ang - a0, TWO_PI);
    float span = mod(a1 - a0, TWO_PI);
    if (span == 0.0) {
        span = TWO_PI;
    }
    if (rel <= span) {
        return abs(length(d) - r);
    }
    vec2 p0 = c + r * vec2(cos(a0), sin(a0));
    vec2 p1 = c + r * vec2(cos(a1), sin(a1));
    return min(length(p - p0), length(p - p1));
}

float SdUpperS(vec2 p) {
    float d = SdRingArc(p, vec2(2.6, 2.32), 1.95, 0.52 * PI, 1.88 * PI);
    d = min(d, SdRingArc(p, vec2(2.6, 6.68), 2.02, -0.48 * PI, 0.88 * PI));
    return min(d, SdSeg(p, vec2(2.48, 4.27), vec2(2.72, 4.66)));
}

float SdH(vec2 p) {
    float d = SdSeg(p, vec2(0.65, 0.35), vec2(0.65, 8.65));
    d = min(d, SdRingArc(p, vec2(2.45, 5.15), 1.80, PI, TWO_PI));
    return min(d, SdSeg(p, vec2(4.25, 5.15), vec2(4.25, 8.65)));
}

float SdA(vec2 p) {
    float d = SdRingArc(p, vec2(2.15, 5.05), 1.65, -0.95 * PI, -0.05 * PI);
    d = min(d, SdSeg(p, vec2(3.80, 5.05), vec2(3.80, 8.65)));
    d = min(d, SdRingArc(p, vec2(2.05, 7.15), 1.55, 0.25 * PI, 1.65 * PI));
    d = min(d, SdSeg(p, vec2(2.15, 5.60), vec2(3.70, 5.60)));
    return min(d, SdSeg(p, vec2(2.05, 8.70), vec2(3.65, 8.00)));
}

float SdD(vec2 p) {
    float d = SdSeg(p, vec2(4.05, 0.35), vec2(4.05, 8.65));
    d = min(d, SdRingArc(p, vec2(2.25, 5.30), 1.80, PI, TWO_PI));
    d = min(d, SdRingArc(p, vec2(2.25, 6.85), 1.80, 0.0, PI));
    return min(d, SdSeg(p, vec2(0.45, 5.30), vec2(0.45, 6.85)));
}

float SdE(vec2 p) {
    float d = SdRingArc(p, vec2(2.25, 5.35), 1.80, PI, TWO_PI);
    d = min(d, SdRingArc(p, vec2(2.25, 6.80), 1.80, 0.20 * PI, PI));
    d = min(d, SdSeg(p, vec2(0.45, 5.35), vec2(0.45, 6.80)));
    d = min(d, SdSeg(p, vec2(0.45, 5.95), vec2(4.05, 5.95)));
    return min(d, SdSeg(p, vec2(4.05, 5.35), vec2(4.05, 5.95)));
}

float SdR(vec2 p) {
    float d = SdSeg(p, vec2(0.65, 3.45), vec2(0.65, 8.65));
    return min(d, SdRingArc(p, vec2(2.15, 5.05), 1.50, PI, 1.72 * PI));
}

float SdLowerS(vec2 p) {
    float d = SdRingArc(p, vec2(2.05, 4.72), 1.38, 0.52 * PI, 1.86 * PI);
    d = min(d, SdRingArc(p, vec2(2.05, 7.38), 1.42, -0.48 * PI, 0.86 * PI));
    return min(d, SdSeg(p, vec2(1.96, 6.10), vec2(2.14, 5.96)));
}

float TextSdf(vec2 p) {
    vec2 t = p - vec2(29.0, 8.5);
    float d = SdUpperS(t);
    d = min(d, SdH(t - vec2(7.1, 0.0)));
    d = min(d, SdA(t - vec2(13.5, 0.0)));
    d = min(d, SdD(t - vec2(19.7, 0.0)));
    d = min(d, SdE(t - vec2(26.2, 0.0)));
    d = min(d, SdR(t - vec2(32.5, 0.0)));
    return min(d, SdLowerS(t - vec2(36.6, 0.0)));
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
    vec2 sp = p - vec2(16.5, 13.0);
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

    // Smooth vector "Shaders" label
    float text_dist = TextSdf(p);
    const float stroke_r = 0.58;
    float text_a = (1.0 - smoothstep(stroke_r - aa * 0.5, stroke_r + aa * 0.5, text_dist)) * 0.92 * pill_alpha;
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
