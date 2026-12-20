#version 450

#extension GL_GOOGLE_include_directive : require

#define SCENE_SET 1
#include "scene_uniforms.glsl"
#include "screen_space.glsl"
#include "fog.glsl"

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D sceneColor;
layout(set = 0, binding = 1) uniform sampler2D sceneDepth;
layout(set = 0, binding = 2) uniform sampler2D bloomImage;
layout(set = 0, binding = 3) uniform sampler2D volumeImage;
layout(set = 0, binding = 4) uniform sampler2D exposureImage;

const vec3 luma = vec3(0.2126, 0.7152, 0.0722);

float occlusionTap(vec2 at, vec2 mapSize, vec2 halfTexel, vec3 receiver, vec3 normal, float radiusSquared) {
    at = clamp(at, halfTexel, 1.0 - halfTexel);
    vec4 depth = textureGather(sceneDepth, at);
    vec4 z = post.projection.w / (depth + post.projection.z);
    vec2 f = fract(at * mapSize - 0.5);
    vec2 ray = (2.0 * (at - f / mapSize) - 1.0) * post.projection.xy;
    vec2 stepRay = 2.0 * post.projection.xy / mapSize;
    vec4 x = (ray.x + stepRay.x * vec4(0, 1, 1, 0)) * z - receiver.x;
    vec4 y = (ray.y + stepRay.y * vec4(1, 1, 0, 0)) * z - receiver.y;
    vec4 dz = -z - receiver.z;
    vec4 aboveSurface = normal.x * x + normal.y * y + normal.z * dz - 0.009;
    if (all(lessThanEqual(aboveSurface, vec4(0.0)))) return 0.0;
    vec4 distanceSquared = x*x + y*y + dz*dz;
    vec4 amount = max(aboveSurface, 0.0) * inversesqrt(max(distanceSquared, 0.000144));
    amount *= 1.0 - smoothstep(0.008 * radiusSquared, radiusSquared, distanceSquared);
    // Blend visibility across texels after testing their depths to preserve thin gaps and silhouettes.
    return mix(mix(amount.w, amount.z, f.x), mix(amount.x, amount.y, f.x), f.y);
}

vec3 depthNormal(vec3 p, vec2 texel) {
    // Two adjacent gathers cover the center pixel and its four axial neighbors.
    vec2 corner = floor(gl_FragCoord.xy) * texel;
    vec4 upperLeft = textureGather(sceneDepth, corner);
    vec4 lowerRight = textureGather(sceneDepth, corner + texel);
    vec3 left = p - viewPosition(uv - vec2(texel.x, 0), upperLeft.x);
    vec3 right = viewPosition(uv + vec2(texel.x, 0), lowerRight.z) - p;
    vec3 top = p - viewPosition(uv - vec2(0, texel.y), upperLeft.z);
    vec3 bottom = viewPosition(uv + vec2(0, texel.y), lowerRight.x) - p;
    // Select the nearer derivatives at a depth discontinuity.
    vec3 n = cross(abs(top.z) < abs(bottom.z) ? top : bottom,
                   abs(left.z) < abs(right.z) ? left : right);
    return n * inversesqrt(max(dot(n, n), 1e-14));
}

float ssao(vec3 p, vec3 normal, vec2 mapSize, vec2 footprint, float radius) {
    const vec2 offsets[16] = vec2[](
        vec2(0.16, 0.00), vec2(-0.16, 0.00), vec2(0.28, 0.49), vec2(-0.28, -0.49),
        vec2(-0.08, 0.14), vec2(0.08, -0.14), vec2(0.56, 0.32), vec2(-0.56, -0.32),
        vec2(0.00, 0.64), vec2(0.00, -0.64), vec2(-0.56, 0.32), vec2(0.56, -0.32),
        vec2(0.90, 0.00), vec2(-0.90, 0.00), vec2(-0.41, 0.71), vec2(0.41, -0.71));
    int tapCount = min(4 * post.modes.y, 16);
    float occlusion = 0.0;
    for (int i = 0; i < tapCount; ++i) {
        occlusion += occlusionTap(uv + offsets[i] * footprint, mapSize, 0.5 / mapSize, p, normal, radius * radius);
    }
    return min(occlusion * 3.25 / float(tapCount), 0.85);
}

float integratedArc(float horizon, float normalAngle) {
    return 0.25 * (cos(normalAngle) - cos(2.0 * horizon - normalAngle) + 2.0 * horizon * sin(normalAngle));
}

float gtao(vec3 p, vec3 normal, vec2 footprint, float radius, vec2 mapSize) {
    const float pi = 3.14159265;
    vec3 v = normalize(-p);
    float visible = 0.0, unoccluded = 0.0;
    int slices = post.modes.y + 1;
    int steps = min(post.modes.y + 1, 4);
    for (int slice = 0; slice < slices; ++slice) {
        float angle = pi * (float(slice) + 0.25) / float(slices);
        vec2 axis = vec2(cos(angle), sin(angle));
        vec2 offset = footprint * axis;
        vec3 tangent = vec3(offset * post.projection.xy, 0.0);
        tangent = normalize(tangent - dot(tangent, v) * v);
        float projected = length(vec2(dot(normal, v), dot(normal, tangent)));
        for (int side = -1; side <= 1; side += 2) {
            float signSide = float(side);
            float normalAngle = atan(dot(normal, tangent) * signSide, max(0.0001, dot(normal, v)));
            float maxCosine = -1.0;
            for (int stepIndex = 1; stepIndex <= steps; ++stepIndex) {
                float t = float(stepIndex) / float(steps);
                vec2 at = uv + signSide * offset * (t * mix(0.5, 1.0, t));
                ivec2 pixel = ivec2(floor(at * mapSize));
                if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, ivec2(mapSize)))) break;
                float depth = texelFetch(sceneDepth, pixel, 0).r;
                vec3 delta = viewPosition((vec2(pixel) + 0.5) / mapSize, depth) - p;
                float d = length(delta);
                float elevation = clamp((dot(v, delta) - 0.006) / max(d, 0.001), -1.0, 1.0);
                float confidence = smoothstep(0.006, 0.026, dot(normal, delta)) *
                                   (1.0 - smoothstep(radius * 0.22, radius, d));
                maxCosine = max(maxCosine, mix(-1.0, elevation, confidence));
            }
            float start = max(0.0, normalAngle - 0.5 * pi);
            float end = min(pi, normalAngle + 0.5 * pi);
            float horizon = clamp(acos(maxCosine), start, end);
            float base = integratedArc(start, normalAngle);
            visible += projected * (integratedArc(horizon, normalAngle) - base);
            unoccluded += projected * (integratedArc(end, normalAngle) - base);
        }
    }
    return clamp(1.0 - visible / max(unoccluded, 0.0001), 0.0, 0.9);
}

float screenOcclusion(vec3 p, vec3 normal, vec2 mapSize) {
    if (dot(normal, normal) < 0.5) return 0.0;
    float radius = post.screenEffects.x;
    vec2 footprint = 0.5 * radius / max(-p.z, 0.05) / abs(post.projection.xy);
    footprint = clamp(footprint, 2.0 / mapSize, 70.0 / mapSize);
    float amount = post.modes.x == 2 ? gtao(p, normal, footprint, radius, mapSize) :
                                      ssao(p, normal, mapSize, footprint, radius);
    return amount * (1.0 - smoothstep(16.0, 29.0, -p.z));
}

vec3 filterVolume(float depth) {
    ivec2 size = textureSize(volumeImage, 0);
    vec4 sampleDepth = textureGather(volumeImage, uv, 3);
    vec4 difference = abs(sampleDepth - depth);
    // A tolerance proportional to depth allows for the slope of a continuous wall.
    float tolerance = 0.07 + 0.028 * depth;
    if (all(lessThanEqual(difference, vec4(0.55 * tolerance)))) return textureLod(volumeImage, uv, 0.0).rgb;

    vec2 at = uv * vec2(size) - 0.5;
    vec2 f = fract(at);
    vec4 weights = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    vec4 fit = 1.0 - smoothstep(0.55 * tolerance, 2.0 * tolerance, difference);
    weights *= fit;
    const ivec2 offsets[4] = ivec2[](ivec2(0, 1), ivec2(1, 1), ivec2(1, 0), ivec2(0, 0));
    ivec2 base = ivec2(floor(at));
    vec3 lighting = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (weights[i] > 0.0001) {
            lighting += weights[i] * texelFetch(volumeImage, clamp(base + offsets[i], ivec2(0), size - 1), 0).rgb;
        }
    }
    float total = dot(weights, vec4(1.0));
    if (total >= 0.15) return lighting / total;

    // A thin receiver can fall between all four rays. Borrow the closest ray
    // conservatively so a missing sample cannot punch a dark hole in the fog.
    int nearest = 0;
    for (int i = 1; i < 4; ++i) {
        if (difference[i] < difference[nearest]) nearest = i;
    }
    float ratio = min(depth, sampleDepth[nearest]) / max(max(depth, sampleDepth[nearest]), 0.001);
    vec3 estimate = texelFetch(volumeImage, clamp(base + offsets[nearest], ivec2(0), size - 1), 0).rgb *
                    smoothstep(0.35, 0.95, ratio);
    return mix(estimate, lighting / max(total, 0.001), smoothstep(0.0, 0.15, total));
}

vec4 fogAtPixel(vec3 p) {
    float distance = length(p);
    float capped = min(distance, scene.fogParameters.w);
    float start = scene.eyeAndFogDensity.y;
    float depthScale = capped / max(distance, 0.0001);
    float end = start + dot(vec3(scene.viewRows[0].y, scene.viewRows[1].y, scene.viewRows[2].y), p) * depthScale;
    float transmission = fogTransmission(start, end, capped);
    vec3 light = scene.fogColor.rgb;
    if (post.screenEffects.w > 0.0) light += filterVolume(-p.z * depthScale);
    return vec4(light * (1.0 - transmission), transmission);
}

vec3 filmicColor(vec3 color) {
    float luminance = dot(color, luma);
    float mapped = luminance * (luminance + 0.45) / (luminance * (luminance + 0.80) + 0.60);
    mapped *= 1.0 - post.shadowTint.w * (1.0 - smoothstep(0.02, 0.30, mapped));
    float shoulder = max(mapped - 0.52, 0.0);
    mapped -= post.highlightTint.w * shoulder * shoulder / (0.16 + shoulder);
    color *= mapped / max(luminance, 0.00001);
    float midtone = smoothstep(0.07, 0.72, mapped);
    color *= mix(post.shadowTint.rgb, post.highlightTint.rgb, midtone);
    float gray = dot(color, luma);
    float highlightDesaturation = 0.21 * post.highlightTint.w * smoothstep(0.48, 0.90, mapped);
    color = mix(vec3(gray), color, post.effects.w * (1.0 - highlightDesaturation));
    // Compress saturated peaks into the display gamut while retaining chromatic detail.
    float peak = max(color.r, max(color.g, color.b));
    return mix(vec3(gray), color, clamp((1.0 - gray) / max(peak - gray, 0.0001), 0.0, 1.0));
}

void main() {
    vec4 hdr = texture(sceneColor, uv);
    vec3 color = hdr.rgb;
    int view = post.options.z;
    bool shaded = view == 0;
    bool ao = post.modes.x > 0 && post.modes.y > 0 && post.effects.y > 0.0;
    bool applyAO = ao && (view == 5 || view == 7 || (shaded && hdr.a > 0.001));
    bool applyFog = post.options.w != 0;
    float transmission = 1.0;
    if (view == 5) color = vec3(1.0);
    if (view == 10) color = vec3(0.0);
    if (applyFog || applyAO) {
        float depth = textureLod(sceneDepth, uv, 0.0).r;
        vec3 p = viewPosition(uv, depth);
        if (depth < 1.0 && applyAO && -p.z < 29.0) {
            vec2 mapSize = vec2(textureSize(sceneDepth, 0));
            vec3 normal = depthNormal(p, 1.0 / mapSize);
            float indirectWeight = clamp((hdr.a - 0.02) / 0.98, 0.0, 1.0);
            float amount = screenOcclusion(p, normal, mapSize);
            float directWeight = mix(post.screenEffects.y, 1.0, indirectWeight);
            if (view == 5) color = vec3(1.0 - post.effects.y * amount);
            else color *= 1.0 - post.effects.y * (view == 7 ? 1.0 : directWeight) * amount;
        }
        if (applyFog) {
            vec4 fog = fogAtPixel(p);
            color = view == 10 ? fog.rgb * 3.0 : color * fog.a + fog.rgb;
            transmission = fog.a;
        }
    }
    if (shaded) {
        float exposure = post.effects.x;
        if (post.modes.z != 0) exposure *= exp2(-texelFetch(exposureImage, ivec2(0), 0).r);
        color = max(color, 0.0) * exposure;
        if (post.effects.z > 0.0) color += post.effects.z * transmission * texture(bloomImage, uv).rgb;
        int mapper = post.modes.w;
        if (mapper == 2 || (mapper == 0 && post.options.x != 0)) color = filmicColor(color);
        if (mapper == 3) color /= 1.0 + color;
    }
    color = clamp(color, 0.0, 1.0);
    if (post.options.y != 0) {
        color = mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, 12.92 * color,
                    lessThanEqual(color, vec3(0.0031308)));
    }
    outColor = vec4(color, 1.0);
}
