layout(set = SCENE_SET, binding = 2) uniform sampler2DArray sunDepth;
layout(set = SCENE_SET, binding = 3) uniform sampler2DArray localDepth;

int cascadeIndex(float viewDepth) {
    int count = scene.renderOptions.x;
    if (count == 0 || viewDepth >= scene.cascadeEnds[count - 1]) return -1;
    for (int i = 0; i + 1 < count; ++i) {
        if (viewDepth < scene.cascadeEnds[i]) return i;
    }
    return count - 1;
}

vec4 shadowMargins(sampler2DArray map, vec3 at, float z, vec2 size, vec2 slope, out vec2 f) {
    vec2 texels = at.xy * size - 0.5;
    f = fract(texels);
    vec4 reference = z - dot(f, slope) + vec4(slope.y, slope.x + slope.y, slope.x, 0.0);
    // Address the center of the chosen quad so the sampler's subpixel rounding
    // cannot shift the gathered depths by one texel from the receiver plane.
    at.xy = (floor(texels) + 1.0) / size;
    return reference - textureGather(map, at);
}

float shadowBilinear(vec4 values, vec2 f) {
    return mix(mix(values.w, values.z, f.x), mix(values.x, values.y, f.x), f.y);
}

float shadowTap(sampler2DArray map, vec3 at, float z, vec2 size, vec2 slope, float transition) {
    vec2 f;
    vec4 margins = shadowMargins(map, at, z, size, slope, f);
    return 1.0 - shadowBilinear(smoothstep(0.0, transition, margins), f);
}

float shadowQuad(sampler2DArray map, vec3 at, float z, vec2 size, vec2 slope, float transition, float radius) {
    vec2 d = radius / size;
    vec2 shift = radius * slope;
    return 0.25 * (shadowTap(map, at + vec3(d, 0), z + shift.x + shift.y, size, slope, transition) +
                   shadowTap(map, at - vec3(d, 0), z - shift.x - shift.y, size, slope, transition) +
                   shadowTap(map, at + vec3(d.x, -d.y, 0), z + shift.x - shift.y, size, slope, transition) +
                   shadowTap(map, at + vec3(-d.x, d.y, 0), z - shift.x + shift.y, size, slope, transition));
}

vec2 receiverSlope(mat4 transform, vec3 ndc, vec3 normal, vec2 size) {
    vec3 w = vec3(transform[0].w, transform[1].w, transform[2].w);
    vec3 x = vec3(transform[0].x, transform[1].x, transform[2].x) - ndc.x * w;
    vec3 y = vec3(transform[0].y, transform[1].y, transform[2].y) - ndc.y * w;
    vec3 z = vec3(transform[0].z, transform[1].z, transform[2].z) - ndc.z * w;
    vec3 tangentX = cross(y, normal);
    vec3 tangentY = cross(normal, x);
    float determinant = dot(x, tangentX);
    // Suppress unbounded correction where the surface is parallel to the shadow ray.
    float limit = 0.04 * length(x) * length(y);
    float inverse = sign(determinant) / max(max(abs(determinant), limit), 0.000001);
    return (2.0 * inverse / size) * vec2(dot(z, tangentX), dot(z, tangentY));
}

const vec2 scoutDisk[6] = vec2[](
    vec2(-0.94, -0.12), vec2(0.94, 0.12), vec2(-0.35, -0.84),
    vec2(0.35, 0.84), vec2(0.61, -0.64), vec2(-0.61, 0.64));

vec2 blockerMoments(vec4 margins, vec2 f, float transition, float scale) {
    vec4 weight = smoothstep(0.0, transition, margins);
    vec4 gaps = max(margins, 0.0) / max(scale, 0.000001);
    // Convert each sample to the blocker-to-receiver separation before averaging.
    return vec2(shadowBilinear(weight, f), shadowBilinear(weight * gaps, f));
}

float softShadow(sampler2DArray map, vec3 at, float z, vec2 size, vec2 slope,
                 float transition, float gapScale, float emitterScale, bool detailed) {
    vec2 f;
    vec4 margins = shadowMargins(map, at, z, size, slope, f);
    vec2 center = blockerMoments(margins, f, transition, gapScale);
    if (emitterScale <= 0.0001) return 1.0 - center.x;

    // Search inside the same footprint that the subsequent filter can cover.
    float limit = detailed ? 8.0 : 3.4;
    float searchRadius = clamp(emitterScale, 2.0, limit);
    vec2 texel = 1.0 / size;
    int scouts = detailed ? 6 : 4;
    float weightSum = float(scouts) + 1.8;
    vec2 blockers = 1.8 * center;
    for (int i = 0; i < scouts; ++i) {
        vec2 offset = searchRadius * scoutDisk[i];
        margins = shadowMargins(map, at + vec3(offset * texel, 0), z + dot(offset, slope), size, slope, f);
        blockers += blockerMoments(margins, f, transition, gapScale);
    }
    // Homogeneous regions and small penumbrae can keep the center gather.
    if (blockers.x <= 0.001 || blockers.x >= weightSum - 0.001) return 1.0 - center.x;
    float coverage = blockers.x / weightSum;
    float separation = blockers.y / blockers.x;
    float radius = min(emitterScale * separation, limit);
    radius *= smoothstep(0.0, 0.025, min(coverage, 1.0 - coverage));
    if (radius <= 0.15) return 1.0 - center.x;
    float blend = smoothstep(0.15, 0.55, radius);
    if (!detailed) {
        float visibility = shadowQuad(map, at, z, size, slope, transition, 0.46 * radius);
        return mix(1.0 - center.x, visibility, blend);
    }

    // Expand a tent kernel continuously. Wide penumbrae get extra taps instead
    // of pulling a handful of widely spaced samples away from the shadow edge.
    float outer = 0.46 * smoothstep(2.0, 4.0, radius);
    int extent = outer > 0.0 ? 2 : 1;
    float spacing = radius * mix(0.66, 0.34, outer / 0.46);
    float visibility = 1.0 - center.x;
    for (int y = -extent; y <= extent; ++y) {
        float wy = abs(y) == 2 ? outer : (y == 0 ? 1.0 : 0.72);
        for (int x = -extent; x <= extent; ++x) {
            if (x == 0 && y == 0) continue;
            float wx = abs(x) == 2 ? outer : (x == 0 ? 1.0 : 0.72);
            vec2 offset = vec2(x, y) * spacing;
            visibility += wx * wy * shadowTap(map, at + vec3(offset * texel, 0),
                                              z + dot(offset, slope), size, slope, transition);
        }
    }
    float weight = 1.0 + 2.0 * (0.72 + outer);
    return mix(1.0 - center.x, visibility / (weight * weight), blend);
}

float lookupShadow(sampler2DArray map, int layer, mat4 clipFromWorld, vec3 p, vec3 n,
                   vec3 towardLight, bool directional, bool filtered, float sourceRadius) {
    float facing = clamp(dot(n, towardLight), 0.0, 1.0);
    float normalOffset = scene.shadowParameters.z * sqrt(1.0 - facing * facing);
    vec4 clip = clipFromWorld * vec4(p + n * normalOffset, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThanEqual(abs(ndc.xy), vec2(1.0))) || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    vec3 at = vec3(ndc.xy * 0.5 + 0.5, float(layer));
    vec2 size = vec2(textureSize(map, 0).xy);
    float scaleZ = length(vec3(clipFromWorld[0].z, clipFromWorld[1].z, clipFromWorld[2].z));
    float gapScale = directional ? scaleZ : max(scaleZ - ndc.z, 0.000001);
    float depthPerMeter = directional ? gapScale : gapScale / clip.w;
    // Express the receiver bias in world units so the contact gap survives projection changes.
    float biasMeters = scene.shadowParameters.y * (directional ? 45.0 : 24.0) * (1.5 - 0.5 * facing);
    float z = ndc.z - depthPerMeter * biasMeters;
    float transition = max(0.00000012, depthPerMeter * 0.003);
    if (!filtered) return shadowTap(map, at, z, size, vec2(0.0), transition);

    vec2 slope = receiverSlope(clipFromWorld, ndc, n, size);
    int filterMode = int(scene.shadowParameters.x);
    if (filterMode <= 1) {
        vec2 offset = 0.5 - fract(at.xy * size);
        return step(z + dot(offset, slope), textureLod(map, at, 0.0).r);
    }

    float scaleX = length(vec3(clipFromWorld[0].x, clipFromWorld[1].x, clipFromWorld[2].x));
    float texelsPerMeter = 0.5 * scaleX * size.x / clip.w;
    bool detailed = filterMode == 3;
    if (detailed || (filterMode == 4 && !directional)) {
        return softShadow(map, at, z, size, slope, transition, gapScale, sourceRadius * texelsPerMeter, detailed);
    }

    // Use a shared world-space footprint across directional cascade overlaps.
    float radius = directional ? min((0.012 + 1.5 * sourceRadius) * texelsPerMeter, 3.0) : 0.75;
    return shadowQuad(map, at, z, size, slope, transition, radius);
}

float sunVisibility(vec3 p, vec3 n, vec3 direction, float depth, bool filtered) {
    int layer = cascadeIndex(depth);
    if (layer < 0) return 1.0;
    float visibility = lookupShadow(sunDepth, layer, scene.shadowMatrices[layer], p, n, direction, true, filtered, scene.shadowParameters.w);
    float split = scene.cascadeEnds[layer];
    float blend = smoothstep(scene.cascadeBlendStarts[layer], split, depth);
    if (blend > 0.0) {
        float next = layer + 1 < scene.renderOptions.x
            ? lookupShadow(sunDepth, layer + 1, scene.shadowMatrices[layer + 1], p, n, direction, true, filtered, scene.shadowParameters.w)
            : 1.0;
        visibility = mix(visibility, next, blend);
    }
    return visibility;
}

float localVisibility(LocalLight light, vec3 p, vec3 n, vec3 direction, bool filtered) {
    int layer = int(light.probe.w) - 1;
    if (layer < 0) return 1.0;
    return lookupShadow(localDepth, layer, scene.shadowMatrices[4 + layer], p, n, direction, false, filtered, light.probe.y);
}
