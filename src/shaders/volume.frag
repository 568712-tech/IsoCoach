#version 450
#extension GL_GOOGLE_include_directive : require

#define SCENE_SET 1
#include "scene_uniforms.glsl"
#include "lighting.glsl"
#include "shadows.glsl"
#include "screen_space.glsl"
#include "fog.glsl"

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 1) uniform sampler2D sceneDepth;

float phase(float cosine, float g) {
    float denominator = max(1.0 + g * g - 2.0 * g * cosine, 0.0225);
    return (1.0 - g * g) * inversesqrt(denominator) / denominator;
}

void main() {
    vec3 eye = scene.eyeAndFogDensity.xyz;
    vec3 toSurface = viewPosition(uv, textureLod(sceneDepth, uv, 0.0).r);
    float surfaceDistance = length(toSurface);
    float distance = min(surfaceDistance, scene.fogParameters.w);
    vec3 ray = cameraBasis() * (toSurface / surfaceDistance);
    float depthScale = -toSurface.z / surfaceDistance;
    float g = scene.fogParameters.y;
    float sunIntensity = scene.directionalColor.w;
    bool sunScatters = sunIntensity > 0.0 && scene.sunParameters.y > 0.0;
    vec3 sunDirection = scene.directionAndAmbient.xyz;
    vec3 sunlight = scene.directionalColor.rgb * scene.fogSunTint.rgb *
        (sunIntensity * scene.sunParameters.y * 0.42 * phase(dot(sunDirection, ray), g));

    // Reject light ranges that cannot intersect this ray segment before marching.
    uint lightMask = scene.lightMasks.w;
    for (uint mask = lightMask; mask != 0u; mask &= mask - 1u) {
        int index = findLSB(mask);
        LocalLight light = scene.localLights[index];
        vec3 toLight = light.positionAndRangeSquared.xyz - eye;
        vec3 across = toLight - ray * clamp(dot(ray, toLight), 0.0, distance);
        float reach = sqrt(light.positionAndRangeSquared.w) + light.axisAndHalfLength.w;
        if (dot(across, across) >= reach * reach) lightMask &= ~(1u << index);
    }
    if (!sunScatters && lightMask == 0u) {
        outColor = vec4(0.0, 0.0, 0.0, distance * depthScale);
        return;
    }

    int steps = int(post.screenEffects.w);
    vec3 scattering = vec3(0.0);
    float transmission = 1.0, previous = 0.0;
    for (int i = 1; i <= steps; ++i) {
        float fraction = float(i) / float(steps);
        float end = distance * fraction * mix(0.45, 1.0, fraction);
        float middle = (previous + end) * 0.5;
        vec3 p = eye + ray * middle;
        float stepFog = 1.0 - exp(-fogDensity(p.y) * (end - previous));
        vec3 lightAtPoint = vec3(0.0);
        if (sunScatters) {
            lightAtPoint += sunlight * sunVisibility(p, vec3(0.0), sunDirection, middle * depthScale, false);
        }
        for (uint mask = lightMask; mask != 0u; mask &= mask - 1u) {
            LocalLight light = scene.localLights[findLSB(mask)];
            vec3 delta = towardSource(light, p);
            float d2 = dot(delta, delta);
            vec3 l = delta * inversesqrt(max(d2, 0.00001));
            float amount = localAttenuation(light, l, d2);
            if (amount > 0.0) {
                lightAtPoint += light.colorAndOuterCone.rgb * (amount * light.probe.z *
                    0.32 * phase(dot(l, ray), g) * localVisibility(light, p, vec3(0.0), l, false));
            }
        }
        scattering += transmission * stepFog * lightAtPoint;
        transmission *= 1.0 - stepFog;
        if (transmission < 0.01) break;
        previous = end;
    }
    // Store the mean lighting along the ray and its endpoint. The composite
    // can then filter lighting separately from full-resolution extinction.
    outColor = vec4(scattering / max(1.0 - transmission, 0.0001), distance * depthScale);
}
