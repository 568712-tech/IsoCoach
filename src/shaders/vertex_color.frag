
#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 worldPosition;
layout(location = 3) in vec2 fragUV;
layout(location = 4) in vec4 worldTangent;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 2) uniform sampler2D spotlightDepth;
layout(set = 1, binding = 0) uniform sampler2D baseMap;
layout(set = 1, binding = 1) uniform sampler2D normalMap;
layout(set = 1, binding = 2) uniform sampler2D metallicRoughnessMap;
layout(set = 1, binding = 3) uniform sampler2D occlusionMap;
layout(set = 1, binding = 4) uniform sampler2D emissiveMap;
layout(std140, set = 1, binding = 5) uniform MaterialUniforms {
    vec4 factors;
    vec4 emissive;
    uvec4 flags;
} material;

const float pi = 3.14159265;

float shadowVisibility(vec3 geometricNormal) {
    vec4 clip = scene.shadowViewProjection * vec4(worldPosition + 0.018 * geometricNormal, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    vec4 depths = textureGather(spotlightDepth, ndc.xy * 0.5 + 0.5);
    return dot(step(vec4(ndc.z), depths), vec4(0.25));
}

vec3 outputColor(vec3 linearColor) {
    if (scene.renderOptions.z == 0) return linearColor;
    vec3 color = clamp(linearColor, 0.0, 1.0);
    return mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, 12.92 * color,
               lessThanEqual(color, vec3(0.0031308)));
}

vec3 brdf(vec3 color, vec3 n, vec3 v, vec3 l, float metal, float rough) {
    float NoL = max(dot(n, l), 0.0);
    float NoV = max(dot(n, v), 0.001);
    vec3 halfVector = v + l;
    vec3 h = halfVector * inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float NoH = max(dot(n, h), 0.0);
    float VoH = max(dot(v, h), 0.0);
    float a2 = pow(rough, 4.0);
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    float distribution = a2 / (pi * d * d);
    float k = pow(rough + 1.0, 2.0) / 8.0;
    float geometry = NoV / mix(NoV, 1.0, k) * NoL / mix(NoL, 1.0, k);
    vec3 f0 = mix(vec3(0.04), color, metal);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - VoH, 5.0);
    vec3 diffuse = (1.0 - fresnel) * (1.0 - metal) * color / pi;
    vec3 specular = distribution * geometry * fresnel / max(4.0 * NoV * NoL, 0.0001);
    return (diffuse + specular) * NoL;
}

vec3 localContribution(int index, vec3 color, vec3 normal, vec3 geometricNormal, vec3 viewDirection,
                       bool pbr, float metal, float rough) {
    LocalLight light = scene.localLights[index];
    vec3 toLight = light.positionAndRange.xyz - worldPosition;
    float distanceSquared = dot(toLight, toLight);
    float range = light.positionAndRange.w;
    if (distanceSquared >= range * range) {
        return vec3(0.0);
    }
    vec3 lightDirection = toLight * inversesqrt(max(distanceSquared, 0.00001));
    float diffuse = max(dot(normal, lightDirection), 0.0);
    if (diffuse == 0.0) {
        return vec3(0.0);
    }

    float edge = 1.0 - distanceSquared / (range * range);
    float attenuation = edge * edge / (1.0 + 0.22 * distanceSquared);
    float outer = light.colorAndOuterCone.w;
    if (outer > -1.0) {
        float angle = dot(-lightDirection, light.directionAndInnerCone.xyz);
        attenuation *= smoothstep(outer, light.directionAndInnerCone.w, angle);
    }
    if (index == scene.renderOptions.x && attenuation > 0.0) {
        attenuation *= shadowVisibility(geometricNormal);
    }
    if (pbr) {
        return pi * light.colorAndOuterCone.rgb * attenuation *
               brdf(color, normal, viewDirection, lightDirection, metal, rough);
    }
    vec3 halfVector = lightDirection + viewDirection;
    halfVector *= inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float specular = 0.12 * diffuse * pow(max(dot(normal, halfVector), 0.0), 32.0);
    return light.colorAndOuterCone.rgb * attenuation * (color * diffuse + specular);
}

void main() {
    vec3 base = fragColor;
    if (material.flags.y != 0u) base *= texture(baseMap, fragUV).rgb;
    bool pbr = material.flags.x == 2u;
    vec3 color = base;
    vec3 toEye = scene.eyeAndFogDensity.xyz - worldPosition;
    float eyeDistanceSquared = dot(toEye, toEye);
    float normalLengthSquared = dot(worldNormal, worldNormal);
    vec3 normal = vec3(0.0);
    vec3 geometricNormal = normal;
    float rough = 1.0;
    if (normalLengthSquared > 0.0) {
        normal = worldNormal * inversesqrt(normalLengthSquared);
        geometricNormal = normal;
        vec3 viewDirection = toEye * inversesqrt(max(eyeDistanceSquared, 0.00001));
        float metal = 0.0;
        if (pbr) {
            vec3 tangent = worldTangent.xyz - dot(worldTangent.xyz, normal) * normal;
            if (material.flags.z != 0u && dot(tangent, tangent) > 0.00001) {
                tangent = normalize(tangent);
                vec3 bitangent = cross(normal, tangent) * sign(worldTangent.w);
                vec3 bump = texture(normalMap, fragUV).xyz * 2.0 - 1.0;
                bump.xy *= material.factors.z;
                normal = normalize(mat3(tangent, bitangent, normal) * bump);
            }
            vec2 mr = material.factors.xy;
            if ((material.flags.w & 1u) != 0u) {
                mr *= texture(metallicRoughnessMap, fragUV).bg;
            }
            metal = mr.x;
            rough = clamp(mr.y, 0.07, 1.0);
            float ao = 1.0;
            if ((material.flags.w & 2u) != 0u) {
                ao = mix(1.0, texture(occlusionMap, fragUV).r, material.factors.w);
            }
            color = base * scene.directionAndAmbient.w * ao * mix(1.0, 0.55, metal);
            float intensity = length(scene.directionAndAmbient.xyz);
            if (intensity > 0.0) {
                vec3 direction = scene.directionAndAmbient.xyz / intensity;
                color += pi * intensity * scene.directionalColor.rgb *
                         brdf(base, normal, viewDirection, direction, metal, rough);
            }
        } else {
            float diffuse = max(dot(normal, scene.directionAndAmbient.xyz), 0.0);
            color *= scene.directionAndAmbient.w + diffuse * scene.directionalColor.rgb;
        }
        if (scene.renderOptions.y == 0) {
            for (int i = 0; i < int(scene.fogColorAndLightCount.w); ++i) {
                color += localContribution(i, base, normal, geometricNormal, viewDirection,
                                           pbr, metal, rough);
            }
        }
    }
    if (pbr) {
        vec3 emissive = material.emissive.rgb;
        if ((material.flags.w & 4u) != 0u) emissive *= texture(emissiveMap, fragUV).rgb;
        color += emissive;
        // Roll highlights into SDR while preserving hue and lower lighting levels.
        float peak = max(color.r, max(color.g, color.b));
        if (peak > 0.65) {
            float shoulder = peak - 0.65;
            color *= (0.65 + 0.35 * shoulder / (0.35 + shoulder)) / peak;
        }
    }
    float density = scene.eyeAndFogDensity.w;
    float visibility = exp(-density * density * eyeDistanceSquared);
    vec3 result = mix(scene.fogColorAndLightCount.rgb, color, visibility);
    switch (scene.renderOptions.y) {
        case 1: result = 0.5 + 0.5 * normal; break;
        case 2: result = vec3(rough); break;
        case 3: result = vec3(1.0 - clamp(1.0 / (20.0 * gl_FragCoord.w), 0.0, 1.0)); break;
        case 4: result = vec3(scene.renderOptions.x >= 0 ? shadowVisibility(geometricNormal) : 1.0); break;
    }
    outColor = vec4(outputColor(result), 1.0);
}
