
#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"

layout(early_fragment_tests) in;

layout(location = 0) in vec3 fragColor;
layout(location = 1) centroid in vec3 worldNormal;
layout(location = 2) centroid in vec3 worldPosition;
layout(location = 3) centroid in vec2 fragUV;
layout(location = 4) centroid in vec4 worldTangent;
layout(location = 5) flat in uint directLightMask;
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

float shadowTap(vec2 uv, float z, vec2 mapSize) {
    vec4 compared = step(vec4(z), textureGather(spotlightDepth, uv));
    vec2 f = fract(uv * mapSize - 0.5);
    return mix(mix(compared.w, compared.z, f.x), mix(compared.x, compared.y, f.x), f.y);
}

float shadowVisibility(vec3 geometricNormal, vec3 toLight) {
    vec4 clip = scene.shadowViewProjection * vec4(worldPosition, 1.0);
    if (clip.w <= 0.0) return 1.0;
    float grazing = 1.0 - clamp(dot(geometricNormal, toLight), 0.0, 1.0);
    clip = scene.shadowViewProjection *
        vec4(worldPosition + clamp((0.0005 + 0.0014 * grazing) * clip.w, 0.0015, 0.021) * geometricNormal, 1.0);
    vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    vec2 size = vec2(textureSize(spotlightDepth, 0));
    vec2 offset = vec2(0.68) / size;
    return 0.25 * (shadowTap(uv + offset, ndc.z, size) + shadowTap(uv - offset, ndc.z, size) +
                   shadowTap(uv + vec2(offset.x, -offset.y), ndc.z, size) +
                   shadowTap(uv + vec2(-offset.x, offset.y), ndc.z, size));
}

float pow5(float x) {
    float x2 = x * x;
    return x2 * x2 * x;
}

struct Surface {
    vec3 normal;
    vec3 view;
    vec3 reflected;
    vec3 f0;
    vec3 diffuseColor;
    float NoV;
    float rough;
    float roughSquared;
    float geometryK;
    float geometryV;
};

vec3 directBrdf(Surface surface, vec3 specularLight, float NoL, float roughSquared, float k, float geometryV) {
    vec3 halfVector = surface.view + specularLight;
    vec3 h = halfVector * inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float NoH = max(dot(surface.normal, h), 0.0);
    float VoH = max(dot(surface.view, h), 0.0);
    float a2 = roughSquared * roughSquared;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    vec3 fresnel = surface.f0 + (1.0 - surface.f0) * pow5(1.0 - VoH);
    // Cancel the light normalization and retain the denominator clamp at grazing angles.
    float grazingWeight = min(40000.0 * surface.NoV * NoL, 1.0);
    float specular = a2 * geometryV * grazingWeight / (d * d * mix(NoL, 1.0, k));
    return ((1.0 - fresnel) * surface.diffuseColor + specular * fresnel) * NoL;
}

vec3 ambientLight(Surface surface, vec3 geometricNormal, float viewCosine, float ao) {
    float rough = surface.rough;
    float roughSquared = surface.roughSquared;
    vec3 reflected = surface.reflected;
    vec3 irradiance, environment;
    if (scene.renderOptions.w != 0) {
        vec3 low = scene.probeMinimum.xyz;
        vec3 high = scene.probeMaximum.xyz;
        vec3 origin = clamp(worldPosition, low + 0.001, high - 0.001);
        vec3 wall = scene.probeWalls.rgb;
        vec3 floor = scene.probeFloor.rgb;
        vec3 ceiling = scene.probeCeiling.rgb;
        float height = (origin.y - low.y) / (high.y - low.y);
        vec3 bent = mix(geometricNormal, surface.normal, 0.25);
        float up = 0.5 + 0.5 * bent.y;
        irradiance = wall * (0.22 + 0.36 * (1.0 - abs(bent.y))) +
                     ceiling * up * up * (0.80 + 0.36 * height) +
                     floor * (1.0 - up) * (1.0 - up) * (1.10 - 0.38 * height);

        // Intersect the local room proxy so the reflection moves across nearby surfaces with the camera.
        vec3 distanceToFace = mix(origin - low, high - origin, greaterThanEqual(reflected, vec3(0.0)));
        vec3 faceT = distanceToFace / max(abs(reflected), 0.0001);
        float wallT = min(faceT.x, faceT.z);
        float width = 0.09 + roughSquared * 0.6;
        float horizontalFace = smoothstep(-width, width, (wallT - faceT.y) / max(wallT + faceT.y, 0.001));
        vec3 horizontalColor = mix(floor, ceiling, smoothstep(-0.15, 0.15, reflected.y));
        environment = mix(wall, horizontalColor, horizontalFace);
        environment *= 0.88 + 0.24 * height;
        irradiance *= 0.58;
        for (uint mask = scene.lightMasks.x; mask != 0; mask &= mask - 1u) {
            LocalLight light = scene.localLights[findLSB(mask)];
            // Broad spill around each fixture, including surfaces above its direct cone.
            vec3 toFixture = light.positionAndRangeSquared.xyz - origin;
            float halfLength = light.axisAndHalfLength.w;
            if (halfLength > 0.0) {
                vec3 axis = light.axisAndHalfLength.xyz * light.probe.y;
                float along = clamp(dot(toFixture, axis), -halfLength, halfLength);
                toFixture -= along * axis;
            }
            float facing = clamp(dot(bent, toFixture) * inversesqrt(dot(toFixture, toFixture) + 0.12), 0.0, 1.0);
            vec3 spread = toFixture * vec3(0.68, 0.46, 0.92);
            float falloff = 1.0 / (1.0 + dot(spread, spread));
            irradiance += light.colorAndOuterCone.rgb * (light.probe.x * falloff * (0.28 + 0.72 * facing));
        }
        uint reflectionMask = scene.lightMasks.y;
        if (horizontalFace > 0.0 && reflected.y > 0.0 && reflectionMask != 0u) {
            // Only upward rays with a ceiling blend contribute fixture reflections.
            vec3 hit = origin + min(wallT, faceT.y) * reflected;
            float spread = 0.40 + roughSquared * 1.8;
            float inverseSpreadSquared = 1.0 / (spread * spread);
            float strength = (0.38 * horizontalFace * smoothstep(0.0, 0.24, reflected.y)) /
                             (1.0 + roughSquared * 3.0);
            for (; reflectionMask != 0u; reflectionMask &= reflectionMask - 1u) {
                LocalLight light = scene.localLights[findLSB(reflectionMask)];
                vec3 axis = light.axisAndHalfLength.xyz * light.probe.y;
                float halfLength = light.axisAndHalfLength.w;
                vec3 fromFixture = hit - light.positionAndRangeSquared.xyz;
                float along = clamp(dot(fromFixture, axis), -halfLength, halfLength);
                vec3 across = fromFixture - along * axis;
                environment += light.colorAndOuterCone.rgb * strength * exp(-dot(across, across) * inverseSpreadSquared);
            }
        }
        environment = mix(environment, irradiance, roughSquared * 0.65);
    } else {
        float sky = 0.5 + 0.5 * geometricNormal.y;
        irradiance = mix(vec3(0.38, 0.34, 0.31), vec3(0.84, 0.94, 1.04), sky);
        environment = mix(vec3(0.24, 0.23, 0.22), vec3(0.85, 0.96, 1.10),
                          smoothstep(-0.22 - rough * 0.4, 0.52 + rough * 0.4, reflected.y));
    }
    float NoV = max(viewCosine, 0.0);
    vec3 f0 = surface.f0;
    vec3 fresnel = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow5(1.0 - NoV);
    float specularOcclusion = mix(ao, 1.0, (1.0 - rough) * NoV);
    return scene.directionAndAmbient.w *
           (ao * irradiance * surface.diffuseColor * (1.0 - fresnel) +
            specularOcclusion * environment * fresnel);
}

vec3 localContribution(int index, vec3 color, Surface surface, vec3 geometricNormal, bool pbr) {
    LocalLight light = scene.localLights[index];
    vec3 toLight = light.positionAndRangeSquared.xyz - worldPosition;
    float distanceSquared = dot(toLight, toLight);
    float rangeSquared = light.positionAndRangeSquared.w;
    float facing = dot(surface.normal, toLight);
    if (distanceSquared >= rangeSquared || facing <= 0.0) {
        return vec3(0.0);
    }
    float inverseDistance = inversesqrt(max(distanceSquared, 0.00001));
    vec3 lightDirection = toLight * inverseDistance;
    float edge = 1.0 - distanceSquared / rangeSquared;
    float attenuation = edge * edge / (1.0 + 0.22 * distanceSquared);
    float outer = light.colorAndOuterCone.w;
    if (outer > -1.0) {
        float angle = dot(-lightDirection, light.directionAndInnerCone.xyz);
        if (angle <= outer) return vec3(0.0);
        attenuation *= smoothstep(outer, light.directionAndInnerCone.w, angle);
    }
    if (index == scene.renderOptions.x) {
        attenuation *= shadowVisibility(geometricNormal, lightDirection);
        if (attenuation == 0.0) return vec3(0.0);
    }
    float NoL = facing * inverseDistance;
    if (pbr) {
        vec3 specularLight = lightDirection;
        float roughSquared = surface.roughSquared;
        float k = surface.geometryK;
        float geometryV = surface.geometryV;
        if (light.axisAndHalfLength.w > 0.0) {
            // Use the nearest point on the tube to the reflection ray for the specular lobe.
            vec3 axis = light.axisAndHalfLength.xyz;
            float halfLength = light.axisAndHalfLength.w;
            float along = dot(axis, surface.reflected);
            float offset = (dot(toLight, surface.reflected) * along - dot(toLight, axis)) /
                           max(1.0 - along * along, 0.001);
            vec3 toSource = toLight + axis * clamp(offset, -halfLength, halfLength);
            specularLight = toSource * inversesqrt(max(dot(toSource, toSource), 0.00001));
            // Spread the peak across the projected length of the fixture.
            float angularWidth = halfLength * min(inverseDistance, 10.0);
            roughSquared = min(1.0, roughSquared + 0.16 * angularWidth);
            float roughPlusOne = sqrt(roughSquared) + 1.0;
            k = roughPlusOne * roughPlusOne * 0.125;
            geometryV = 0.25 / mix(surface.NoV, 1.0, k);
        }
        return light.colorAndOuterCone.rgb * attenuation *
               directBrdf(surface, specularLight, NoL, roughSquared, k, geometryV);
    }
    vec3 halfVector = lightDirection + surface.view;
    halfVector *= inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float specular = 0.12 * NoL * pow(max(dot(surface.normal, halfVector), 0.0), 32.0);
    return light.colorAndOuterCone.rgb * attenuation * (color * NoL + specular);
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
    vec3 indirect = vec3(0.0);
    if (normalLengthSquared > 0.0) {
        normal = worldNormal * inversesqrt(normalLengthSquared);
        geometricNormal = normal;
        vec3 viewDirection = toEye * inversesqrt(max(eyeDistanceSquared, 0.00001));
        Surface surface = Surface(normal, viewDirection, vec3(0.0), vec3(0.0), vec3(0.0),
                                  0.0, 1.0, 1.0, 0.0, 0.0);
        if (pbr) {
            float mipVariance = 0.0;
            vec3 tangent = worldTangent.xyz - dot(worldTangent.xyz, normal) * normal;
            if (material.flags.z != 0u && dot(tangent, tangent) > 0.00001) {
                tangent = normalize(tangent);
                vec3 bitangent = cross(normal, tangent) * sign(worldTangent.w);
                vec3 bump = texture(normalMap, fragUV).xyz * 2.0 - 1.0;
                mipVariance = 0.36 * max(1.0 - length(bump), 0.0) * min(abs(material.factors.z), 1.0);
                bump.xy *= material.factors.z;
                vec3 mapped = mat3(tangent, bitangent, normal) * bump;
                float mappedLength = dot(mapped, mapped);
                if (mappedLength > 0.0001) normal = mapped * inversesqrt(mappedLength);
            }
            vec2 mr = material.factors.xy;
            vec3 packedSurface = vec3(1.0);
            if ((material.flags.w & 1u) != 0u) {
                packedSurface = texture(metallicRoughnessMap, fragUV).rgb;
                mr *= packedSurface.bg;
            }
            // Filter the specular response of small silhouettes and high-frequency normal detail.
            vec3 dx = dFdx(normal), dy = dFdy(normal);
            float normalVariance = min(0.13, 0.32 * (dot(dx, dx) + dot(dy, dy)));
            rough = sqrt(clamp(mr.y * mr.y + max(mipVariance, normalVariance), 0.01, 1.0));
            float ao = 1.0;
            if ((material.flags.w & 2u) != 0u) {
                float sampleAO = (material.flags.w & 8u) != 0u ? packedSurface.r : texture(occlusionMap, fragUV).r;
                ao = mix(1.0, sampleAO, material.factors.w);
            }
            float viewCosine = dot(normal, viewDirection);
            float roughPlusOne = rough + 1.0;
            surface.normal = normal;
            surface.reflected = reflect(-viewDirection, normal);
            surface.f0 = mix(vec3(0.04), base, mr.x);
            surface.diffuseColor = (1.0 - mr.x) * base;
            surface.NoV = max(viewCosine, 0.001);
            surface.rough = rough;
            surface.roughSquared = rough * rough;
            surface.geometryK = roughPlusOne * roughPlusOne * 0.125;
            surface.geometryV = 0.25 / mix(surface.NoV, 1.0, surface.geometryK);
            indirect = ambientLight(surface, geometricNormal, viewCosine, ao);
            color = indirect;
            float intensity = length(scene.directionAndAmbient.xyz);
            if (intensity > 0.0) {
                vec3 direction = scene.directionAndAmbient.xyz / intensity;
                float NoL = max(dot(normal, direction), 0.0);
                color += intensity * scene.directionalColor.rgb *
                         directBrdf(surface, direction, NoL, surface.roughSquared, surface.geometryK, surface.geometryV);
            }
        } else {
            float diffuse = max(dot(normal, scene.directionAndAmbient.xyz), 0.0);
            indirect = base * scene.directionAndAmbient.w;
            color = indirect + base * diffuse * scene.directionalColor.rgb;
        }
        if (scene.renderOptions.y == 0) {
            for (uint mask = directLightMask; mask != 0u; mask &= mask - 1u) {
                color += localContribution(findLSB(mask), base, surface, geometricNormal, pbr);
            }
        }
    }
    if (pbr) {
        vec3 emissive = material.emissive.rgb;
        if ((material.flags.w & 4u) != 0u) emissive *= texture(emissiveMap, fragUV).rgb;
        color += emissive * material.emissive.w;
    } else if (material.flags.x == 1u) {
        color *= material.emissive.w;
    }
    if (pbr && scene.renderOptions.z == 0) {
        // Preserve the default output of scenes without filmic post-processing.
        float peak = max(color.r, max(color.g, color.b));
        if (peak > 0.65) {
            float shoulder = peak - 0.65;
            color *= (0.65 + 0.35 * shoulder / (0.35 + shoulder)) / peak;
        }
    }
    float density = scene.eyeAndFogDensity.w;
    float visibility = exp(-density * density * eyeDistanceSquared);
    vec3 result = mix(scene.fogColor.rgb, color, visibility);
    switch (scene.renderOptions.y) {
        case 1: result = 0.5 + 0.5 * normal; break;
        case 2: result = vec3(rough); break;
        case 3: result = vec3(1.0 - clamp(1.0 / (20.0 * gl_FragCoord.w), 0.0, 1.0)); break;
        case 4:
            if (scene.renderOptions.x >= 0) {
                vec3 lightPosition = scene.localLights[scene.renderOptions.x].positionAndRangeSquared.xyz;
                result = vec3(shadowVisibility(geometricNormal, normalize(lightPosition - worldPosition)));
            } else {
                result = vec3(1.0);
            }
            break;
    }
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float indirectWeight = clamp(dot(indirect * visibility, luma) / max(dot(result, luma), 0.0001), 0.0, 1.0);
    outColor = vec4(result, indirectWeight);
}
