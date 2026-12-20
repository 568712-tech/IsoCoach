


#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"
#include "lighting.glsl"
#include "shadows.glsl"
#include "contact_shadows.glsl"

layout(early_fragment_tests) in;

layout(location = 0) in vec3 fragColor;
layout(location = 1) centroid in vec3 worldNormal;
layout(location = 2) centroid in vec3 worldPosition;
layout(location = 3) centroid in vec2 fragUV;
layout(location = 4) centroid in vec4 worldTangent;
layout(location = 5) flat in uint directLightMask;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 4) uniform samplerCube environmentMap;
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

float pow5(float x) {
    float x2 = x * x;
    return x2 * x2 * x;
}

float peakChannel(vec3 color) {
    return max(color.r, max(color.g, color.b));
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

vec3 directBrdf(Surface surface, vec3 specularLight, float NoL, float roughSquared, float k, float geometryV, float specularScale) {
    vec3 halfVector = surface.view + specularLight;
    vec3 h = halfVector * inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float NoH = clamp(dot(surface.normal, h), 0.0, 1.0);
    float VoH = clamp(dot(surface.view, h), 0.0, 1.0);
    float a2 = roughSquared * roughSquared;
    float d = mix(1.0 - NoH * NoH, 1.0, a2);
    vec3 fresnel = surface.f0 + (1.0 - surface.f0) * pow5(1.0 - VoH);
    // Cancel the light normalization and retain the denominator clamp at grazing angles.
    float grazingWeight = min(40000.0 * surface.NoV * NoL, 1.0);
    float specular = a2 * geometryV * grazingWeight / (d * d * mix(NoL, 1.0, k));
    return ((1.0 - fresnel) * surface.diffuseColor + specularScale * specular * fresnel) * NoL;
}

vec3 ambientLight(Surface surface, vec3 geometricNormal, float viewCosine, float ao) {
    float rough = surface.rough;
    float roughSquared = surface.roughSquared;
    vec3 reflected = surface.reflected;
    float skyWeight = 0.5 + 0.5 * geometricNormal.y;
    vec3 irradiance = mix(scene.ground.rgb, scene.sky.rgb, skyWeight);
    vec3 environment = vec3(0.0);
    if (scene.sky.w > 0.0) {
        environment = textureLod(environmentMap, reflected, 5.0 * rough).rgb * scene.sky.w;
    }
    vec3 probeMin = scene.probeMinimum.xyz;
    vec3 probeMax = scene.probeMaximum.xyz;
    vec3 outside = max(max(probeMin - worldPosition, worldPosition - probeMax), 0.0);
    float probeWeight = scene.ground.w * (1.0 - smoothstep(0.0, scene.probeMinimum.w, length(outside)));
    if (scene.renderOptions.w != 0 && probeWeight > 0.0) {
        vec3 roomIrradiance, roomEnvironment;
        vec3 low = scene.probeMinimum.xyz;
        vec3 high = scene.probeMaximum.xyz;
        vec3 origin = clamp(worldPosition, low + 0.001, high - 0.001);
        vec3 wall = scene.probeWalls.rgb;
        vec3 floor = scene.probeFloor.rgb;
        vec3 ceiling = scene.probeCeiling.rgb;
        float height = (origin.y - low.y) / (high.y - low.y);
        vec3 bent = mix(geometricNormal, surface.normal, 0.25);
        float up = 0.5 + 0.5 * bent.y;
        roomIrradiance = wall * (0.22 + 0.36 * (1.0 - abs(bent.y))) +
                     ceiling * up * up * (0.80 + 0.36 * height) +
                     floor * (1.0 - up) * (1.0 - up) * (1.10 - 0.38 * height);

        // Intersect the local room proxy so the reflection moves across nearby surfaces with the camera.
        vec3 distanceToFace = mix(origin - low, high - origin, greaterThanEqual(reflected, vec3(0.0)));
        vec3 faceT = distanceToFace / max(abs(reflected), 0.0001);
        float wallT = min(faceT.x, faceT.z);
        float width = 0.09 + roughSquared * 0.6;
        float horizontalFace = smoothstep(-width, width, (wallT - faceT.y) / max(wallT + faceT.y, 0.001));
        vec3 horizontalColor = mix(floor, ceiling, smoothstep(-0.15, 0.15, reflected.y));
        roomEnvironment = mix(wall, horizontalColor, horizontalFace);
        roomEnvironment *= 0.88 + 0.24 * height;
        roomIrradiance *= 0.58;
        for (uint mask = scene.lightMasks.x; mask != 0; mask &= mask - 1u) {
            LocalLight light = scene.localLights[findLSB(mask)];
            // Broad spill around each fixture, including surfaces above its direct cone.
            vec3 toFixture = light.positionAndRangeSquared.xyz - origin;
            float halfLength = light.axisAndHalfLength.w;
            if (halfLength > 0.0) {
                vec3 axis = light.axisAndHalfLength.xyz;
                float along = clamp(dot(toFixture, axis), -halfLength, halfLength);
                toFixture -= along * axis;
            }
            float facing = clamp(dot(bent, toFixture) * inversesqrt(dot(toFixture, toFixture) + 0.12), 0.0, 1.0);
            vec3 spread = toFixture * vec3(0.68, 0.46, 0.92);
            float falloff = 1.0 / (1.0 + dot(spread, spread));
            roomIrradiance += light.colorAndOuterCone.rgb * (light.probe.x * falloff * (0.28 + 0.72 * facing));
        }
        uint reflectionMask = scene.lightMasks.y;
        if (horizontalFace > 0.0 && reflected.y > 0.0 && reflectionMask != 0u) {
            // Only upward rays with a ceiling blend contribute fixture reflections.
            vec3 hit = origin + faceT.y * reflected;
            float spread = 0.40 + roughSquared * 1.8;
            float inverseSpreadSquared = 1.0 / (spread * spread);
            float strength = (0.38 * horizontalFace * smoothstep(0.0, 0.24, reflected.y)) /
                             (1.0 + roughSquared * 3.0);
            for (; reflectionMask != 0u; reflectionMask &= reflectionMask - 1u) {
                LocalLight light = scene.localLights[findLSB(reflectionMask)];
                vec3 axis = light.axisAndHalfLength.xyz;
                float halfLength = light.axisAndHalfLength.w;
                vec3 fromFixture = hit - light.positionAndRangeSquared.xyz;
                float along = clamp(dot(fromFixture, axis), -halfLength, halfLength);
                vec3 across = fromFixture - along * axis;
                roomEnvironment += light.colorAndOuterCone.rgb * strength * exp(-dot(across, across) * inverseSpreadSquared);
            }
        }
        roomEnvironment = mix(roomEnvironment, roomIrradiance, roughSquared * 0.65);
        float blend = min(probeWeight, 1.0);
        roomIrradiance = 0.88 * roomIrradiance + 0.12 * irradiance;
        irradiance = mix(irradiance, roomIrradiance * max(1.0, probeWeight), blend);
        environment = mix(environment, roomEnvironment * max(1.0, probeWeight), blend) +
                      environment * (0.12 * blend);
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
    vec3 toLight = towardSource(light, worldPosition);
    float distanceSquared = dot(toLight, toLight);
    float facing = dot(surface.normal, toLight);
    if (distanceSquared >= light.positionAndRangeSquared.w || facing <= 0.0) return vec3(0.0);
    float inverseDistance = inversesqrt(max(distanceSquared, 0.00001));
    vec3 lightDirection = toLight * inverseDistance;
    float geometricNoL = dot(geometricNormal, lightDirection);
    if (geometricNoL <= 0.0) return vec3(0.0);
    float attenuation = localAttenuation(light, lightDirection, distanceSquared);
    if (attenuation <= 0.0) return vec3(0.0);
    float visibility = localVisibility(light, worldPosition, geometricNormal, lightDirection, true);
    attenuation *= contactVisibility(visibility, worldPosition, geometricNormal, lightDirection,
                                     distanceSquared * inverseDistance,
                                     attenuation * peakChannel(light.colorAndOuterCone.rgb));
    if (attenuation <= 0.0) return vec3(0.0);
    float NoL = facing * inverseDistance;
    if (pbr) {
        vec3 specularLight = lightDirection;
        // Give close punctual sources a finite highlight, including on smooth metal.
        float roughSquared = max(surface.roughSquared, 0.014 + 0.030 * min(inverseDistance, 1.0));
        attenuation *= clamp(geometricNoL / max(NoL, 0.06), 0.0, 1.0);
        float k = surface.geometryK;
        float geometryV = surface.geometryV;
        if (light.axisAndHalfLength.w > 0.0) {
            // Use the nearest point on the tube to the reflection ray for the specular lobe.
            toLight = light.positionAndRangeSquared.xyz - worldPosition;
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
               directBrdf(surface, specularLight, NoL, roughSquared, k, geometryV, 1.0);
    }
    vec3 halfVector = lightDirection + surface.view;
    halfVector *= inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float specular = 0.12 * NoL * pow(max(dot(surface.normal, halfVector), 0.0), 32.0);
    return light.colorAndOuterCone.rgb * attenuation * (color * NoL + specular);
}

void main() {
    int mode = scene.renderOptions.y;
    float viewDepth = max(1.0 / gl_FragCoord.w, 0.0);
    if (mode == 3 || mode == 5 || mode == 8 || mode == 9 || mode == 10) {
        vec3 debugColor = vec3(0.0);
        if (mode == 3) debugColor = vec3(1.0 - clamp(viewDepth / 20.0, 0.0, 1.0));
        if (mode == 8) {
            const vec3 colors[4] = vec3[](vec3(0.94, 0.27, 0.18), vec3(0.18, 0.75, 0.28),
                                          vec3(0.13, 0.43, 0.95), vec3(0.90, 0.64, 0.16));
            int cascade = cascadeIndex(viewDepth);
            debugColor = cascade < 0 ? vec3(0.035) : colors[cascade];
        }
        if (mode == 9) {
            int count = 0;
            for (uint mask = directLightMask; mask != 0u; mask &= mask - 1u) {
                LocalLight light = scene.localLights[findLSB(mask)];
                vec3 delta = towardSource(light, worldPosition);
                float d2 = dot(delta, delta);
                if (localAttenuation(light, delta * inversesqrt(max(d2, 0.00001)), d2) > 0.0) ++count;
            }
            float heat = float(count) / 5.0;
            debugColor = mix(vec3(0.014, 0.034, 0.16), vec3(0.22, 0.92, 0.54), min(2.0 * heat, 1.0));
            debugColor = mix(debugColor, vec3(1.0, 0.09, 0.01), clamp(2.0 * heat - 1.0, 0.0, 1.0));
        }
        outColor = vec4(debugColor, 0.0);
        return;
    }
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
    vec3 direct = vec3(0.0);
    float sunIntensity = scene.directionalColor.w;
    vec3 sunDirection = scene.directionAndAmbient.xyz;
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
            // Shading normals may reflect a ray into the underlying plane at grazing angles.
            float belowSurface = min(dot(surface.reflected, geometricNormal), 0.0);
            surface.reflected -= 2.0 * belowSurface * geometricNormal;
            surface.f0 = mix(vec3(0.04), base, mr.x);
            surface.diffuseColor = (1.0 - mr.x) * base;
            surface.NoV = max(viewCosine, 0.001);
            surface.rough = rough;
            surface.roughSquared = rough * rough;
            surface.geometryK = roughPlusOne * roughPlusOne * 0.125;
            surface.geometryV = 0.25 / mix(surface.NoV, 1.0, surface.geometryK);
            if (mode == 0 || mode == 7) indirect = ambientLight(surface, geometricNormal, viewCosine, ao);
        } else {
            indirect = base * scene.directionAndAmbient.w;
        }
        if (mode == 0 || mode == 6) {
            float NoL = max(dot(normal, sunDirection), 0.0);
            float geometricNoL = dot(geometricNormal, sunDirection);
            if (NoL > 0.0 && geometricNoL > 0.0 && sunIntensity > 0.0) {
                float visibility = sunVisibility(worldPosition, geometricNormal, sunDirection, viewDepth, true);
                visibility = contactVisibility(visibility, worldPosition, geometricNormal, sunDirection,
                                               scene.contactParameters.x,
                                               sunIntensity * peakChannel(scene.directionalColor.rgb));
                if (visibility > 0.0) {
                    float roughSquared = min(1.0, surface.roughSquared + 0.35 * scene.shadowParameters.w);
                    vec3 brdf = pbr ? directBrdf(surface, sunDirection, NoL, roughSquared,
                        surface.geometryK, surface.geometryV, scene.sunParameters.x) : base * NoL;
                    float terminator = pbr ? clamp(geometricNoL / max(NoL, 0.06), 0.0, 1.0) : 1.0;
                    direct = sunIntensity * scene.directionalColor.rgb * (visibility * terminator) * brdf;
                }
            }
            for (uint mask = directLightMask; mask != 0u; mask &= mask - 1u) {
                direct += localContribution(findLSB(mask), base, surface, geometricNormal, pbr);
            }
        }
        color = indirect + direct;
    }
    if (pbr) {
        vec3 emissive = material.emissive.rgb;
        if ((material.flags.w & 4u) != 0u) emissive *= texture(emissiveMap, fragUV).rgb;
        color += emissive * (material.emissive.w * scene.sunParameters.z);
    } else if (material.flags.x == 1u) {
        color *= material.emissive.w * scene.sunParameters.z;
    }
    if (pbr && scene.renderOptions.z == 0) {
        // Preserve the default output of scenes without filmic post-processing.
        float peak = max(color.r, max(color.g, color.b));
        if (peak > 0.65) {
            float shoulder = peak - 0.65;
            color *= (0.65 + 0.35 * shoulder / (0.35 + shoulder)) / peak;
        }
    }
    vec3 result = color;
    switch (mode) {
        case 1: result = 0.5 + 0.5 * normal; break;
        case 2: result = vec3(rough); break;
        case 4: {
            float shadow = 1.0;
            if (sunIntensity > 0.0 && dot(geometricNormal, sunDirection) > 0.0) {
                shadow = sunVisibility(worldPosition, geometricNormal, sunDirection, viewDepth, true);
                shadow = contactVisibility(shadow, worldPosition, geometricNormal, sunDirection,
                                           scene.contactParameters.x,
                                           sunIntensity * peakChannel(scene.directionalColor.rgb));
            }
            for (uint mask = directLightMask; mask != 0u; mask &= mask - 1u) {
                LocalLight light = scene.localLights[findLSB(mask)];
                vec3 delta = towardSource(light, worldPosition);
                float distanceSquared = dot(delta, delta);
                float distance = sqrt(distanceSquared);
                vec3 direction = delta / max(distance, 0.0001);
                float attenuation = localAttenuation(light, direction, distanceSquared);
                if (dot(geometricNormal, direction) <= 0.0 || attenuation <= 0.0) continue;
                float visibility = localVisibility(light, worldPosition, geometricNormal, direction, true);
                shadow = min(shadow, contactVisibility(visibility, worldPosition, geometricNormal, direction, distance,
                                                       attenuation * peakChannel(light.colorAndOuterCone.rgb)));
            }
            result = vec3(shadow);
            break;
        }
        case 6: result = direct; break;
        case 7: result = indirect; break;
    }
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float indirectWeight = clamp(dot(indirect, luma) / max(dot(result, luma), 0.0001), 0.0, 1.0);
    float lightingWeight = mode == 6 ? 0.0 : indirectWeight;
    // Keep extreme glints finite in the resolved FP16 target while retaining their hue.
    float peak = max(result.r, max(result.g, result.b));
    if (peak > 64.0) {
        float excess = peak - 64.0;
        result *= (64.0 + excess / (1.0 + excess / 64.0)) / peak;
    }
    outColor = vec4(result, normalLengthSquared > 0.0 ? 0.02 + 0.98 * lightingWeight : 0.0);
}
