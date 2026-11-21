
#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 worldPosition;
layout(location = 0) out vec4 outColor;

vec3 localContribution(LocalLight light, vec3 normal, vec3 viewDirection) {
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
    vec3 halfVector = lightDirection + viewDirection;
    halfVector *= inversesqrt(max(dot(halfVector, halfVector), 0.00001));
    float specular = 0.12 * diffuse * pow(max(dot(normal, halfVector), 0.0), 32.0);
    return light.colorAndOuterCone.rgb * attenuation * (fragColor * diffuse + specular);
}

void main() {
    vec3 color = fragColor;
    vec3 toEye = scene.eyeAndFogDensity.xyz - worldPosition;
    float eyeDistanceSquared = dot(toEye, toEye);
    float normalLengthSquared = dot(worldNormal, worldNormal);
    if (normalLengthSquared > 0.0) {
        vec3 normal = worldNormal * inversesqrt(normalLengthSquared);
        float diffuse = max(dot(normal, scene.directionAndAmbient.xyz), 0.0);
        color *= scene.directionAndAmbient.w + diffuse * scene.directionalColor.rgb;
        vec3 viewDirection = toEye * inversesqrt(max(eyeDistanceSquared, 0.00001));
        for (int i = 0; i < int(scene.fogColorAndLightCount.w); ++i) {
            color += localContribution(scene.localLights[i], normal, viewDirection);
        }
    }
    float density = scene.eyeAndFogDensity.w;
    float visibility = exp(-density * density * eyeDistanceSquared);
    outColor = vec4(mix(scene.fogColorAndLightCount.rgb, color, visibility), 1.0);
}
