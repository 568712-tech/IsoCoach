struct LocalLight {
    vec4 positionAndRangeSquared;
    vec4 colorAndOuterCone;
    vec4 directionAndInnerCone;
    vec4 axisAndHalfLength;
    vec4 probe; // Bounce strength, shadow emitter radius, scattering, shadow layer + 1.
};

#ifndef SCENE_SET
#define SCENE_SET 0
#endif
layout(std140, set = SCENE_SET, binding = 0) uniform SceneUniforms {
    mat4 viewProjection;
    vec4 directionAndAmbient; // Direction toward the sun, legacy ambient strength.
    vec4 eyeAndFogDensity;
    vec4 fogColor;
    vec4 directionalColor; // Sun color and intensity.
    LocalLight localLights[8];
    mat4 shadowMatrices[12]; // Four directional cascades, then up to eight spotlights.
    vec4 cascadeEnds;
    ivec4 renderOptions; // Cascade count, debug view, HDR output, interior probe.
    uvec4 lightMasks; // Probe bounce, probe reflections, active light count, scattering mask.
    vec4 probeMinimum;
    vec4 probeMaximum;
    vec4 probeFloor;
    vec4 probeWalls;
    vec4 probeCeiling;
    vec4 shadowParameters;
    vec4 sunParameters;
    vec4 sky;
    vec4 ground;
    vec4 fogParameters;
    vec4 fogSunTint;
    vec4 viewRows[3];
    vec4 cascadeBlendStarts;
    vec4 cameraProjection; // Inverse XY scales, depth scale and depth offset.
    vec4 contactParameters; // Ray length, near plane, sample count, unused.
} scene;
