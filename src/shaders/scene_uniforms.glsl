struct LocalLight {
    vec4 positionAndRangeSquared;
    vec4 colorAndOuterCone;
    vec4 directionAndInnerCone;
    vec4 axisAndHalfLength;
    vec4 probe; // Bounce strength, bounce axis scale.
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 viewProjection;
    vec4 directionAndAmbient;
    vec4 eyeAndFogDensity;
    vec4 fogColor;
    vec4 directionalColor;
    LocalLight localLights[7];
    mat4 shadowViewProjection;
    ivec4 renderOptions; // Shadow light index, debug view, HDR output, interior probe.
    uvec4 lightMasks; // Probe bounce, probe reflections.
    vec4 probeMinimum;
    vec4 probeMaximum;
    vec4 probeFloor;
    vec4 probeWalls;
    vec4 probeCeiling;
} scene;
