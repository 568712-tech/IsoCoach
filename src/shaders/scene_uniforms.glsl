struct LocalLight {
    vec4 positionAndRange;
    vec4 colorAndOuterCone;
    vec4 directionAndInnerCone;
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 viewProjection;
    vec4 directionAndAmbient;
    vec4 eyeAndFogDensity;
    vec4 fogColorAndLightCount;
    vec4 directionalColor;
    LocalLight localLights[6];
    mat4 shadowViewProjection;
    ivec4 renderOptions; // shadow light index (-1 when off), debug view, manual SDR encoding
} scene;
