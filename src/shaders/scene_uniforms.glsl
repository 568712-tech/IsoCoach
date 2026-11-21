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
    LocalLight localLights[5];
} scene;
