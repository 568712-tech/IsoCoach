#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;
layout(location = 2) in vec3 normal;
layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec3 worldPosition;

layout(push_constant) uniform DrawTransform {
    mat4 model;
    vec4 normalAndColor[3];
} transform;

void main() {
    vec4 world = transform.model * vec4(position, 1.0);
    gl_Position = scene.viewProjection * world;
    worldPosition = world.xyz;
    vec4 x = transform.normalAndColor[0];
    vec4 y = transform.normalAndColor[1];
    vec4 z = transform.normalAndColor[2];
    fragColor = color * vec3(x.w, y.w, z.w);
    worldNormal = mat3(x.xyz, y.xyz, z.xyz) * normal;
}
