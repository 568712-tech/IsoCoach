#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"
#include "draw_transforms.glsl"

layout(location = 0) in vec3 position;

layout(push_constant) uniform ShadowLayer { int index; } shadow;

void main() {
    vec4 p = objects[gl_InstanceIndex].model * vec4(position, 1.0);
    if (shadow.index < 0) gl_Position = scene.viewProjection * p;
    else gl_Position = scene.shadowMatrices[shadow.index] * p;
}
