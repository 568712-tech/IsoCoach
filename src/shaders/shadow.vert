#version 450
#extension GL_GOOGLE_include_directive : require

#include "scene_uniforms.glsl"
#include "draw_transforms.glsl"

layout(location = 0) in vec3 position;

void main() {
    gl_Position = scene.shadowViewProjection * objects[gl_InstanceIndex].model * vec4(position, 1.0);
}
