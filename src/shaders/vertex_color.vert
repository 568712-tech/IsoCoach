#version 450

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 color;
layout(location = 0) out vec3 fragColor;

layout(push_constant) uniform DrawTransform {
    mat4 modelViewProjection;
} transform;

void main() {
    gl_Position = transform.modelViewProjection * vec4(position, 1.0);
    fragColor = color;
}
