#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D sceneColor;
layout(set = 0, binding = 1) uniform sampler2D previousExposure;
layout(push_constant) uniform ExposureConstants {
    float minimumEV;
    float maximumEV;
    float response;
    float hasHistory;
} meter;

void main() {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float sum = 0.0, total = 0.0;
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 16; ++x) {
            vec2 p = (vec2(x, y) + 0.5) / vec2(16, 12);
            vec3 rgb = textureLod(sceneColor, p, 0.0).rgb;
            float weight = max(0.15, 1.0 - 1.6 * dot(p - 0.5, p - 0.5));
            sum += weight * log2(clamp(dot(rgb, luma), 0.012, 12.0));
            total += weight;
        }
    }
    float targetEV = clamp(sum / total - log2(0.18), meter.minimumEV, meter.maximumEV);
    if (meter.hasHistory != 0.0) {
        float previousEV = texelFetch(previousExposure, ivec2(0), 0).r;
        targetEV = clamp(mix(previousEV, targetEV, meter.response), meter.minimumEV, meter.maximumEV);
    }
    outColor = vec4(targetEV, 0.0, 0.0, 1.0);
}
