layout(push_constant) uniform CompositeConstants {
    vec4 projection; // Inverse projection scales, then depth scale and offset.
    vec4 effects; // Exposure multiplier, occlusion, bloom and saturation.
    vec4 shadowTint;
    vec4 highlightTint;
    ivec4 options; // Scene filmic flag, manual sRGB encoding, debug view, analytic fog.
    vec4 screenEffects; // AO radius, direct light influence, unused, volumetric steps.
    ivec4 modes; // AO method, AO quality, auto exposure, tone mapper.
} post;

float cameraDepth(float depth) {
    return post.projection.w / (depth + post.projection.z);
}

vec3 viewPosition(vec2 at, float depth) {
    float z = cameraDepth(depth);
    return z * vec3((2.0 * clamp(at, vec2(0.0), vec2(1.0)) - 1.0) * post.projection.xy, -1.0);
}
