#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D sourceImage;
layout(set = 0, binding = 1) uniform sampler2D exposureImage;
layout(push_constant) uniform BloomConstants {
    vec2 blurAxis;
    float exposure;
    int prefilter;
    int automatic;
} bloom;

vec3 brightSample(vec2 at, float exposure) {
    vec3 color = max(texture(sourceImage, at).rgb, 0.0) * exposure;
    float brightness = max(color.r, max(color.g, color.b));
    const float threshold = 0.95;
    const float knee = 0.45;
    float soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
    float excess = max(brightness - threshold, soft * soft / (4.0 * knee));
    // Roll off small, very hot highlights before they spread into the blur.
    float energy = excess / (1.0 + excess * 0.20);
    return color * (energy / max(brightness, 0.0001));
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(sourceImage, 0));
    vec3 result;
    if (bloom.prefilter != 0) {
        float exposure = bloom.exposure;
        if (bloom.automatic != 0) exposure *= exp2(-texelFetch(exposureImage, ivec2(0), 0).r);
        // Filter before subsampling so thin moving highlights feed bloom continuously.
        vec2 d = texel * 1.25;
        result = 0.25 * brightSample(uv, exposure);
        result += 0.125 * (brightSample(uv + vec2(d.x, 0), exposure) + brightSample(uv - vec2(d.x, 0), exposure) +
                           brightSample(uv + vec2(0, d.y), exposure) + brightSample(uv - vec2(0, d.y), exposure));
        result += 0.0625 * (brightSample(uv + d, exposure) + brightSample(uv - d, exposure) +
                            brightSample(uv + vec2(d.x, -d.y), exposure) + brightSample(uv + vec2(-d.x, d.y), exposure));
    } else {
        vec2 stepUV = texel * bloom.blurAxis;
        result = 0.227027 * texture(sourceImage, uv).rgb;
        result += 0.316216 * (texture(sourceImage, uv + 1.384615 * stepUV).rgb +
                              texture(sourceImage, uv - 1.384615 * stepUV).rgb);
        result += 0.070270 * (texture(sourceImage, uv + 3.230769 * stepUV).rgb +
                              texture(sourceImage, uv - 3.230769 * stepUV).rgb);
    }
    outColor = vec4(result, 1.0);
}
