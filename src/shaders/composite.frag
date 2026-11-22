#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D sceneColor;
layout(set = 0, binding = 1) uniform sampler2D sceneDepth;
layout(set = 0, binding = 2) uniform sampler2D bloomImage;
layout(push_constant) uniform CompositeConstants {
    vec4 projection; // Inverse projection scales, then the depth scale and offset.
    vec4 effects; // Exposure multiplier, occlusion, bloom and saturation.
    vec4 shadowTint; // RGB tint and toe strength.
    vec4 highlightTint; // RGB tint and shoulder strength.
    ivec4 options; // Filmic, manual sRGB encoding, render view.
} post;

const vec3 luma = vec3(0.2126, 0.7152, 0.0722);

vec3 viewPosition(vec2 at, float depth) {
    at = clamp(at, vec2(0.0), vec2(1.0));
    float z = post.projection.w / (depth + post.projection.z);
    return z * vec3((2.0 * at - 1.0) * post.projection.xy, -1.0);
}

float occlusionTap(vec2 at, vec2 mapSize, vec2 halfTexel, vec3 receiver, vec3 normal) {
    at = clamp(at, halfTexel, 1.0 - halfTexel);
    vec4 depth = textureGather(sceneDepth, at);
    vec4 z = post.projection.w / (depth + post.projection.z);
    vec2 ray = (2.0 * at - 1.0) * post.projection.xy;
    vec4 x = ray.x * z - receiver.x;
    vec4 y = ray.y * z - receiver.y;
    vec4 dz = -z - receiver.z;
    vec4 aboveSurface = normal.x * x + normal.y * y + normal.z * dz - 0.009;
    if (all(lessThanEqual(aboveSurface, vec4(0.0)))) return 0.0;
    vec4 distanceSquared = x*x + y*y + dz*dz;
    vec4 amount = max(aboveSurface, 0.0) * inversesqrt(max(distanceSquared, 0.000144));
    amount *= 1.0 - smoothstep(0.0025, 0.32, distanceSquared);
    // Blend visibility across texels after testing their depths to preserve thin gaps and silhouettes.
    vec2 f = fract(at * mapSize - 0.5);
    return mix(mix(amount.w, amount.z, f.x), mix(amount.x, amount.y, f.x), f.y);
}

float contactOcclusion() {
    const float radius = 0.57;
    const vec2 offsets[12] = vec2[](
        vec2(0.16, 0.00), vec2(-0.16, 0.00), vec2(0.08, 0.14), vec2(-0.08, -0.14),
        vec2(-0.08, 0.14), vec2(0.08, -0.14), vec2(0.56, 0.32), vec2(-0.56, -0.32),
        vec2(0.00, 0.64), vec2(0.00, -0.64), vec2(-0.56, 0.32), vec2(0.56, -0.32));
    vec2 mapSize = vec2(textureSize(sceneDepth, 0));
    vec2 texel = 1.0 / mapSize;
    // Two adjacent gathers cover the center pixel and its four axial neighbors.
    vec2 corner = floor(gl_FragCoord.xy) * texel;
    vec4 upperLeft = textureGather(sceneDepth, corner);
    if (upperLeft.y >= 1.0) return 0.0;
    vec3 p = viewPosition(uv, upperLeft.y);
    if (-p.z >= 25.0) return 0.0;
    vec4 lowerRight = textureGather(sceneDepth, corner + texel);
    vec3 left = p - viewPosition(uv - vec2(texel.x, 0), upperLeft.x);
    vec3 right = viewPosition(uv + vec2(texel.x, 0), lowerRight.z) - p;
    vec3 top = p - viewPosition(uv - vec2(0, texel.y), upperLeft.z);
    vec3 bottom = viewPosition(uv + vec2(0, texel.y), lowerRight.x) - p;
    // Pick the nearer depth derivatives to avoid tilting the normal across silhouettes.
    vec3 normal = cross(abs(top.z) < abs(bottom.z) ? top : bottom,
                        abs(left.z) < abs(right.z) ? left : right);
    normal *= inversesqrt(max(dot(normal, normal), 1e-14));
    vec2 footprint = 0.5 * radius / max(-p.z, 0.05) / abs(post.projection.xy);
    footprint = clamp(footprint, 4.0 * texel, 62.0 * texel);
    float occlusion = 0.0;
    for (int i = 0; i < 12; ++i) {
        occlusion += occlusionTap(uv + offsets[i] * footprint, mapSize, 0.5 * texel, p, normal);
    }
    return min(occlusion * (3.25 / 12.0), 0.85) * (1.0 - smoothstep(14.0, 25.0, -p.z));
}

vec3 filmicColor(vec3 color) {
    float luminance = dot(color, luma);
    float mapped = luminance * (luminance + 0.45) / (luminance * (luminance + 0.80) + 0.60);
    mapped *= 1.0 - post.shadowTint.w * (1.0 - smoothstep(0.02, 0.30, mapped));
    float shoulder = max(mapped - 0.52, 0.0);
    mapped -= post.highlightTint.w * shoulder * shoulder / (0.16 + shoulder);
    color *= mapped / max(luminance, 0.00001);
    float midtone = smoothstep(0.07, 0.72, mapped);
    color *= mix(post.shadowTint.rgb, post.highlightTint.rgb, midtone);
    float gray = dot(color, luma);
    float highlightDesaturation = 0.21 * post.highlightTint.w * smoothstep(0.48, 0.90, mapped);
    color = mix(vec3(gray), color, post.effects.w * (1.0 - highlightDesaturation));
    // Compress saturated peaks into the display gamut while retaining chromatic detail.
    float peak = max(color.r, max(color.g, color.b));
    return mix(vec3(gray), color, clamp((1.0 - gray) / max(peak - gray, 0.0001), 0.0, 1.0));
}

void main() {
    vec4 hdr = texture(sceneColor, uv);
    vec3 color = hdr.rgb;
    if (post.options.z == 5) {
        color = vec3(1.0 - contactOcclusion());
    } else if (post.options.z == 0) {
        if (post.effects.y > 0.0 && hdr.a > 0.003) {
            float contactWeight = mix(0.24, 1.0, hdr.a) * smoothstep(0.003, 0.065, hdr.a);
            color *= 1.0 - post.effects.y * contactWeight * contactOcclusion();
        }
        color = max(color, 0.0) * post.effects.x;
        if (post.effects.z > 0.0) color += post.effects.z * texture(bloomImage, uv).rgb;
        if (post.options.x != 0) color = filmicColor(color);
    }
    color = clamp(color, 0.0, 1.0);
    if (post.options.y != 0) {
        color = mix(1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055, 12.92 * color,
                    lessThanEqual(color, vec3(0.0031308)));
    }
    outColor = vec4(color, 1.0);
}
