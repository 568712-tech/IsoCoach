layout(set = SCENE_SET, binding = 5) uniform sampler2D contactDepth;

vec2 contactUV(vec3 p, vec2 inverseScale) {
    return 0.5 + 0.5 * p.xy / (-p.z * inverseScale);
}

float contactVisibility(float visibility, vec3 position, vec3 normal, vec3 lightDirection,
                        float lightDistance, float irradiance) {
    if (scene.contactParameters.x <= 0.0 || visibility <= 0.02) return visibility;
    float facing = dot(normal, lightDirection);
    float lightWeight = smoothstep(0.055, 0.13, facing * irradiance);
    if (facing <= 0.02 || lightWeight <= 0.0) return visibility;
    mat3 view = transpose(cameraBasis());
    vec3 receiver = view * (position - scene.eyeAndFogDensity.xyz);
    float rangeFade = 1.0 - smoothstep(15.0, 24.0, -receiver.z);
    if (rangeFade <= 0.0) return visibility;

    vec4 projection = scene.cameraProjection;
    vec3 n = view * normal;
    vec3 direction = view * lightDirection;
    vec3 origin = receiver + n * 0.008;
    float nearPlane = scene.contactParameters.y;
    float rayLength = min(scene.contactParameters.x, lightDistance);
    if (direction.z > 0.0) rayLength = min(rayLength, (-origin.z - nearPlane) / direction.z);
    if (rayLength <= 0.015 || -origin.z <= nearPlane) return visibility;
    vec2 size = vec2(textureSize(contactDepth, 0));
    vec2 start = contactUV(origin, projection.xy);
    vec2 end = contactUV(origin + direction * rayLength, projection.xy);
    vec2 span = abs((end - start) * size);
    float pixels = max(span.x, span.y);
    if (pixels < 1.0) return visibility;

    float occlusion = 0.0;
    int steps = int(scene.contactParameters.z);
    float stepSize = 1.0 / float(steps);
    for (int i = 1; i <= steps; ++i) {
        float t = (float(i) - 0.5) * stepSize;
        float along = rayLength * t * mix(0.35, 1.0, t);
        float rangeWeight = 1.0 - smoothstep(0.18, 1.0, along / rayLength);
        if (occlusion >= rangeWeight) break;
        vec3 p = origin + direction * along;
        float inverseZ = -1.0 / p.z;
        vec2 uv = 0.5 + (0.5 * inverseZ) * p.xy / projection.xy;
        vec2 edge = min(uv, 1.0 - uv);
        float edgeFade = smoothstep(0.0, 0.035, min(edge.x, edge.y));
        if (edgeFade <= 0.0) break;

        vec2 texels = uv * size - 0.5;
        vec4 depth = textureGather(contactDepth, (floor(texels) + 1.0) / size);
        float thickness = 0.025 + 0.07 * along;
        float rayDepth = projection.z * inverseZ - projection.w;
        float depthPerMeter = -projection.z * inverseZ * inverseZ;
        // Reject empty ray segments in device depth before reconstructing four samples.
        float farDepth = rayDepth - 0.003 * depthPerMeter;
        float fraction = thickness * inverseZ;
        float nearDepth = fraction < 0.5 ? rayDepth - thickness * depthPerMeter * (1.0 + 2.0 * fraction) : 0.0;
        if (!any(lessThan(depth, vec4(farDepth))) || !any(greaterThan(depth, vec4(nearDepth)))) continue;

        vec4 sceneZ = projection.z / (depth + projection.w);
        vec4 gap = -p.z - sceneZ;
        // Test each texel on the ray and above the receiver plane before interpolating.
        vec2 f = fract(texels);
        vec2 xy = (2.0 * (floor(texels) + 0.5) / size - 1.0) * projection.xy;
        vec2 pitch = 2.0 * projection.xy / size;
        vec4 plane = (n.x * (xy.x + pitch.x * vec4(0, 1, 1, 0)) +
                      n.y * (xy.y + pitch.y * vec4(1, 1, 0, 0)) - n.z) * sceneZ - dot(n, receiver);
        vec4 hits = smoothstep(0.003, 0.014, gap) *
                    (1.0 - smoothstep(0.55 * thickness, thickness, gap)) *
                    smoothstep(0.004, 0.016, plane);
        occlusion = max(occlusion, edgeFade * rangeWeight * shadowBilinear(hits, f));
    }
    float strength = 0.85 * rangeFade * lightWeight * smoothstep(1.0, 3.0, pixels) *
                     smoothstep(0.02, 0.15, facing);
    return min(visibility, 1.0 - strength * occlusion);
}
