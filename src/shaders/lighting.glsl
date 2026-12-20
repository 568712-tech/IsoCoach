vec3 towardSource(LocalLight light, vec3 position) {
    vec3 toLight = light.positionAndRangeSquared.xyz - position;
    if (light.colorAndOuterCone.w < 0.0 && light.axisAndHalfLength.w > 0.0) {
        vec3 axis = light.axisAndHalfLength.xyz;
        float extent = light.axisAndHalfLength.w;
        toLight -= axis * clamp(dot(toLight, axis), -extent, extent);
    }
    return toLight;
}

float localAttenuation(LocalLight light, vec3 direction, float distanceSquared) {
    float rangeSquared = light.positionAndRangeSquared.w;
    if (distanceSquared >= rangeSquared) return 0.0;
    float edge = 1.0 - distanceSquared / rangeSquared;
    float attenuation = edge * edge / (1.0 + 0.22 * distanceSquared);
    float outer = light.colorAndOuterCone.w;
    if (outer > -1.0) {
        float angle = dot(-direction, light.directionAndInnerCone.xyz);
        attenuation *= smoothstep(outer, light.directionAndInnerCone.w, angle);
    }
    return attenuation;
}

mat3 cameraBasis() {
    return mat3(scene.viewRows[0].xyz, scene.viewRows[1].xyz, scene.viewRows[2].xyz);
}
