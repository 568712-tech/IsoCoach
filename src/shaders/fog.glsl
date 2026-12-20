float fogDensity(float height) {
    return scene.eyeAndFogDensity.w *
        exp(-scene.fogParameters.x * max(height - scene.fogParameters.z, 0.0));
}

// Analytic optical depth across the ground boundary and exponential layer.
float fogTransmission(float startY, float endY, float distance) {
    float bottom = min(startY, endY) - scene.fogParameters.z;
    float top = max(startY, endY) - scene.fogParameters.z;
    float span = top - bottom;
    float falloff = scene.fogParameters.x;
    float mean = 1.0;
    if (top > 0.0 && falloff > 0.0001) {
        float h = max(bottom, 0.0);
        float vertical = falloff * (top - h);
        float layerMean = exp(-h * falloff);
        if (vertical > 0.001) layerMean *= (1.0 - exp(-vertical)) / vertical;
        mean = mix(layerMean, 1.0, clamp(-bottom / max(span, 0.00001), 0.0, 1.0));
    }
    return exp(-scene.eyeAndFogDensity.w * distance * mean);
}
