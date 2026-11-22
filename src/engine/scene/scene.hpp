#pragma once

#include "engine/assets/resources.hpp"
#include "engine/math/mat4.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace diver {

struct Transform {
    std::array<float, 3> position{};
    std::array<float, 3> rotation{};
    std::array<float, 3> scale{1, 1, 1};

    Mat4 matrix() const;
};

struct Camera {
    Mat4 view = Mat4::identity(); // Rigid world-to-view transform.
    float verticalFov = 0.8726646f; // 50 degrees, in radians.
    float nearPlane = 0.1f;
    float farPlane = 100.0f;
};

struct ModelInstance {
    ModelResource model;
    Transform transform{};
    bool visible = true;
    std::array<float, 3> tint{1, 1, 1};
    // Parents precede children in Scene::instances. Indices stay stable while the scene is loaded.
    std::optional<std::size_t> parent{};
};

struct DirectionalLight {
    float towardLight[3]{0.4f, 0.8f, 0.6f}; // World space.
    float intensity = 0.8f;
    float ambient = 0.2f;
    std::array<float, 3> color{1, 1, 1};
};

inline constexpr std::size_t maxLocalLights = 7;

struct LocalLight {
    std::array<float, 3> position{};
    std::array<float, 3> color{1, 1, 1};
    float intensity = 0.0f;
    float range = 1.0f;
    std::array<float, 3> direction{}; // World-space direction of a spotlight's beam.
    float innerConeCos = 1.0f;
    float outerConeCos = -1.0f; // -1 selects an omnidirectional point light.
    bool castsShadow = false; // The renderer uses the first active, eligible spotlight.
    std::array<float, 3> halfExtent{}; // World-space half-axis of a linear light source.
    float bounce = 0.0f; // Relative contribution to an enabled interior probe.
};

enum class RenderView { Shaded, Normals, Roughness, Depth, Shadows, AmbientOcclusion };

struct InteriorProbe {
    bool enabled = false;
    std::array<float, 3> minimum{};
    std::array<float, 3> maximum{};
    std::array<float, 3> floor{};
    std::array<float, 3> walls{};
    std::array<float, 3> ceiling{};
};

struct PostProcessing {
    bool filmic = false;
    float exposureEV = 0.0f;
    float ambientOcclusion = 0.0f;
    float bloom = 0.0f;
    float saturation = 1.0f;
    std::array<float, 3> shadowTint{1, 1, 1};
    std::array<float, 3> highlightTint{1, 1, 1};
    float shadowContrast = 0.0f;
    float highlightCompression = 0.0f;
};

struct Atmosphere {
    std::array<float, 3> color{0.012f, 0.018f, 0.032f};
    float density = 0.0f;
    RenderView view = RenderView::Shaded;
    InteriorProbe interior{};
    PostProcessing post{};
};

struct Scene {
    Camera camera;
    DirectionalLight light;
    std::vector<ModelInstance> instances;
    std::array<LocalLight, maxLocalLights> localLights{};
    Atmosphere atmosphere{};
};

}
