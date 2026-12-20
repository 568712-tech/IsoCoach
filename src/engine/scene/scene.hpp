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
    bool castsDirectionalShadow = true;
};

struct DirectionalLight {
    float towardLight[3]{0.4f, 0.8f, 0.6f}; // World space.
    float intensity = 0.8f;
    float ambient = 0.2f;
    std::array<float, 3> color{1, 1, 1};
    float angularDiameter = 0.53f; // Degrees.
    float specular = 1.0f;
    float scattering = 1.0f;
    bool castsShadow = false;
};

inline constexpr std::size_t maxLocalLights = 8;

enum class LocalLightType { Authored, Point, Spot, Tube };

struct LocalLight {
    std::array<float, 3> position{};
    std::array<float, 3> color{1, 1, 1};
    float intensity = 0.0f;
    float range = 1.0f;
    std::array<float, 3> direction{}; // World-space direction of a spotlight's beam.
    float innerConeCos = 1.0f;
    float outerConeCos = -1.0f; // -1 selects an omnidirectional point light.
    bool castsShadow = false; // A directed cone is required for a local shadow map.
    std::array<float, 3> halfExtent{}; // World-space half-axis of a linear light source.
    float bounce = 0.0f; // Relative contribution to an enabled interior probe.
    float scattering = 0.0f;
    LocalLightType type = LocalLightType::Authored;
    float shadowRadius = 0.08f; // Effective emitter radius in meters for soft shadows.
};

enum class RenderView {
    Shaded, Normals, Roughness, Depth, Shadows, AmbientOcclusion,
    Direct, Indirect, Cascades, LightHeatmap, Volumetrics
};

enum class ShadowFilter { Off, Hard, Pcf, Pcss, SoftLocal };
enum class OcclusionMethod { Off, Ssao, Gtao };
enum class RenderQuality { Off, Low, Medium, High, VeryHigh };
enum class ToneMapping { Scene, Linear, Filmic, Reinhard };
enum class Multisampling { Off, X2, X4, X4PerSample };

struct ShadowSettings {
    ShadowFilter filter = ShadowFilter::Pcf;
    int resolution = 2048;
    int cascades = 2;
    int localLimit = 2;
    float distance = 24.0f;
    float splitLambda = 0.45f;
    float depthBias = 0.00010f;
    float normalBias = 0.005f;
    float contactLength = 0.0f;
};

struct AmbientSettings {
    float environment = 1.0f;
    std::array<float, 3> sky{0.84f, 0.94f, 1.04f};
    std::array<float, 3> ground{0.38f, 0.34f, 0.31f};
    float probeIntensity = 1.0f;
    float probeBlend = 0.75f;
    OcclusionMethod occlusion = OcclusionMethod::Ssao;
    RenderQuality quality = RenderQuality::High;
    float radius = 0.57f;
    float directInfluence = 0.24f;
};

struct FogSettings {
    RenderQuality quality = RenderQuality::Off;
    float heightFalloff = 0.22f;
    float anisotropy = 0.30f;
    std::array<float, 3> sunTint{0.70f, 0.84f, 1.0f};
};

struct ExposureSettings {
    bool automatic = false;
    float manualEV100 = 0.0f;
    float compensation = 0.0f;
    float minimumEV = -2.0f;
    float maximumEV = 2.0f;
    float speed = 1.8f;
    float emissive = 1.0f;
    ToneMapping toneMapping = ToneMapping::Scene;
};

struct GraphicsSettings {
    ShadowSettings shadows{};
    AmbientSettings ambient{};
    FogSettings fog{};
    ExposureSettings exposure{};
    Multisampling multisampling = Multisampling::X4;
};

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
    GraphicsSettings graphics{};
};

struct Scene {
    Camera camera;
    DirectionalLight light;
    std::vector<ModelInstance> instances;
    std::array<LocalLight, maxLocalLights> localLights{};
    Atmosphere atmosphere{};
};

}
