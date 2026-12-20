#pragma once

#include "engine/scene/scene.hpp"

#include <optional>

namespace diver {

struct FrameControls;
class Engine;

namespace samples {

enum PumpLight : std::size_t {
    portWorkLight, starboardWorkLight, warningBeacon,
    rearCeilingLight, frontCeilingLight, localLightCount
};
static_assert(localLightCount < maxLocalLights);
inline constexpr std::size_t materialTestSpotlight = 0;

class LightControls {
public:
    explicit LightControls(const Atmosphere& atmosphere);
    bool draw(const Scene& scene, float fps, bool panelOpen, bool mouseCaptured,
              FrameControls& controls, const Engine& engine, bool offerCinematic = false);
    void setStartupTimes(double sceneLoadMs, double firstFrameMs) {
        sceneLoadMs_ = sceneLoadMs;
        firstFrameMs_ = firstFrameMs;
    }
    void applyLighting(Scene& scene, const std::array<float, localLightCount>& fullPower,
                       float sunFullPower) const;
    void applyGraphics(Scene& scene, bool cinematic = false) const;

private:
    void drawLighting(const Scene& scene, bool station);
    void drawGraphics(bool hasInterior);
    void selectPreset(int preset);

    enum class Power { Automatic, On, Off };

    struct Settings {
        Power power = Power::Automatic;
        float intensityScale = 1.0f;
        std::optional<std::array<float, 3>> color;
        std::optional<bool> castsShadow;
    };

    struct LocalSettings : Settings {
        LocalLightType type = LocalLightType::Authored;
        std::optional<float> range, inner, outer, tubeLength, scattering, shadowRadius;
    };

    struct SunSettings : Settings {
        std::optional<float> diameter, specular, scattering, ambient;
    };

    std::array<LocalSettings, localLightCount> lights_{};
    SunSettings sun_{};
    const Atmosphere defaults_;
    GraphicsSettings graphics_;
    std::array<float, 3> fogColor_;
    float fogDensity_{};
    float aoIntensity_{};
    std::optional<float> bloom_;
    bool contactEnabled_{};
    float contactLength_ = 0.45f;
    int preset_{};
    int selected_{};
    int renderView_{};
    bool styleReady_{};
    double sceneLoadMs_{};
    double firstFrameMs_{};
};

}
}
