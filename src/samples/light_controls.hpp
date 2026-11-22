#pragma once

#include "engine/scene/scene.hpp"

#include <optional>

namespace diver {

struct FrameControls;
class Engine;

namespace samples {

enum PumpLight : std::size_t { portWorkLight, starboardWorkLight, warningBeacon, flashlightLight, localLightCount };
static_assert(localLightCount <= maxLocalLights);

class LightControls {
public:
    bool draw(const Scene& scene, float fps, bool panelOpen, bool mouseCaptured,
              FrameControls& controls, const Engine& engine, bool offerCinematic = false);
    void setStartupTimes(double sceneLoadMs, double firstFrameMs) {
        sceneLoadMs_ = sceneLoadMs;
        firstFrameMs_ = firstFrameMs;
    }
    void apply(Scene& scene, const std::array<float, localLightCount>& fullPower,
               float overheadFullPower, float overheadOutput) const;

private:
    void drawLighting(const Scene& scene);

    enum class Power { Automatic, On, Off };

    struct Settings {
        Power power = Power::Automatic;
        float intensityScale = 1.0f;
        std::optional<std::array<float, 3>> color;
    };

    std::array<Settings, localLightCount + 1> settings_{};
    int selected_{};
    int renderView_{};
    bool styleReady_{};
    double sceneLoadMs_{};
    double firstFrameMs_{};
};

}
}
