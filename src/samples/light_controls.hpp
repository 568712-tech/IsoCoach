#pragma once

#include "engine/scene/scene.hpp"

#include <optional>

namespace diver::samples {

enum PumpLight : std::size_t { portWorkLight, starboardWorkLight, warningBeacon, flashlightLight, localLightCount };
static_assert(localLightCount <= maxLocalLights);

class LightControls {
public:
    void draw(const Scene& scene, float fps, bool panelOpen, bool mouseCaptured);
    void apply(Scene& scene, const std::array<float, localLightCount>& fullPower,
               float overheadFullPower) const;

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
    bool styleReady_{};
};

}
