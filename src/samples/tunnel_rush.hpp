#pragma once

#include "engine/scene/scene.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace diver {

class Engine;
struct FrameInput;

namespace samples {

struct WalkCamera;

class TunnelRush {
public:
    static constexpr float entranceHalfWidth = 1.46f;
    static constexpr float entranceHeight = 2.64f;

    TunnelRush(Engine& engine, Scene& scene, float entranceZ);
    bool active() const { return active_; }
    bool atEntrance(const WalkCamera& camera) const;
    void start(Scene& scene, const WalkCamera& camera);
    void update(Scene& scene, const FrameInput& input);
    void drawHud(bool entranceNearby) const;

private:
    static constexpr std::size_t trailSpans = 16;
    static constexpr std::size_t ribbonCount = 2;

    struct TrailPoint {
        float distance;
        std::array<std::array<float, 3>, ribbonCount> emitters;
    };

    struct Obstacle {
        float distance;
        float lane;
        float sway;
        float phase;

        float laneAt(float seconds) const;
    };

    void frame(Scene& scene) const;
    void finish(Scene& scene, bool completed);
    void resetRun(Scene& scene);
    bool hitObstacle(float previousDistance, float previousLane, float previousTime) const;
    void updateObstacles(Scene& scene) const;
    void updateRider(Scene& scene);

    float entranceZ_;
    std::size_t sky_{};
    std::size_t firstObstacle_{};
    std::size_t rider_{};
    std::vector<Obstacle> obstacles_;
    Camera stationCamera_;
    Atmosphere stationAtmosphere_;
    DirectionalLight stationLight_;
    std::array<LocalLight, maxLocalLights> stationLocalLights_{};
    std::array<float, 3> launchEye_{};
    TrailPoint exhaust_{};
    std::array<TrailPoint, trailSpans + 1> trail_{};
    std::size_t trailHead_ = 0;
    std::size_t trailSize_ = 0;
    std::string launchHint_, steeringHint_;
    float time_ = 0.0f;
    float distance_ = 0.0f;
    float lane_ = 0.0f;
    float lean_ = 0.0f;
    float speed_ = 0.0f;
    float restartTime_ = 0.0f;
    float finishTime_ = 0.0f;
    bool active_ = false;
};

}
}
