#pragma once

#include "engine/engine.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace diver::samples {

class WalkJump {
public:
    float update(const FrameInput& input) {
        constexpr float duration = 1.0f;
        constexpr float height = 1.2f;
        if (!input.gameplayPaused) {
            if (remaining_ == 0.0f && input.jumpPressed) remaining_ = duration;
            remaining_ = std::max(0.0f, remaining_ - input.deltaSeconds);
        }
        const float phase = 1.0f - remaining_ / duration;
        return 4.0f * height * phase * (1.0f - phase);
    }

private:
    float remaining_{};
};

struct WalkCamera {
    float x = 3.16f;
    float y = 1.86f;
    float z = 6.54f;
    float yaw = -0.45f;
    float pitch = 0.25f;

    void update(const FrameInput& input) {
        constexpr float radiansPerMouseUnit = 0.003f;
        constexpr float fullTurn = 2.0f * std::numbers::pi_v<float>;
        constexpr float pitchLimit = std::numbers::pi_v<float> / 2.0f - 0.01f;
        yaw = std::remainder(yaw + input.lookX * radiansPerMouseUnit, fullTurn);
        pitch = std::clamp(pitch + input.lookY * radiansPerMouseUnit, -pitchLimit, pitchLimit);

        constexpr float speed = 4.0f;
        const float inputLength = std::hypot(input.moveRight, input.moveForward);
        const float step = speed * input.deltaSeconds / std::max(1.0f, inputLength);
        const float sine = std::sin(yaw);
        const float cosine = std::cos(yaw);
        x += step * (input.moveRight * cosine + input.moveForward * sine);
        z += step * (input.moveRight * sine - input.moveForward * cosine);
        y += speed * input.deltaSeconds * input.moveUp;
    }

    Mat4 view() const {
        return Mat4::rotationX(pitch) * Mat4::rotationY(yaw) *
               Mat4::translation(-x, -y, -z);
    }
};

}
