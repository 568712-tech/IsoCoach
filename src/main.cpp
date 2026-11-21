#include "engine/engine.hpp"

#include <SDL3/SDL_main.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numbers>

namespace {

// Each face has its own vertices so the colors stay flat across its two triangles.
constexpr std::array cubeVertices{
    diver::Vertex{{-1, -1,  1}, {0, 0, 1}},
    diver::Vertex{{ 1, -1,  1}, {0, 0, 1}},
    diver::Vertex{{ 1,  1,  1}, {0, 0, 1}},
    diver::Vertex{{-1,  1,  1}, {0, 0, 1}},
    diver::Vertex{{ 1, -1, -1}, {0, 0, 0.35f}},
    diver::Vertex{{-1, -1, -1}, {0, 0, 0.35f}},
    diver::Vertex{{-1,  1, -1}, {0, 0, 0.35f}},
    diver::Vertex{{ 1,  1, -1}, {0, 0, 0.35f}},
    diver::Vertex{{ 1, -1,  1}, {1, 0, 0}},
    diver::Vertex{{ 1, -1, -1}, {1, 0, 0}},
    diver::Vertex{{ 1,  1, -1}, {1, 0, 0}},
    diver::Vertex{{ 1,  1,  1}, {1, 0, 0}},
    diver::Vertex{{-1, -1, -1}, {0.35f, 0, 0}},
    diver::Vertex{{-1, -1,  1}, {0.35f, 0, 0}},
    diver::Vertex{{-1,  1,  1}, {0.35f, 0, 0}},
    diver::Vertex{{-1,  1, -1}, {0.35f, 0, 0}},
    diver::Vertex{{-1,  1,  1}, {0, 1, 0}},
    diver::Vertex{{ 1,  1,  1}, {0, 1, 0}},
    diver::Vertex{{ 1,  1, -1}, {0, 1, 0}},
    diver::Vertex{{-1,  1, -1}, {0, 1, 0}},
    diver::Vertex{{-1, -1, -1}, {0, 0.35f, 0}},
    diver::Vertex{{ 1, -1, -1}, {0, 0.35f, 0}},
    diver::Vertex{{ 1, -1,  1}, {0, 0.35f, 0}},
    diver::Vertex{{-1, -1,  1}, {0, 0.35f, 0}},
};

constexpr std::array<uint32_t, 36> cubeIndices{
     0,  1,  2,  2,  3,  0,
     4,  5,  6,  6,  7,  4,
     8,  9, 10, 10, 11,  8,
    12, 13, 14, 14, 15, 12,
    16, 17, 18, 18, 19, 16,
    20, 21, 22, 22, 23, 20,
};

}

int main(int, char**) {
    try {
        diver::Engine engine;
        const diver::Camera camera{.view = diver::Mat4::translation(0, 0, -5.2f)};
        std::array draws{diver::MeshDraw{engine.renderer().createMesh(cubeVertices, cubeIndices)}};
        float yaw = -0.58f;
        float pitch = 0.36f;
        engine.run(camera, draws, [&](const diver::FrameInput& input) {
            constexpr float radiansPerPixel = 0.009f;
            constexpr float fullTurn = 2.0f * std::numbers::pi_v<float>;
            yaw = std::remainder(yaw + input.dragX * radiansPerPixel, fullTurn);
            pitch = std::remainder(pitch + input.dragY * radiansPerPixel, fullTurn);
            draws[0].model = diver::Mat4::rotationX(pitch) * diver::Mat4::rotationY(yaw);
        });
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Diver: %s\n", error.what());
        return 1;
    }
}
