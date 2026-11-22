#include "samples/cube_demo.hpp"

#include "engine/engine.hpp"
#include "samples/walk_camera.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <stdexcept>

namespace diver::samples {
namespace {

// Separate face vertices give the cube flat colors and outward normals.
constexpr std::array cubeVertices{
    Vertex{{-1, -1,  1}, {0, 0, 1}, { 0,  0,  1}},
    Vertex{{ 1, -1,  1}, {0, 0, 1}, { 0,  0,  1}},
    Vertex{{ 1,  1,  1}, {0, 0, 1}, { 0,  0,  1}},
    Vertex{{-1,  1,  1}, {0, 0, 1}, { 0,  0,  1}},
    Vertex{{ 1, -1, -1}, {0, 0, 0.35f}, { 0,  0, -1}},
    Vertex{{-1, -1, -1}, {0, 0, 0.35f}, { 0,  0, -1}},
    Vertex{{-1,  1, -1}, {0, 0, 0.35f}, { 0,  0, -1}},
    Vertex{{ 1,  1, -1}, {0, 0, 0.35f}, { 0,  0, -1}},
    Vertex{{ 1, -1,  1}, {1, 0, 0}, { 1,  0,  0}},
    Vertex{{ 1, -1, -1}, {1, 0, 0}, { 1,  0,  0}},
    Vertex{{ 1,  1, -1}, {1, 0, 0}, { 1,  0,  0}},
    Vertex{{ 1,  1,  1}, {1, 0, 0}, { 1,  0,  0}},
    Vertex{{-1, -1, -1}, {0.35f, 0, 0}, {-1,  0,  0}},
    Vertex{{-1, -1,  1}, {0.35f, 0, 0}, {-1,  0,  0}},
    Vertex{{-1,  1,  1}, {0.35f, 0, 0}, {-1,  0,  0}},
    Vertex{{-1,  1, -1}, {0.35f, 0, 0}, {-1,  0,  0}},
    Vertex{{-1,  1,  1}, {0, 1, 0}, { 0,  1,  0}},
    Vertex{{ 1,  1,  1}, {0, 1, 0}, { 0,  1,  0}},
    Vertex{{ 1,  1, -1}, {0, 1, 0}, { 0,  1,  0}},
    Vertex{{-1,  1, -1}, {0, 1, 0}, { 0,  1,  0}},
    Vertex{{-1, -1, -1}, {0, 0.35f, 0}, { 0, -1,  0}},
    Vertex{{ 1, -1, -1}, {0, 0.35f, 0}, { 0, -1,  0}},
    Vertex{{ 1, -1,  1}, {0, 0.35f, 0}, { 0, -1,  0}},
    Vertex{{-1, -1,  1}, {0, 0.35f, 0}, { 0, -1,  0}},
};

constexpr std::array<uint32_t, 36> cubeIndices{
     0,  1,  2,  2,  3,  0,
     4,  5,  6,  6,  7,  4,
     8,  9, 10, 10, 11,  8,
    12, 13, 14, 14, 15, 12,
    16, 17, 18, 18, 19, 16,
    20, 21, 22, 22, 23, 20,
};

// The directional light has no position. This marker shows its direction from the cube.
constexpr float lightMarkerRadius = 0.18f;
constexpr std::array lightMarkerVertices{
    Vertex{{0, lightMarkerRadius, 0}, {1, 1, 1}, {0, 1, 0}},
    Vertex{{0, -lightMarkerRadius, 0}, {1, 1, 1}, {0, -1, 0}},
    Vertex{{0, 0, lightMarkerRadius}, {1, 1, 1}, {0, 0, 1}},
    Vertex{{lightMarkerRadius, 0, 0}, {1, 1, 1}, {1, 0, 0}},
    Vertex{{0, 0, -lightMarkerRadius}, {1, 1, 1}, {0, 0, -1}},
    Vertex{{-lightMarkerRadius, 0, 0}, {1, 1, 1}, {-1, 0, 0}},
};
constexpr std::array<uint32_t, 24> lightMarkerIndices{
    0, 2, 3,  0, 3, 4,  0, 4, 5,  0, 5, 2,
    1, 3, 2,  1, 4, 3,  1, 5, 4,  1, 2, 5,
};

void updateLight(float angle, DirectionalLight& light, ModelInstance& marker) {
    constexpr float orbitRadius = 1.8f;
    constexpr float height = 2.0f;
    const float x = orbitRadius * std::sin(angle);
    const float z = orbitRadius * std::cos(angle);
    light.towardLight[0] = x;
    light.towardLight[1] = height;
    light.towardLight[2] = z;
    marker.transform.position = {x, height, z};
}

bool runReference(Engine& engine, Scene& scene) {
    constexpr std::size_t warmup = 60;
    constexpr std::size_t sampleCount = 360;
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous;
    std::array<double, sampleCount> samples{};
    std::size_t presented = 0;
    FrameStats stats;
    engine.run(scene, {}, [&](const FrameStats& frame) {
        if (frame.draws != 2 || frame.triangles != 32 || frame.visibleParts != 3 ||
            frame.visibleObjects != 3 || frame.visibleMaterials != 2) {
            throw std::runtime_error("Reference scene must cull one offscreen cube and batch the visible cubes");
        }
        stats = frame;
        const auto now = Clock::now();
        if (presented >= warmup) {
            samples[presented - warmup] = std::chrono::duration<double, std::milli>(now - previous).count();
        }
        previous = now;
        return ++presented < warmup + sampleCount;
    });
    if (presented != warmup + sampleCount) {
        std::fprintf(stderr, "Reference run interrupted after %zu presented frames.\n", presented);
        return false;
    }
    std::ranges::sort(samples);
    std::printf("Reference: %zu frame intervals, %zu draws, %zu visible parts, %zu triangles, "
                "%zu texture allocation bytes. "
                "Queued-present interval p50 %.3f ms, p95 %.3f ms.\n",
                sampleCount, stats.draws, stats.visibleParts, stats.triangles, stats.textureBytes,
                samples[sampleCount / 2 - 1],
                samples[sampleCount * 95 / 100 - 1]);
    return true;
}

}

bool runCubeDemo(bool reference) {
    Engine engine(reference ? 1920 : 960, reference ? 1080 : 640);
    auto& resources = engine.resources();
    const auto cubeMesh = resources.add(MeshData{{cubeVertices.begin(), cubeVertices.end()},
                                                 {cubeIndices.begin(), cubeIndices.end()}});
    const auto markerMesh = resources.add(MeshData{{lightMarkerVertices.begin(), lightMarkerVertices.end()},
                                                   {lightMarkerIndices.begin(), lightMarkerIndices.end()}});
    const auto cubeMaterial = resources.add(MaterialData{});
    const auto markerMaterial = resources.add(MaterialData{
        .shading = Shading::Unlit, .baseColor = {1, 0.9f, 0.45f}, .baseColorTexture = {},
    });
    const auto cube = resources.add(ModelData{{{cubeMesh, cubeMaterial}}});
    const auto marker = resources.add(ModelData{{{markerMesh, markerMaterial}}});
    engine.upload(cube);
    engine.upload(marker);

    WalkCamera controller;
    Scene scene;
    scene.camera.view = controller.view();
    scene.instances.push_back({cube});
    if (reference) {
        scene.instances.push_back({cube, {.position = {0.6f, -0.35f, -2.5f}}});
        scene.instances.push_back({cube, {}, false});
        scene.instances.push_back({cube, {.position = {200, 0, 0}}});
    }
    scene.instances.push_back({marker});

    float lightAngle = 0.55f;
    updateLight(lightAngle, scene.light, scene.instances.back());
    if (reference) {
        return runReference(engine, scene);
    }

    engine.run(scene, [&](Scene& world, const FrameInput& input) {
        controller.update(input);
        world.camera.view = controller.view();
        constexpr float lightRadiansPerSecond = 0.65f;
        constexpr float fullTurn = 2.0f * std::numbers::pi_v<float>;
        lightAngle = std::remainder(lightAngle + lightRadiansPerSecond * input.deltaSeconds, fullTurn);
        updateLight(lightAngle, world.light, world.instances.back());
    });
    return true;
}

}
