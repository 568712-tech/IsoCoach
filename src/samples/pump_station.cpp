#include "samples/pump_station.hpp"

#include "engine/assets/cooked_model.hpp"
#include "samples/light_controls.hpp"
#include "samples/station_audio.hpp"
#include "samples/station_challenge.hpp"
#include "samples/tunnel_rush.hpp"
#include "samples/walk_camera.hpp"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace diver::samples {
namespace {

using Vec3 = std::array<float, 3>;
constexpr Vec3 white{1, 1, 1};
constexpr Vec3 inactiveLensColor{0.075f, 0.075f, 0.075f};
constexpr Vec3 statusColor{0.09f, 0.96f, 0.77f};
constexpr float turn = 2.0f * std::numbers::pi_v<float>;
constexpr float textureRepeatsPerMeter = 1.5f;
constexpr Vec3 consolePosition{0, 0.04f, 1.43f};
constexpr float standX = 5.90f;
constexpr float standZ = 1.52f;
constexpr float fixtureY = 2.80f;
constexpr Vec3 beaconPosition{0.0f, 2.07f, 1.30f};
constexpr float roomHalfWidth = 7.16f;
constexpr float roomHeight = 4.52f;
constexpr float roomBack = -4.35f;
constexpr float roomEntry = 8.48f;
constexpr float ceilingLightY = 4.12f;
constexpr std::array ceilingTubeOffsets{-0.091f, 0.091f};
constexpr std::array ceilingFixtureDepths{-2.08f, 2.08f};
constexpr std::size_t ceilingLight = rearCeilingLight;
constexpr std::size_t pedestalLight = localLightCount;
static_assert(ceilingLight + ceilingFixtureDepths.size() == pedestalLight);
static_assert(pedestalLight < maxLocalLights);
constexpr std::array pulseZones{PulseZone::Left, PulseZone::Right};
constexpr float pedestalLensHeight = 0.96f;
constexpr float pedestalClearance = 0.28f;
constexpr std::array pumpTransforms{
    Transform{.position = {-3.45f,0.03f,-0.42f}},
    Transform{.position = {3.42f,0.03f,-0.55f}, .scale = {1.06f,1.06f,1.19f}},
};

constexpr Vec3 pedestalPosition(PulseZone zone) {
    auto position = StationChallenge::zoneCenter(zone);
    const float side = zone == PulseZone::Left ? -1.0f : 1.0f;
    position[0] += side * 1.30f;
    position[1] = 0.03f;
    return position;
}

Vertex vertex(Vec3 p, Vec3 normal, Vec3 color = white) {
    return {{p[0], p[1], p[2]}, {color[0], color[1], color[2]},
            {normal[0], normal[1], normal[2]}};
}

Vec3 direction(Vec3 from, Vec3 to) {
    const Vec3 delta{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
    const float length = std::hypot(delta[0], delta[1], delta[2]);
    return {delta[0] / length, delta[1] / length, delta[2] / length};
}

float dot(Vec3 a, Vec3 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

void quad(MeshData& mesh, const std::array<Vec3, 4>& points, Vec3 normal, Vec3 color = white) {
    const auto first = static_cast<uint32_t>(mesh.vertices.size());
    const auto right = direction(points[0], points[1]);
    const auto up = direction(points[0], points[3]);
    for (const auto& point : points) {
        auto v = vertex(point, normal, color);
        v.uv[0] = dot(point, right) * textureRepeatsPerMeter;
        v.uv[1] = -dot(point, up) * textureRepeatsPerMeter;
        std::copy(right.begin(), right.end(), v.tangent);
        v.tangent[3] = -1.0f;
        mesh.vertices.push_back(v);
    }
    mesh.indices.insert(mesh.indices.end(),
                        {first, first + 1, first + 2, first, first + 2, first + 3});
}

void box(MeshData& mesh, Vec3 center, Vec3 half, Vec3 color = white, float roll = 0.0f) {
    constexpr std::array<Vec3, 8> corners{{
        {-1,-1, 1}, {1,-1, 1}, {1,1, 1}, {-1,1, 1},
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
    }};
    constexpr std::array<std::array<int, 4>, 6> faces{{
        {0,1,2,3}, {5,4,7,6}, {1,5,6,2}, {4,0,3,7}, {3,2,6,7}, {4,5,1,0},
    }};
    constexpr std::array<Vec3, 6> normals{{
        {0,0,1}, {0,0,-1}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0},
    }};
    const float cosine = std::cos(roll);
    const float sine = std::sin(roll);
    const auto rotate = [cosine, sine](Vec3 p) -> Vec3 {
        return {cosine * p[0] - sine * p[1], sine * p[0] + cosine * p[1], p[2]};
    };
    const float bevel = std::min(0.035f, 0.16f * *std::ranges::min_element(half));
    const auto point = [&](Vec3 signs, Vec3 outer) {
        Vec3 p;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            p[axis] = signs[axis] * (half[axis] - bevel * (1.0f - outer[axis]));
        }
        p = rotate(p);
        for (std::size_t axis = 0; axis < 3; ++axis) p[axis] += center[axis];
        return p;
    };
    for (std::size_t face = 0; face < faces.size(); ++face) {
        const auto& n = normals[face];
        const Vec3 outer{std::abs(n[0]), std::abs(n[1]), std::abs(n[2])};
        std::array<Vec3, 4> points{};
        for (std::size_t i = 0; i < points.size(); ++i) {
            points[i] = point(corners[faces[face][i]], outer);
        }
        quad(mesh, points, rotate(n), color);
        for (std::size_t edge = 0; edge < points.size(); ++edge) {
            const auto next = (edge + 1) % points.size();
            const auto& a = corners[faces[face][edge]];
            const auto& b = corners[faces[face][next]];
            Vec3 adjacent{};
            for (std::size_t axis = 0; axis < 3; ++axis) {
                if (outer[axis] == 0 && a[axis] == b[axis]) adjacent[axis] = a[axis];
            }
            if (dot(adjacent, {1,2,3}) < dot(n, {1,2,3})) continue;
            const Vec3 adjacentOuter{std::abs(adjacent[0]), std::abs(adjacent[1]), std::abs(adjacent[2])};
            quad(mesh, {{points[next], points[edge], point(a, adjacentOuter), point(b, adjacentOuter)}},
                 rotate({n[0] + adjacent[0], n[1] + adjacent[1], n[2] + adjacent[2]}), color);
        }
    }
    for (const auto& corner : corners) {
        auto a = point(corner, {1,0,0});
        auto b = point(corner, {0,1,0});
        auto c = point(corner, {0,0,1});
        if (corner[0] * corner[1] * corner[2] < 0) std::swap(b, c);
        const auto tangent = direction(a, b);
        const auto normal = direction({}, rotate(corner));
        const auto up = cross(normal, tangent);
        const auto first = static_cast<uint32_t>(mesh.vertices.size());
        for (const auto& p : {a, b, c}) {
            auto v = vertex(p, normal, color);
            v.uv[0] = dot(p, tangent) * textureRepeatsPerMeter;
            v.uv[1] = -dot(p, up) * textureRepeatsPerMeter;
            std::copy(tangent.begin(), tangent.end(), v.tangent);
            v.tangent[3] = -1.0f;
            mesh.vertices.push_back(v);
        }
        mesh.indices.insert(mesh.indices.end(), {first, first + 1, first + 2});
    }
}

struct ProfilePoint {
    float depth;
    float radius;
};

enum class Axis { Forward, Up, Right };

// Revolve a cross-section, splitting the UV seam and the profile bends.
void lathe(MeshData& mesh, Vec3 center, std::initializer_list<ProfilePoint> profile,
           Axis axis = Axis::Forward, uint32_t sides = 48, bool smoothShoulders = false) {
    const auto orient = [axis](Vec3 p) -> Vec3 {
        if (axis == Axis::Up) return {p[0], p[2], -p[1]};
        if (axis == Axis::Right) return {p[2], p[1], -p[0]};
        return p;
    };
    const auto widest = std::ranges::max_element(profile, {}, &ProfilePoint::radius);
    const float repeats = std::max(1.0f, std::round(turn * widest->radius * textureRepeatsPerMeter));
    float distance = 0.0f;
    for (auto start = profile.begin(); start + 1 != profile.end(); ++start) {
        const auto [z0, r0] = *start;
        const auto [z1, r1] = *(start + 1);
        const float endDistance = distance + std::hypot(z1 - z0, r1 - r0);
        const auto first = static_cast<uint32_t>(mesh.vertices.size());
        for (uint32_t side = 0; side <= sides; ++side) {
            const float fraction = static_cast<float>(side) / static_cast<float>(sides);
            const float angle = side == sides ? 0.0f : turn * fraction;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const bool cap = z0 == z1;
            const auto tangent = orient(cap ? Vec3{1,0,0} : Vec3{-s,c,0});
            const float segmentR = (z1 - z0) / (endDistance - distance);
            const float segmentZ = (r0 - r1) / (endDistance - distance);
            for (const bool end : {false, true}) {
                const auto& point = end ? *(start + 1) : *start;
                float nr = segmentR, nz = segmentZ;
                if (smoothShoulders && !cap && (end ? start + 2 != profile.end() : start != profile.begin())) {
                    const auto& neighbor = end ? *(start + 2) : *(start - 1);
                    const float dr = end ? point.radius - neighbor.radius : neighbor.radius - point.radius;
                    const float dz = end ? neighbor.depth - point.depth : point.depth - neighbor.depth;
                    const float length = std::hypot(dr, dz);
                    // Keep the machined corners and smooth only the shallow profile transitions.
                    if (dz != 0 && (nr * dz + nz * dr) > 0.82f * length) {
                        nr += dz / length;
                        nz += dr / length;
                    }
                }
                const auto normal = orient({nr * c, nr * s, nz});
                const Vec3 local{point.radius * c, point.radius * s, point.depth};
                const auto p = orient(local);
                auto v = vertex({p[0] + center[0], p[1] + center[1], p[2] + center[2]}, normal);
                v.uv[0] = cap ? local[0] * textureRepeatsPerMeter : repeats * fraction;
                v.uv[1] = (cap ? local[1] : (end ? endDistance : distance)) * textureRepeatsPerMeter;
                std::copy(tangent.begin(), tangent.end(), v.tangent);
                v.tangent[3] = cap && r0 < r1 ? -1.0f : 1.0f;
                mesh.vertices.push_back(v);
            }
        }
        for (uint32_t side = 0; side < sides; ++side) {
            const auto a = first + 2 * side;
            const auto b = a + 2;
            if (r0 > 0) {
                mesh.indices.insert(mesh.indices.end(), {a, b, b + 1});
            }
            if (r1 > 0) {
                mesh.indices.insert(mesh.indices.end(), {a, b + 1, a + 1});
            }
        }
        distance = endDistance;
    }
}

void bolt(MeshData& washers, MeshData& heads, Vec3 center, Axis axis, float size) {
    lathe(washers, center, {{0,0.96f * size}, {0.12f * size,size}, {0.23f * size,size},
                            {0.29f * size,0.89f * size}, {0.29f * size,0}}, axis, 20);
    lathe(heads, center, {{0.23f * size,0.66f * size}, {0.35f * size,0.78f * size},
                          {0.76f * size,0.78f * size}, {0.92f * size,0.61f * size},
                          {0.92f * size,0}}, axis, 6);
}

// Pixel bounds in room-placards.png. Let the cooker generate mipmaps for the printed signs.
struct Placard {
    float left, top, right, bottom;
};

constexpr Placard stationSign{16,16,1008,336};
constexpr Placard consoleFace{16,368,1008,772};
constexpr Placard accessSign{16,804,488,1008};
constexpr Placard hazardSign{520,804,1008,1008};

void placard(MeshData& mesh, const std::array<Vec3, 4>& points, Vec3 normal, Placard print) {
    quad(mesh, points, normal);
    const std::array uv{
        std::array{print.left + 0.5f, print.bottom - 0.5f},
        std::array{print.right - 0.5f, print.bottom - 0.5f},
        std::array{print.right - 0.5f, print.top + 0.5f},
        std::array{print.left + 0.5f, print.top + 0.5f},
    };
    for (std::size_t i = 0; i < uv.size(); ++i) {
        auto& v = mesh.vertices[mesh.vertices.size() - uv.size() + i];
        v.uv[0] = uv[i][0] / 1024.0f;
        v.uv[1] = uv[i][1] / 1024.0f;
    }
}

struct Materials {
    MaterialResource deck;
    MaterialResource concrete;
    MaterialResource enamel;
    MaterialResource casing;
    MaterialResource metal;
    MaterialResource safety;
    MaterialResource lens;
    MaterialResource placards;
};

ModelResource upload(Engine& engine, std::initializer_list<ModelPart> parts) {
    const auto model = engine.resources().add(ModelData{{parts.begin(), parts.end()}});
    engine.upload(model);
    return model;
}

std::array<ModelResource, 2> buildPulseZone(Engine& engine) {
    constexpr float radius = StationChallenge::zoneRadius;
    MeshData rim, lights;
    lathe(rim, {}, {{-0.021f,radius - 0.015f}, {0.004f,radius}, {0.018f,radius},
                    {0.036f,radius - 0.028f}, {0.036f,radius - 0.074f},
                    {0.026f,radius - 0.090f}, {0.026f,radius - 0.150f},
                    {0.036f,radius - 0.166f}, {0.036f,radius - 0.193f},
                    {-0.021f,radius - 0.222f}}, Axis::Up, 64);
    lathe(lights, {}, {{0.028f,radius - 0.095f}, {0.028f,radius - 0.145f}}, Axis::Up, 64);

    const auto tickPoint = [](float angle, float distance) -> Vec3 {
        return {distance * std::cos(angle), -0.010f, -distance * std::sin(angle)};
    };
    constexpr int tickCount = 12;
    for (int i = 0; i < tickCount; ++i) {
        const float angle = turn * static_cast<float>(i) / tickCount;
        const float a = angle - 0.072f;
        const float b = angle + 0.072f;
        quad(lights, {{tickPoint(a, radius - 0.24f), tickPoint(b, radius - 0.24f),
                       tickPoint(b, radius - 0.30f), tickPoint(a, radius - 0.30f)}},
             {0,1,0}, {0.62f,0.62f,0.62f});
    }

    auto& r = engine.resources();
    const auto steel = r.add(MaterialData{
        .shading = Shading::MetallicRoughness, .baseColor = {0.54f,0.60f,0.66f},
        .metallic = 0.78f, .roughness = 0.23f, .emissive = {0.042f,0.050f,0.060f},
    });
    const auto led = r.add(MaterialData{Shading::Unlit});
    return {upload(engine, {{r.add(std::move(rim)), steel}}),
            upload(engine, {{r.add(std::move(lights)), led}})};
}

std::array<ModelResource, 2> buildPulsePedestal(Engine& engine, const Materials& materials) {
    MeshData housing, lens;
    lathe(housing, {}, {{0,0}, {0,0.176f}, {0.046f,0.176f}, {0.076f,0.137f}, {0.076f,0.072f},
                        {0.80f,0.055f}, {0.86f,0.108f}, {0.91f,0.108f}, {0.91f,0}}, Axis::Up, 32);
    lathe(housing, {}, {{1.01f,0}, {1.01f,0.112f}, {1.044f,0.110f}, {1.062f,0.082f},
                        {1.062f,0}}, Axis::Up, 32);
    lathe(lens, {}, {{0.907f,0.083f}, {0.925f,0.101f}, {0.996f,0.101f}, {1.015f,0.083f}},
          Axis::Up, 24);
    for (auto& v : lens.vertices) {
        const float shade = v.position[1] > pedestalLensHeight ? 1.0f : 0.72f;
        std::fill_n(v.color, 3, shade);
    }

    auto& r = engine.resources();
    return {upload(engine, {{r.add(std::move(housing)), materials.metal}}),
            upload(engine, {{r.add(std::move(lens)), r.add(MaterialData{Shading::Unlit})}})};
}

struct StationAssets {
    ModelResource pump;
    Materials materials;
};

ModelResource buildPump(Engine& engine, MaterialResource castMaterial, MaterialResource flangeMaterial,
                        MaterialResource bandMaterial, MaterialResource mountMaterial,
                        MaterialResource footingMaterial, MaterialResource fastenerMaterial) {
    MeshData casting, flanges, bands, mount, foundation, fasteners;
    constexpr Vec3 bore{0,1.56f,0};
    constexpr Vec3 outlet{0,0,-1.05f};
    constexpr int shellSides = 112;
    lathe(casting, bore, {{-1.17f,0}, {-1.17f,0.91f}, {-1.15f,1.00f}, {-1.10f,1.09f},
                          {-1.04f,1.15f}, {-0.96f,1.186f}, {-0.90f,1.19f}, {0.47f,1.19f},
                          {0.56f,1.187f}, {0.64f,1.162f}, {0.71f,1.118f}, {0.78f,1.06f}},
          Axis::Forward, shellSides, true);
    lathe(casting, outlet, {{2.28f,0.49f}, {3.43f,0.49f}, {3.51f,0.484f}, {3.57f,0.465f},
                            {3.64f,0.425f}, {3.68f,0.394f}}, Axis::Up, 72, true);
    for (float y : {2.50f, 3.27f}) {
        lathe(flanges, {0,y,-1.05f}, {{0,0.485f}, {0,0.528f}, {0.026f,0.577f}, {0.043f,0.58f},
                                    {0.139f,0.58f}, {0.164f,0.567f}, {0.180f,0.544f},
                                    {0.180f,0.485f}}, Axis::Up, 72);
        lathe(mount, {0,y,-1.05f}, {{0.079f,0.578f}, {0.084f,0.582f}, {0.102f,0.582f},
                                  {0.107f,0.578f}}, Axis::Up, 72);
        for (int i = 0; i < 8; ++i) {
            const float a = turn * (static_cast<float>(i) + 0.5f) / 8.0f;
            bolt(flanges, fasteners, {0.537f * std::cos(a), y + 0.177f, -1.05f + 0.537f * std::sin(a)},
                 Axis::Up, 0.043f);
        }
    }
    lathe(bands, outlet, {{2.82f,0.489f}, {2.83f,0.498f}, {2.96f,0.498f}, {2.97f,0.489f}}, Axis::Up, 72);
    lathe(flanges, bore, {{0.57f,1.177f}, {0.59f,1.23f}, {0.64f,1.278f}, {0.67f,1.28f},
                          {0.887f,1.28f}, {0.93f,1.272f}, {0.987f,1.224f}, {1.00f,1.208f},
                          {1.00f,1.015f}, {0.987f,0.991f}, {0.951f,0.953f}, {0.925f,0.94f},
                          {0.79f,0.94f}}, Axis::Forward, shellSides, true);
    lathe(bands, bore, {{0.916f,1.269f}, {0.929f,1.274f}, {0.977f,1.244f}, {1.007f,1.214f},
                       {1.007f,1.145f}, {1.000f,1.141f}}, Axis::Forward, shellSides);
    const auto bowlStart = mount.vertices.size();
    lathe(mount, bore, {{0.80f,1.04f}, {0.80f,0.94f}, {0.774f,0.89f}, {0.732f,0.83f},
                        {0.702f,0.74f}, {0.684f,0.58f}, {0.68f,0.30f}, {0.68f,0}},
          Axis::Forward, shellSides, true);
    for (std::size_t i = bowlStart; i < mount.vertices.size(); ++i) {
        auto& v = mount.vertices[i];
        const float radius = std::hypot(v.position[0], v.position[1] - bore[1]);
        std::fill_n(v.color, 3, std::lerp(0.46f, 0.86f, radius));
    }
    lathe(flanges, bore, {{0.679f,0.35f}, {0.689f,0.345f}, {0.692f,0.336f}, {0.679f,0.331f}},
          Axis::Forward, 64);
    lathe(flanges, bore, {{0.75f,0.915f}, {0.785f,0.916f}, {0.811f,0.913f}, {0.814f,0.905f},
                          {0.796f,0.899f}, {0.78f,0.899f}}, Axis::Forward, shellSides);
    lathe(mount, bore, {{0.762f,1.238f}, {0.768f,1.282f}, {0.785f,1.283f}, {0.791f,1.238f}},
          Axis::Forward, shellSides);
    lathe(flanges, bore, {{0.984f,1.030f}, {1.001f,1.034f}, {1.005f,1.028f}, {1.003f,1.022f}},
          Axis::Forward, shellSides);
    for (int i = 0; i < 12; ++i) {
        const float a = turn * static_cast<float>(i) / 12.0f;
        bolt(flanges, fasteners, {1.178f * std::cos(a), 1.56f + 1.178f * std::sin(a), 1.007f},
             Axis::Forward, 0.055f);
    }

    box(foundation, {0,0.145f,0}, {1.97f,0.145f,1.68f});
    for (float side : {-1.0f, 1.0f}) {
        box(mount, {side * 1.10f,0.47f,0.12f}, {0.25f,0.22f,1.06f});
        box(flanges, {side * 1.10f,0.33f,1.25f}, {0.34f,0.068f,0.17f});
        box(flanges, {side * 1.10f,0.33f,-0.99f}, {0.34f,0.068f,0.17f});
        for (float z : {-0.97f, 1.25f}) {
            for (float x : {0.82f, 1.38f}) {
                bolt(flanges, fasteners, {side * x,0.398f,z}, Axis::Up, 0.061f);
            }
        }
        for (int fin = 0; fin < 6; ++fin) {
            const float z = -0.94f + 0.23f * static_cast<float>(fin);
            box(casting, {side * 1.195f,1.25f,z}, {0.265f,0.205f,0.037f}, white, side * 0.20f);
        }
        box(casting, {side * 1.18f,1.19f,-0.36f}, {0.285f,0.074f,0.69f});
        box(mount, {side * 1.17f,0.83f,0.04f}, {0.16f,0.22f,0.52f}, white, side * 0.23f);
    }
    // The terminal cover and cable glands sit on the cast housing between the neck and front flange.
    box(casting, {0.53f,2.56f,-0.04f}, {0.32f,0.17f,0.38f}, white, -0.35f);
    box(mount, {0.60f,2.69f,-0.04f}, {0.33f,0.036f,0.39f}, white, -0.35f);
    for (float z : {-0.20f, 0.08f}) {
        lathe(fasteners, {0.81f,2.64f,z - 0.36f},
              {{0,0.051f}, {0.017f,0.071f}, {0.060f,0.071f}, {0.083f,0.041f}, {0.085f,0}},
              Axis::Forward, 12);
    }

    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(casting)), castMaterial}, {r.add(std::move(flanges)), flangeMaterial},
                           {r.add(std::move(bands)), bandMaterial}, {r.add(std::move(mount)), mountMaterial},
                           {r.add(std::move(foundation)), footingMaterial},
                           {r.add(std::move(fasteners)), fastenerMaterial}});
}

void loadStationBindings(Engine& engine) {
    const char* overridePath = SDL_getenv("DIVER_STATION_DATA");
    const std::unique_ptr<char, decltype(&SDL_free)> defaultPath(
        overridePath && *overridePath ? nullptr : SDL_GetPrefPath("Diver", "Pump Station"), SDL_free);
    const char* directory = defaultPath ? defaultPath.get() : overridePath;
    if (!directory || !*directory) return;
    const auto path = std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(directory))) /
        "controls.cfg";
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
        std::istringstream entry(line);
        std::string action, key;
        if (!(entry >> action) || action.front() == '#') continue;
        if (action == "flashlight") continue; // Ignore retired bindings in existing configs.
        std::getline(entry >> std::ws, key);
        if (const auto end = key.find_last_not_of(" \t\r"); end != std::string::npos) key.resize(end + 1);
        const auto found = std::ranges::find(inputActionNames, action);
        if (found == inputActionNames.end() ||
            !engine.bind(static_cast<InputAction>(found - inputActionNames.begin()), key)) {
            SDL_Log("Invalid station binding: %s %s", action.c_str(), key.c_str());
        }
    }
}

std::filesystem::path assetDirectory() {
    const char* base = SDL_GetBasePath();
    if (!base) throw std::runtime_error("Cannot locate the executable's asset directory");
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(base))) / "assets";
}

StationAssets loadStationAssets(Engine& engine) {
    auto& r = engine.resources();
    std::vector<std::string> paths;
    const auto asset = loadCookedModel(r, assetDirectory() / "pump_station.diver", &paths);
    const auto& parts = r.get(asset).parts;

    const auto material = [&](std::string_view path) {
        const auto found = std::ranges::find(paths, path);
        if (found == paths.end()) throw std::runtime_error("Missing station material " + std::string(path));
        return parts[static_cast<std::size_t>(found - paths.begin())].material;
    };
    const auto tinted = [&](MaterialResource surface, Vec3 color) {
        auto data = r.get(surface);
        data.baseColor = color;
        return r.add(std::move(data));
    };
    const auto flange = material("/Pump Assembly/Machined Flanges");
    const auto safety = material("/Pump Assembly/Safety Bands");
    const auto concrete = material("/Pump Assembly/Concrete Foundation");
    const auto pump = buildPump(engine, material("/Pump Assembly/Teal Pump Casing"), flange, safety,
                                material("/Pump Assembly/Pump Mount"), concrete,
                                material("/Pump Assembly/Fasteners"));
    const auto enamel = material("/Station Surfaces/Powder-Coated Steel");
    auto diffuser = r.get(material("/Station Surfaces/Prismatic Diffuser"));
    diffuser.emissiveStrength = 2.05f;
    const auto lens = r.add(std::move(diffuser));
    return {pump, {
        material("/Station Surfaces/Diamond-Tread Deck"),
        concrete,
        enamel,
        tinted(enamel, {0.23f, 0.86f, 0.77f}),
        flange,
        safety,
        lens,
        material("/Station Surfaces/Printed Placards"),
    }};
}

constexpr uint32_t deckRows = 48;

// Retain broad grounding under the machinery without baking black contact lines into the tread.
MeshData deckSurface(float x, float tone, uint32_t firstRow, uint32_t rowCount) {
    const auto contact = [](Vec3 p, Vec3 object, float halfX, float halfZ) {
        const float dx = std::max(0.0f, std::abs(p[0] - object[0]) - halfX);
        const float dz = std::max(0.0f, std::abs(p[2] - object[2]) - halfZ);
        const float distance = std::hypot(dx, dz);
        return 1.0f - 0.32f * std::exp(-3.8f * distance) - 0.07f * std::exp(-13.0f * distance);
    };
    constexpr uint32_t columns = 12;
    constexpr uint32_t stride = columns + 1;
    MeshData mesh;
    mesh.vertices.reserve((rowCount + 1) * stride);
    mesh.indices.reserve(rowCount * columns * 6);
    for (uint32_t row = firstRow; row <= firstRow + rowCount; ++row) {
        const float z = 4.32f - 8.58f * static_cast<float>(row) / deckRows;
        for (uint32_t column = 0; column <= columns; ++column) {
            const Vec3 p{x - 0.985f + 1.97f * static_cast<float>(column) / columns, 0.03f, z};
            float shade = tone * contact(p, consolePosition, 0.94f, 0.64f);
            for (const auto& pump : pumpTransforms) {
                shade *= contact(p, pump.position, 1.97f * pump.scale[0], 1.68f * pump.scale[2]);
            }
            auto v = vertex(p, {0,1,0}, {shade,shade,shade});
            v.uv[0] = p[0] * textureRepeatsPerMeter * 0.55f;
            v.uv[1] = p[2] * textureRepeatsPerMeter * 0.55f;
            v.tangent[0] = 1.0f;
            v.tangent[3] = -1.0f;
            mesh.vertices.push_back(v);
        }
    }
    for (uint32_t row = 0; row < rowCount; ++row) {
        for (uint32_t column = 0; column < columns; ++column) {
            const uint32_t a = row * stride + column;
            mesh.indices.insert(mesh.indices.end(), {a, a + 1, a + stride + 1, a, a + stride + 1, a + stride});
        }
    }
    return mesh;
}

ModelResource buildStation(Engine& engine, const Materials& m, bool tunnelEntrance) {
    auto& r = engine.resources();
    ModelData station;
    MeshData deck, concrete, panels, metal, safety, ink;
    box(concrete, {0,-0.46f,0}, {7.4f,0.27f,4.55f}, {0.63f,0.72f,0.80f});
    box(concrete, {0,-0.21f,0}, {7.15f,0.20f,4.4f});
    box(panels, {0,-0.18f,4.4f}, {7.17f,0.05f,0.05f}, {0.26f,0.36f,0.46f});
    box(safety, {0,-0.18f,4.46f}, {6.78f,0.026f,0.025f});
    // Submit the tread before the slabs. Section bounds let each tread cull its own view and lights.
    constexpr uint32_t sectionRows = deckRows / 4;
    for (int tile = -3; tile <= 3; ++tile) {
        const float x = static_cast<float>(tile) * 2.0f;
        const float tone = tile % 2 == 0 ? 0.83f : 0.70f;
        for (uint32_t row = 0; row < deckRows; row += sectionRows) {
            station.parts.push_back({r.add(deckSurface(x, tone, row, sectionRows)), m.deck});
        }
        box(deck, {x,-0.0015f,0.03f}, {0.985f,0.0285f,4.29f}, {tone,tone,tone});
        if (tile < 3) {
            // The plate joint has a shallow backing below the tread.
            box(deck, {x + 1.0f,0.011f,0.03f}, {0.020f,0.013f,4.29f}, {0.66f,0.66f,0.66f});
        }
        for (float offset : {-0.91f, 0.91f}) {
            for (float z : {-4.15f, -2.15f, -0.15f, 1.85f, 4.21f}) {
                bolt(metal, panels, {x + offset,0.029f,z}, Axis::Up, 0.019f);
            }
        }
    }
    // The dense tread scan spans a larger patch than the other surface textures.
    for (auto& v : deck.vertices) {
        v.uv[0] *= 0.55f;
        v.uv[1] *= 0.55f;
    }
    for (float side : {-1.0f, 1.0f}) {
        const float x = side * 6.86f;
        box(concrete, {x,0.06f,-0.24f}, {0.19f,0.06f,4.17f}, {0.52f,0.64f,0.71f});
        box(metal, {x,0.75f,-0.28f}, {0.035f,0.032f,3.8f});
        box(safety, {x,1.14f,-0.28f}, {0.046f,0.04f,3.8f});
        for (float z : {-4.0f, -1.55f, 0.9f, 3.5f}) {
            box(metal, {x,0.61f,z}, {0.055f,0.54f,0.055f});
            box(metal, {x,0.13f,z}, {0.13f,0.035f,0.13f}, {0.48f,0.57f,0.60f});
            box(panels, {x,0.76f,z}, {0.064f,0.058f,0.069f});
            for (float dx : {-0.089f, 0.089f}) {
                for (float dz : {-0.086f, 0.086f}) {
                    bolt(metal, panels, {x + dx,0.163f,z + dz}, Axis::Up, 0.025f);
                }
            }
        }
        for (int stripe = 0; stripe < 8; ++stripe) {
            const float xStripe = side * (1.14f + 0.64f * static_cast<float>(stripe));
            box(safety, {xStripe,0.033f,3.38f}, {0.21f,0.008f,0.045f});
        }
    }

    for (float x : {-5.75f, 5.75f}) {
        box(panels, {x,2.57f,-4.12f}, {0.72f,0.51f,0.17f}, {0.49f,0.51f,0.49f});
        box(metal, {x,2.57f,-3.93f}, {0.68f,0.47f,0.06f}, {0.50f,0.62f,0.67f});
        box(panels, {x,2.57f,-3.86f}, {0.59f,0.39f,0.02f}, {0.23f,0.32f,0.44f});
        for (int slat = -2; slat <= 2; ++slat) {
            const float y = 2.57f + 0.14f * static_cast<float>(slat);
            box(metal, {x,y,-3.82f}, {0.54f,0.023f,0.034f}, {0.60f,0.71f,0.75f});
            box(metal, {x,y - 0.025f,-3.788f}, {0.54f,0.018f,0.008f}, {0.42f,0.52f,0.55f});
        }
        for (float dx : {-0.635f, 0.635f}) {
            for (float dy : {-0.43f, 0.43f}) {
                bolt(metal, panels, {x + dx,2.57f + dy,-3.869f}, Axis::Forward, 0.023f);
            }
        }
        box(safety, {x,3.00f,-3.86f}, {0.68f,0.025f,0.025f});
    }
    const float signCenter = tunnelEntrance ? 3.48f : 2.75f;
    const float signHalfHeight = tunnelEntrance ? 0.55f : 0.76f;
    const float signHalfWidth = tunnelEntrance ? 1.64f : 2.29f;
    const float signTop = signCenter + signHalfHeight;
    const float signBottom = signCenter - signHalfHeight;
    box(panels, {0,signCenter,-3.88f}, {signHalfWidth,signHalfHeight,0.13f}, {0.18f,0.28f,0.36f});
    box(metal, {0,signTop - 0.03f,-3.73f}, {signHalfWidth,0.025f,0.035f});
    const float inkHalfWidth = signHalfWidth - 0.06f;
    placard(ink, {{{-inkHalfWidth,signBottom + 0.04f,-3.747f}, {inkHalfWidth,signBottom + 0.04f,-3.747f},
                   {inkHalfWidth,signTop - 0.04f,-3.747f}, {-inkHalfWidth,signTop - 0.04f,-3.747f}}}, {0,0,1}, stationSign);
    station.parts.insert(station.parts.end(), {
        {r.add(std::move(deck)), m.deck}, {r.add(std::move(concrete)), m.concrete},
        {r.add(std::move(panels)), m.enamel}, {r.add(std::move(metal)), m.metal},
        {r.add(std::move(safety)), m.safety}, {r.add(std::move(ink)), m.placards},
    });
    const auto model = r.add(std::move(station));
    engine.upload(model);
    return model;
}

ModelResource buildRoom(Engine& engine, const Materials& m, bool tunnelEntrance) {
    MeshData concrete, housings, hardware, signs;
    const float depth = (roomEntry - roomBack) / 2.0f;
    const float middle = (roomBack + roomEntry) / 2.0f;
    constexpr float shellOverlap = 0.08f;
    const auto wall = [&](Vec3 left, Vec3 right, Vec3 inward, int columns) {
        constexpr float reveal = 0.018f;
        constexpr float panelDepth = 0.038f;
        constexpr std::array rowHeights{0.0f, 0.98f, 2.76f, roomHeight};
        constexpr std::array panelColors{Vec3{0.46f, 0.64f, 0.56f}, Vec3{1.17f, 1.14f, 1.02f},
                                         Vec3{1.13f, 1.10f, 0.99f}};
        constexpr std::array shadeFactors{1.00f, 0.94f, 1.02f, 0.97f, 0.95f};
        const auto along = direction(left, right);
        const float width = std::hypot(right[0] - left[0], right[2] - left[2]);
        const float panelWidth = width / static_cast<float>(columns);
        const auto point = [&](float u, float y, float inset) -> Vec3 {
            return {left[0] + along[0] * u - inward[0] * inset, y,
                    left[2] + along[2] * u - inward[2] * inset};
        };
        // Keep the finished faces at the original wall plane so fixtures sit flush.
        for (std::size_t row = 0; row < panelColors.size(); ++row) {
            const float bottom = rowHeights[row];
            const float top = rowHeights[row + 1];
            // Closed, slightly recessed joints give the seams a distinct material response.
            constexpr float jointInset = 0.004f;
            const float sealBottom = row == 0 ? bottom - shellOverlap : bottom;
            const float sealTop = row + 1 == panelColors.size() ? top + shellOverlap : top;
            auto seal = panelColors[row];
            for (auto& channel : seal) channel *= 0.76f;
            quad(concrete, {{point(-shellOverlap, sealBottom, jointInset),
                             point(width + shellOverlap, sealBottom, jointInset),
                             point(width + shellOverlap, sealTop, jointInset),
                             point(-shellOverlap, sealTop, jointInset)}}, inward, seal);
            for (int column = 0; column < columns; ++column) {
                const float u = (static_cast<float>(column) + 0.5f) * panelWidth;
                const float halfWidth = (panelWidth - reveal) * 0.5f;
                const Vec3 half{std::abs(along[0]) * halfWidth + std::abs(inward[0]) * panelDepth,
                                (top - bottom - reveal) * 0.5f,
                                std::abs(along[2]) * halfWidth + std::abs(inward[2]) * panelDepth};
                auto color = panelColors[row];
                const float shade = shadeFactors[(static_cast<std::size_t>(column) + row * 2) % shadeFactors.size()];
                for (auto& channel : color) channel *= shade;
                box(concrete, point(u, (top + bottom) * 0.5f, panelDepth), half, color);
            }
        }
    };
    if (tunnelEntrance) {
        constexpr float width = TunnelRush::entranceHalfWidth + shellOverlap;
        constexpr float header = (roomHeight - TunnelRush::entranceHeight) / 2.0f;
        wall({-roomHalfWidth,0,roomBack}, {-width,0,roomBack}, {0,0,1}, 2);
        wall({width,0,roomBack}, {roomHalfWidth,0,roomBack}, {0,0,1}, 2);
        box(concrete, {0,TunnelRush::entranceHeight + header,roomBack - 0.038f},
            {width + shellOverlap,header,0.038f}, {1.13f,1.10f,0.99f});
    } else {
        wall({-roomHalfWidth,0,roomBack}, {roomHalfWidth,0,roomBack}, {0,0,1}, 4);
    }
    wall({roomHalfWidth,0,roomEntry}, {-roomHalfWidth,0,roomEntry}, {0,0,-1}, 4);
    wall({-roomHalfWidth,0,roomEntry}, {-roomHalfWidth,0,roomBack}, {1,0,0}, 3);
    wall({roomHalfWidth,0,roomBack}, {roomHalfWidth,0,roomEntry}, {-1,0,0}, 3);

    box(concrete, {0,-0.15f,middle}, {roomHalfWidth + shellOverlap,0.15f,depth + shellOverlap}, {0.62f,0.63f,0.57f});
    box(concrete, {0,roomHeight + 0.16f,middle}, {roomHalfWidth + shellOverlap,0.16f,depth + shellOverlap},
        {0.76f,0.77f,0.69f});
    box(hardware, {0,0.017f,4.40f}, {roomHalfWidth,0.018f,0.076f}, {0.46f,0.48f,0.43f});
    for (float z : {roomBack + 0.12f, -0.6f, 3.65f, roomEntry - 0.12f}) {
        box(concrete, {0,4.37f,z}, {roomHalfWidth,0.15f,0.145f}, {0.66f,0.67f,0.60f});
        for (float side : {-1.0f, 1.0f}) {
            box(concrete, {side * (roomHalfWidth - 0.10f),2.24f,z}, {0.11f,2.24f,0.16f},
                {0.64f,0.65f,0.58f});
        }
    }
    for (float side : {-1.0f, 1.0f}) {
        const float wallX = side * (roomHalfWidth - 0.063f);
        box(housings, {wallX + side * 0.015f,0.10f,middle},
            {0.080f,0.12f,depth + 0.01f}, {0.48f,0.50f,0.47f});
        box(hardware, {wallX,3.46f,middle}, {0.051f,0.031f,depth}, {0.56f,0.55f,0.46f});
        box(housings, {side * 4.65f,4.28f,middle}, {0.33f,0.23f,depth}, {0.49f,0.53f,0.53f});
        for (float y : {3.53f, 3.60f}) {
            lathe(hardware, {wallX - side * 0.013f,y,middle},
                  {{-depth + 0.18f,0.017f}, {depth - 0.18f,0.017f}}, Axis::Forward, 16);
        }
        for (float dx : {-0.25f, 0.25f}) {
            box(hardware, {side * 4.65f + dx,4.051f,middle},
                {0.033f,0.018f,depth}, {0.47f,0.51f,0.50f});
        }
        for (float z : {-2.7f, 1.8f, 6.5f}) {
            box(hardware, {side * 4.65f,4.24f,z}, {0.36f,0.242f,0.038f}, {0.5f,0.52f,0.49f});
            box(hardware, {wallX,3.46f,z}, {0.074f,0.056f,0.048f}, {0.5f,0.52f,0.49f});
            for (float y : {3.53f, 3.60f}) {
                lathe(housings, {wallX - side * 0.013f,y,z},
                      {{-0.032f,0.022f}, {0.032f,0.022f}}, Axis::Forward, 16);
            }
        }
    }

    // Fluorescent housings, lamp sockets, and their exposed conduit.
    box(hardware, {0,4.46f,middle}, {0.028f,0.027f,depth}, {0.43f,0.45f,0.38f});
    for (float z : ceilingFixtureDepths) {
        box(hardware, {0,4.35f,z}, {0.06f,0.11f,0.068f});
        box(housings, {0,4.245f,z}, {1.16f,0.085f,0.24f}, {0.59f,0.62f,0.57f});
        for (float guard : {-1.0f, 1.0f}) {
            box(hardware, {guard * 1.09f,4.12f,z}, {0.068f,0.046f,0.23f});
            box(hardware, {0,4.12f,z + guard * 0.213f}, {1.14f,0.025f,0.017f});
            for (float offset : ceilingTubeOffsets) {
                lathe(hardware, {0,ceilingLightY,z + offset},
                      {{guard * 1.048f - 0.047f,0.049f}, {guard * 1.048f + 0.047f,0.049f}},
                      Axis::Right, 24);
            }
        }
    }

    for (const auto& pump : pumpTransforms) {
        const float outlet = pump.position[1] + 3.68f * pump.scale[1];
        const Vec3 exit{pump.position[0], outlet, pump.position[2] - 1.05f * pump.scale[2]};
        const float rise = roomHeight - outlet;
        lathe(housings, exit, {{-0.012f,0.39f}, {rise,0.39f}}, Axis::Up, 72);
        lathe(hardware, exit, {{rise - 0.20f,0.39f}, {rise - 0.20f,0.47f},
                              {rise - 0.13f,0.47f}, {rise - 0.13f,0.39f}}, Axis::Up, 72);
        for (int i = 0; i < 8; ++i) {
            const float a = turn * static_cast<float>(i) / 8.0f;
            bolt(hardware, housings, {exit[0] + 0.434f * std::cos(a), roomHeight - 0.131f,
                                     exit[2] + 0.434f * std::sin(a)}, Axis::Up, 0.034f);
        }
    }

    // The entry bulkhead and a floor trench sit behind the deck overlook.
    box(hardware, {3.86f,1.23f,roomEntry - 0.12f}, {1.13f,1.23f,0.14f}, {0.42f,0.43f,0.41f});
    box(housings, {3.86f,1.21f,roomEntry - 0.28f}, {0.96f,1.18f,0.07f}, {0.46f,0.54f,0.49f});
    box(hardware, {3.86f,1.04f,roomEntry - 0.366f}, {0.83f,0.032f,0.033f});
    box(housings, {2.30f,1.51f,roomEntry - 0.11f}, {0.19f,0.30f,0.11f}, {0.46f,0.50f,0.46f});
    box(housings, {-roomHalfWidth + 0.13f,2.12f,4.65f}, {0.14f,0.40f,0.48f}, {0.57f,0.55f,0.48f});
    box(hardware, {-roomHalfWidth + 0.13f,2.94f,4.65f}, {0.039f,0.42f,0.036f});
    box(housings, {-4.34f,0.007f,6.21f}, {1.37f,0.009f,0.19f}, {0.13f,0.15f,0.14f});
    for (int bar = -11; bar <= 11; ++bar) {
        box(hardware, {-4.34f + 0.117f * static_cast<float>(bar),0.02f,6.21f},
            {0.016f,0.019f,0.18f}, {0.44f,0.43f,0.35f});
    }
    const float entryFace = roomEntry - 0.354f;
    placard(signs, {{{4.41f,1.63f,entryFace}, {3.31f,1.63f,entryFace},
                     {3.31f,2.11f,entryFace}, {4.41f,2.11f,entryFace}}}, {0,0,-1}, accessSign);
    const float cabinetFace = -roomHalfWidth + 0.274f;
    placard(signs, {{{cabinetFace,1.94f,5.05f}, {cabinetFace,1.94f,4.25f},
                     {cabinetFace,2.28f,4.25f}, {cabinetFace,2.28f,5.05f}}}, {1,0,0}, hazardSign);

    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(concrete)), m.concrete},
                           {r.add(std::move(housings)), m.enamel}, {r.add(std::move(hardware)), m.metal},
                           {r.add(std::move(signs)), m.placards}});
}

void addHallFixtures(Scene& scene, Engine& engine, const Materials& materials) {
    auto& resources = engine.resources();
    MeshData panelMesh, gripMesh;
    box(panelMesh, {}, {0.24f,0.16f,0.075f});
    box(gripMesh, {0,0,0.09f}, {0.075f,0.032f,0.036f});
    const auto panel = resources.add(std::move(panelMesh));
    const auto grip = resources.add(std::move(gripMesh));
    std::vector<ModelResource> fixtures;
    for (int i = 0; i < 10; ++i) {
        auto paint = resources.get(materials.enamel);
        const float tone = 0.46f + 0.035f * static_cast<float>(i);
        paint.baseColor = {tone * 0.81f, tone, tone * 0.94f};
        paint.roughness = 0.36f + 0.05f * static_cast<float>(i);
        fixtures.push_back(upload(engine, {{panel, resources.add(std::move(paint))}, {grip, materials.metal}}));
    }
    for (int row = 0; row < 8; ++row) {
        for (int column = 0; column < 23; ++column) {
            const float x = -6.38f + 0.58f * static_cast<float>(column);
            const float y = 0.30f + 0.49f * static_cast<float>(row);
            if ((std::abs(x) < 2.60f && y > 1.88f && y < 3.95f) ||
                (std::abs(std::abs(x) - 5.75f) < 1.00f && y > 1.9f && y < 3.25f)) continue;
            const auto index = static_cast<std::size_t>((column + row * 3) % static_cast<int>(fixtures.size()));
            scene.instances.push_back({fixtures[index], {.position = {x,y,-4.20f}}});
        }
    }
}

ModelResource buildFluorescentTube(Engine& engine) {
    constexpr float radius = 0.035f;
    MeshData tube;
    lathe(tube, {}, {{-1.023f,0}, {-1.023f,radius}, {1.023f,radius}, {1.023f,0}}, Axis::Right, 32);
    for (auto& v : tube.vertices) {
        const float shade = 0.87f - 0.10f * v.position[1] / radius;
        std::fill_n(v.color, 3, shade);
    }
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(tube)), r.add(MaterialData{
        .shading = Shading::Unlit, .emissiveStrength = 3.35f,
    })}});
}

ModelResource buildImpeller(Engine& engine, const Materials& m) {
    MeshData bladeFaces, bladeEdges, hub, shaft;
    const auto strip = [&](const std::array<Vec3, 4>& p) {
        quad(bladeEdges, p, cross(direction(p[0], p[1]), direction(p[0], p[3])));
    };
    for (int blade = 0; blade < 7; ++blade) {
        const auto section = [blade](float t) {
            const float angle = turn * static_cast<float>(blade) / 7.0f + 0.63f * t - 0.25f * t * t;
            const float c = std::cos(angle), s = std::sin(angle);
            const float radius = std::lerp(0.22f, 0.88f, t);
            const float width = std::lerp(0.074f, 0.110f, t);
            const float pitch = std::lerp(0.032f, 0.047f, t);
            const float depth = std::lerp(0.022f, -0.009f, t);
            constexpr std::array<std::array<float, 2>, 8> profile{{
                {-1.0f,-0.35f}, {-0.82f,-1.0f}, {0.82f,-1.0f}, {1.0f,-0.35f},
                {1.0f,0.35f}, {0.82f,1.0f}, {-0.82f,1.0f}, {-1.0f,0.35f},
            }};
            std::array<Vec3, profile.size()> points;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto [u, v] = profile[i];
                points[i] = {radius * c - width * u * s, radius * s + width * u * c,
                             depth + pitch * u + 0.019f * v};
            }
            return points;
        };
        constexpr int spans = 14;
        std::array<decltype(section(0)), spans + 1> sections;
        for (int i = 0; i <= spans; ++i) {
            sections[i] = section(static_cast<float>(i) / spans);
        }
        const auto& tip = sections.back();
        for (std::size_t side = 0; side < tip.size(); ++side) {
            // The wide faces retain their brushed finish. The bevels use a smoother finish.
            auto& blades = side == 1 || side == 5 ? bladeFaces : bladeEdges;
            const auto next = (side + 1) % tip.size();
            const auto first = static_cast<uint32_t>(blades.vertices.size());
            for (int i = 0; i <= spans; ++i) {
                const auto& ring = sections[i];
                const auto& before = sections[std::max(i - 1, 0)];
                const auto& after = sections[std::min(i + 1, spans)];
                const auto across = direction(ring[side], ring[next]);
                const float span = static_cast<float>(i) / spans;
                const float root = std::min(span / 0.24f, 1.0f);
                const float shade = std::lerp(0.58f, 1.0f, root * root * (3.0f - 2.0f * root));
                for (const auto edge : {side, next}) {
                    const auto outward = direction(before[edge], after[edge]);
                    auto v = vertex(ring[edge], cross(across, outward), {shade,shade,shade});
                    v.uv[0] = span + 0.26f * static_cast<float>(blade);
                    v.uv[1] = 0.081f * static_cast<float>(edge == side ? side : side + 1);
                    std::copy(outward.begin(), outward.end(), v.tangent);
                    v.tangent[3] = -1.0f;
                    blades.vertices.push_back(v);
                }
                if (i < spans) {
                    const auto a = first + 2 * static_cast<uint32_t>(i);
                    blades.indices.insert(blades.indices.end(), {a, a + 1, a + 3, a, a + 3, a + 2});
                }
            }
        }
        strip({tip[0], tip[1], tip[6], tip[7]});
        strip({tip[1], tip[2], tip[5], tip[6]});
        strip({tip[2], tip[3], tip[4], tip[5]});
    }
    lathe(hub, {}, {{-0.065f,0.239f}, {-0.04f,0.263f}, {0.06f,0.263f}, {0.084f,0.251f},
                   {0.122f,0.219f}, {0.145f,0.191f}, {0.148f,0}}, Axis::Forward, 64, true);
    lathe(shaft, {}, {{0.146f,0.131f}, {0.175f,0.131f}, {0.188f,0.116f}, {0.188f,0}}, Axis::Forward, 48);
    for (int i = 0; i < 5; ++i) {
        const float angle = turn * static_cast<float>(i) / 5.0f;
        bolt(shaft, shaft, {0.159f * std::cos(angle),0.159f * std::sin(angle),0.146f}, Axis::Forward, 0.022f);
    }
    auto& r = engine.resources();
    auto brushed = r.get(m.metal);
    brushed.normalScale *= 0.82f;
    auto bevel = brushed;
    bevel.roughness *= 0.88f;
    bevel.normalScale *= 0.56f;
    return upload(engine, {{r.add(std::move(bladeFaces)), r.add(brushed)},
                           {r.add(std::move(bladeEdges)), r.add(bevel)}, {r.add(std::move(hub)), m.safety},
                           {r.add(std::move(shaft)), m.enamel}});
}

ModelResource buildConsole(Engine& engine, const Materials& m) {
    MeshData housing, inset, ink, metal;
    box(housing, {0,0.095f,0}, {0.93f,0.105f,0.63f});
    box(housing, {0,0.80f,0}, {0.71f,0.64f,0.47f});
    box(inset, {0,1.39f,0.02f}, {0.83f,0.44f,0.55f}, {0.32f,0.43f,0.50f});
    box(inset, {0,1.43f,0.565f}, {0.69f,0.29f,0.018f});
    box(housing, {0,1.86f,0.02f}, {0.73f,0.037f,0.52f});
    placard(ink, {{{-0.684f,1.145f,0.586f}, {0.684f,1.145f,0.586f},
                   {0.684f,1.715f,0.586f}, {-0.684f,1.715f,0.586f}}}, {0,0,1}, consoleFace);
    for (float x : {-0.29f, 0.28f}) {
        box(housing, {x,1.29f,0.59f}, {0.17f,0.056f,0.025f});
    }
    for (float side : {-1.0f, 1.0f}) {
        const float x = side * 0.695f;
        box(inset, {x,0.75f,0.09f}, {0.024f,0.39f,0.30f}, {0.42f,0.53f,0.55f});
        for (int slit = -4; slit <= 4; ++slit) {
            box(metal, {side * 0.719f,0.75f + 0.067f * static_cast<float>(slit),0.09f},
                {0.015f,0.009f,0.237f}, {0.38f,0.43f,0.45f});
        }
        for (float y : {1.06f, 1.73f}) {
            bolt(metal, inset, {side * 0.747f,y,0.569f}, Axis::Forward, 0.032f);
        }
        for (float z : {-0.54f, 0.54f}) {
            bolt(metal, inset, {side * 0.82f,0.196f,z}, Axis::Up, 0.047f);
        }
    }
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(housing)), m.casing}, {r.add(std::move(inset)), m.enamel},
                           {r.add(std::move(ink)), m.placards}, {r.add(std::move(metal)), m.metal}});
}

ModelResource buildLightHousings(Engine& engine, const Materials& m) {
    MeshData metal, safety;
    for (float side : {-1.0f, 1.0f}) {
        const float x = side * standX;
        box(metal, {x,0.085f,standZ}, {0.24f,0.055f,0.23f});
        box(metal, {x,1.42f,standZ}, {0.072f,1.30f,0.072f});
        box(safety, {x,0.47f,standZ}, {0.077f,0.18f,0.077f});
        box(metal, {x - side * 0.13f,2.71f,standZ}, {0.23f,0.058f,0.061f});
        box(metal, {x - side * 0.27f,fixtureY,standZ}, {0.18f,0.15f,0.23f},
            white, side * 0.32f);
    }
    lathe(metal, beaconPosition, {{-0.135f,0.14f}, {-0.104f,0.14f}, {-0.082f,0.109f},
                                  {-0.082f,0}}, Axis::Up, 24);
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(metal)), m.metal},
                           {r.add(std::move(safety)), m.safety}});
}

bool clearDeck(float x, float z, bool pulseMode = false) {
    if (std::abs(x) < 1.10f && std::abs(z - consolePosition[2]) < 0.84f) {
        return false;
    }
    if (std::abs(std::abs(x) - standX) < 0.44f && std::abs(z - standZ) < 0.43f) {
        return false;
    }
    for (const auto& pump : pumpTransforms) {
        if (std::abs(x - pump.position[0]) < 1.97f * pump.scale[0] + 0.20f &&
            std::abs(z - pump.position[2]) < 1.68f * pump.scale[2] + 0.20f) {
            return false;
        }
    }
    if (pulseMode) {
        for (const auto zone : pulseZones) {
            const auto position = pedestalPosition(zone);
            if (std::hypot(x - position[0], z - position[2]) < pedestalClearance) return false;
        }
    }
    return true;
}

constexpr float deckEyeHeight = 1.72f;

void walkDeck(WalkCamera& camera, WalkJump& jump, const FrameInput& input, bool pulseMode = false) {
    const float previousX = camera.x;
    const float previousZ = camera.z;
    camera.update(input);
    camera.x = std::clamp(camera.x, -6.54f, 6.54f);
    camera.z = std::clamp(camera.z, -3.72f, pulseMode ? roomEntry - 0.47f : 4.06f);
    camera.y = deckEyeHeight + jump.update(input);
    // Resolve one axis at a time so movement continues along railings and equipment.
    if (!clearDeck(camera.x, previousZ, pulseMode)) {
        camera.x = previousX;
    }
    if (!clearDeck(camera.x, camera.z, pulseMode)) {
        camera.z = previousZ;
    }
}

using Clock = std::chrono::steady_clock;
constexpr float benchmarkWarmup = 10.0f;
constexpr float benchmarkDuration = 90.0f;

float fluorescentOutput(float seconds) {
    struct Key { float time, output; };
    // Three uneven ballast failures with different recovery times.
    constexpr Key cycle[]{
        {0.00f,1.00f}, {2.72f,1.00f}, {2.81f,0.23f}, {3.02f,0.23f},
        {3.14f,0.78f}, {3.37f,0.78f}, {3.45f,0.09f}, {3.79f,0.09f},
        {4.05f,1.00f}, {8.12f,1.00f}, {8.28f,0.55f}, {8.92f,0.55f},
        {9.17f,1.00f}, {13.20f,1.00f}, {13.31f,0.05f}, {14.16f,0.05f},
        {14.28f,0.52f}, {14.47f,0.52f}, {14.60f,0.18f}, {14.94f,1.00f},
        {18.00f,1.00f},
    };
    const float time = std::fmod(seconds, cycle[std::size(cycle) - 1].time);
    const auto* next = std::ranges::upper_bound(cycle, time, {}, &Key::time);
    const auto& previous = *(next - 1);
    const float fraction = (time - previous.time) / (next->time - previous.time);
    const float ramp = fraction * fraction * (3.0f - 2.0f * fraction);
    return std::lerp(previous.output, next->output, ramp) * (0.97f + 0.03f * std::sin(time * 13.0f));
}

std::array<float, 2> lookAngles(Vec3 eye, Vec3 target) {
    const auto aim = direction(eye, target);
    return {std::atan2(aim[0], -aim[2]), std::atan2(-aim[1], std::hypot(aim[0], aim[2]))};
}

class RoomCinematic {
public:
    bool active() const { return elapsed_.has_value(); }
    float seconds() const { return elapsed_.value_or(0.0f); }

    void update(const FrameInput& input, bool playRequested) {
        const bool hotkey = input.cinematicPressed && !input.menuOpen;
        if (active()) {
            if (input.escapePressed || input.menuOpen || hotkey) {
                elapsed_.reset();
            } else if (input.windowFocused) {
                *elapsed_ += input.deltaSeconds;
                if (*elapsed_ >= shots.back().endTime) elapsed_.reset();
            }
        } else if (!input.escapePressed && (playRequested || hotkey)) {
            elapsed_ = 0.0f;
        }
    }

    WalkCamera frame(Camera& camera, PostProcessing& post) const {
        const float time = seconds();
        const auto shot = std::ranges::upper_bound(shots, time, {}, &Shot::endTime);
        const float startTime = shot == shots.begin() ? 0.0f : (shot - 1)->endTime;
        const float t = (time - startTime) / (shot->endTime - startTime);
        // Keep the dolly moving into the edit, with an ease at either end of the track.
        const float blend = std::lerp(t, ease(t), 0.72f);
        const auto mix = [blend](Vec3 a, Vec3 b) -> Vec3 {
            return {std::lerp(a[0], b[0], blend), std::lerp(a[1], b[1], blend), std::lerp(a[2], b[2], blend)};
        };
        auto eye = mix(shot->from.eye, shot->to.eye);
        for (std::size_t i = 0; i < eye.size(); ++i) {
            eye[i] += (4.0f * blend * (1.0f - blend)) * shot->dollyArc[i];
        }
        const auto [yaw, pitch] = lookAngles(eye, mix(shot->from.target, shot->to.target));
        camera.verticalFov = std::lerp(shot->from.verticalFov, shot->to.verticalFov, blend);
        post.exposureEV += std::lerp(shot->from.exposureEV, shot->to.exposureEV, blend);
        post.bloom = 0.24f;
        post.saturation = 0.96f;
        post.shadowTint = {0.88f, 1.03f, 1.10f};
        post.highlightTint = {1.05f, 1.00f, 0.91f};
        post.shadowContrast = 0.19f;
        post.highlightCompression = 0.22f;
        return {.x = eye[0], .y = eye[1], .z = eye[2], .yaw = yaw, .pitch = pitch};
    }

    float online(std::size_t pump) const {
        constexpr std::array starts{3.5f, 11.4f};
        return ease((seconds() - starts[pump]) / 1.25f);
    }

    float frontFixture() const {
        const float time = seconds();
        const float sag = ease((time - 6.55f) / 0.55f) * (1.0f - ease((time - 7.62f) / 0.95f));
        return 1.0f - 0.24f * sag;
    }

    float rotorTravel(std::size_t pump) const {
        constexpr std::array starts{3.7f, 11.7f};
        constexpr float acceleration = 2.5f;
        const float time = std::max(0.0f, seconds() - starts[pump]);
        const float t = std::min(time / acceleration, 1.0f);
        // Integrate the speed ramp so the blade angle has continuous velocity.
        return acceleration * t * t * t * (1.0f - 0.5f * t) + std::max(0.0f, time - acceleration);
    }

    void draw(const char* skipHint) const {
        const auto& viewport = *ImGui::GetMainViewport();
        const auto min = viewport.Pos;
        const ImVec2 max{min.x + viewport.Size.x, min.y + viewport.Size.y};
        const float bar = std::max(0.0f, 0.5f * (viewport.Size.y - viewport.Size.x / 2.35f));
        auto& overlay = *ImGui::GetForegroundDrawList();
        overlay.AddRectFilled(min, {max.x, min.y + bar}, IM_COL32_BLACK);
        overlay.AddRectFilled({min.x, max.y - bar}, max, IM_COL32_BLACK);
        const float fade = 1.0f - ease(std::min(seconds() / 0.85f,
            (shots.back().endTime - seconds()) / 1.10f));
        if (fade > 0.0f) {
            overlay.AddRectFilled(min, max, IM_COL32(0, 0, 0, static_cast<int>(fade * 255.0f)));
        }
        const auto textSize = ImGui::CalcTextSize(skipHint);
        if (viewport.Size.x >= textSize.x + 28.0f && viewport.Size.y > textSize.y + 20.0f) {
            const ImVec2 position{max.x - textSize.x - 14.0f,
                                  max.y - std::max(textSize.y + 10.0f, (bar + textSize.y) * 0.5f)};
            overlay.AddText({position.x + 1, position.y + 1}, IM_COL32_BLACK, skipHint);
            overlay.AddText(position, IM_COL32(163, 178, 182, 255), skipHint);
        }
    }

private:
    static float ease(float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    struct Framing { Vec3 eye, target; float verticalFov, exposureEV; };
    struct Shot { float endTime; Framing from, to; Vec3 dollyArc; };

    static constexpr std::array<Shot, 5> shots{{
        // Entry reveal, intake impeller, console, return outlet, and a wide pullback.
        {4.6f, {{1.77f,2.07f,7.96f}, {0.0f,1.78f,-0.56f}, 1.00f, -0.17f},
               {{0.33f,2.20f,6.63f}, {0.0f,1.84f,-0.90f}, 1.00f, 0.01f}, {0.16f,-0.09f,0.05f}},
        {9.25f, {{-5.36f,1.33f,3.38f}, {-3.70f,1.65f,0.04f}, 0.91f, 0.06f},
                {{-3.66f,1.58f,2.71f}, {-3.46f,1.61f,0.05f}, 0.86f, -0.09f}, {-0.27f,-0.16f,-0.08f}},
        {13.5f, {{1.26f,1.69f,3.84f}, {0,1.46f,2.00f}, 0.79f, 0.04f},
                {{0.34f,1.87f,3.48f}, {0,1.48f,2.00f}, 0.79f, -0.10f}, {-0.08f,0.02f,0.08f}},
        {18.0f, {{5.27f,1.34f,3.63f}, {3.51f,1.64f,-0.03f}, 0.92f, -0.04f},
                {{4.52f,2.98f,3.16f}, {3.42f,2.53f,-0.53f}, 0.92f, 0.07f}, {0.19f,0.18f,-0.11f}},
        {23.0f, {{-2.12f,2.94f,5.69f}, {0.15f,1.66f,-0.59f}, 1.09f, 0.03f},
                {{-0.73f,3.17f,7.79f}, {0.08f,1.68f,-1.16f}, 1.04f, -0.10f}, {-0.19f,0.03f,0.02f}},
    }};
    std::optional<float> elapsed_;
};

struct Benchmark {
    Clock::time_point start{}, previous{};
    float seconds{};
    std::vector<double> intervals, cpu, gpu, shadowGpu;
    FrameStats peak;
    bool resized{};

    void updateCamera(WalkCamera& camera) {
        if (start == Clock::time_point{}) start = Clock::now();
        seconds = std::chrono::duration<float>(Clock::now() - start).count();
        struct Keyframe { float time; Vec3 eye, target; };
        constexpr Keyframe route[]{
            {0, {1.43f,2.34f,7.98f}, {0,2.1f,-3.9f}},
            {12, {-1.5f,2.05f,7.72f}, {-2.7f,1.80f,-3.9f}},
            {20, {-4.65f,1.72f,7.35f}, {0,1.8f,-3.0f}},
            {29, {0.0f,2.0f,7.35f}, {0,2.1f,-3.9f}},
            {40, {0.0f,1.72f,3.50f}, {-3.45f,1.65f,0}},
            {50, {-4.2f,1.72f,2.42f}, {-3.45f,1.65f,-0.42f}},
            {61, {0.0f,1.90f,3.65f}, {3.42f,1.65f,-0.55f}},
            {70, {4.75f,1.85f,2.57f}, {3.42f,1.65f,-0.55f}},
            {76, {4.75f,1.85f,5.70f}, {0.0f,1.42f,2.0f}},
            {82, {2.0f,1.90f,7.0f}, {-1.5f,1.75f,-3.9f}},
            {benchmarkDuration, {1.43f,2.34f,7.98f}, {0,2.1f,-3.9f}},
        };
        const auto next = std::ranges::upper_bound(route, seconds, {}, &Keyframe::time);
        const auto segmentEnd = std::min(next, std::end(route) - 1);
        const auto& a = *(segmentEnd - 1);
        const auto& b = *segmentEnd;
        const float t = std::clamp((seconds - a.time) / (b.time - a.time), 0.0f, 1.0f);
        const float blend = t * t * (3 - 2 * t);
        camera.x = std::lerp(a.eye[0], b.eye[0], blend);
        camera.y = std::lerp(a.eye[1], b.eye[1], blend);
        camera.z = std::lerp(a.eye[2], b.eye[2], blend);
        const auto from = lookAngles(a.eye, a.target);
        const auto to = lookAngles(b.eye, b.target);
        camera.yaw = from[0] + blend * std::remainder(to[0] - from[0], turn);
        camera.pitch = std::lerp(from[1], to[1], blend);
    }

    bool presented(const FrameStats& frame) {
        const auto now = Clock::now();
        resized = resized || frame.drawable != Resolution{1920, 1080};
        if (seconds >= benchmarkWarmup && previous != Clock::time_point{}) {
            intervals.push_back(std::chrono::duration<double, std::milli>(now - previous).count());
            cpu.push_back(frame.cpuMs);
            if (frame.gpuMs) gpu.push_back(*frame.gpuMs);
            if (frame.shadowGpuMs) shadowGpu.push_back(*frame.shadowGpuMs);
            peak.draws = std::max(peak.draws, frame.draws);
            peak.visibleParts = std::max(peak.visibleParts, frame.visibleParts);
            peak.visibleObjects = std::max(peak.visibleObjects, frame.visibleObjects);
            peak.visibleMaterials = std::max(peak.visibleMaterials, frame.visibleMaterials);
            peak.textureBytes = std::max(peak.textureBytes, frame.textureBytes);
            peak.renderTargetBytes = std::max(peak.renderTargetBytes, frame.renderTargetBytes);
            peak.shadowDraws = std::max(peak.shadowDraws, frame.shadowDraws);
        }
        previous = now;
        return seconds < benchmarkDuration;
    }

    bool report(bool checkBudgets) {
        if (seconds < benchmarkDuration || intervals.empty()) {
            std::fputs("Station benchmark interrupted.\n", stderr);
            return false;
        }
        const auto p95 = [](std::vector<double>& values) {
            std::ranges::sort(values);
            return values[(values.size() * 95 + 99) / 100 - 1];
        };
        const auto interval = p95(intervals);
        const auto cpuTime = p95(cpu);
        const auto gpuTime = gpu.empty() ? std::optional<double>{} : std::optional{p95(gpu)};
        std::printf("Station benchmark: %zu frames, p95 interval %.3f ms, p95 CPU %.3f ms",
                    intervals.size(), interval, cpuTime);
        if (gpuTime) std::printf(", p95 GPU %.3f ms", *gpuTime);
        else std::fputs(", GPU timestamps unavailable", stdout);
        if (!shadowGpu.empty()) std::printf(", p95 shadow pass %.3f ms GPU", p95(shadowGpu));
        std::printf(". Peak %zu visible objects, %zu parts, %zu materials, %zu draws, "
                    "%zu texture allocation bytes, %zu shadow draws.\n", peak.visibleObjects, peak.visibleParts,
                    peak.visibleMaterials, peak.draws, peak.textureBytes, peak.shadowDraws);
        std::printf("Peak render target allocations: %.2f MiB.\n",
                    static_cast<double>(peak.renderTargetBytes) / 1048576);
        if (resized) {
            std::fputs("Station benchmark invalid: the drawable must stay at 1920 x 1080.\n", stderr);
            return false;
        }
        if (!checkBudgets) return true;
        const bool passed = interval <= 16.92 && cpuTime <= 6.0 && gpuTime && *gpuTime <= 12.0 &&
            peak.textureBytes <= 512u * 1024u * 1024u && peak.visibleObjects >= 120 &&
            peak.visibleObjects <= 250 && peak.visibleMaterials >= 20 && peak.visibleMaterials <= 32 &&
            peak.draws <= 96 && peak.shadowDraws > 0 && !shadowGpu.empty();
        std::printf("Station budgets: %s. Required p95 interval/CPU/GPU <= 16.92/6/12 ms, "
                    "120-250 peak objects, 20-32 peak materials, <= 96 forward draws, "
                    "<= 512 MiB textures, and measured shadows.\n", passed ? "PASS" : "FAIL");
        return passed;
    }
};

void reportStartup(Clock::time_point launch, double sceneLoadMs, LightControls& lightControls,
                   const Engine& engine) {
    const auto firstFrame = std::chrono::duration<double, std::milli>(Clock::now() - launch).count();
    const auto upload = engine.uploadStats();
    const double rate = upload.transferMs > 0.0 ? static_cast<double>(upload.bytes) / 1048576 *
        1000 / upload.transferMs : 0.0;
    lightControls.setStartupTimes(sceneLoadMs, firstFrame);
    std::printf("Startup: scene load %.1f ms, first present %.1f ms, %zu bytes uploaded in %zu submissions, "
                "%.1f ms upload (%.1f MiB/s effective), %.1f ms material binding.\n",
                sceneLoadMs, firstFrame, upload.bytes, upload.submissions,
                upload.transferMs, rate, upload.materialMs);
    std::fflush(stdout);
}

}

bool runPumpStation(bool benchmark, bool checkBudgets) {
    const auto launch = Clock::now();
    Engine engine(benchmark ? 1920 : 1280, benchmark ? 1080 : 720,
                  benchmark ? "Diver | Station Benchmark" : "Diver | Pump Station", benchmark);
    const auto loadStarted = Clock::now();
    if (!benchmark) loadStationBindings(engine);
    auto& r = engine.resources();
    const auto [pump, materials] = loadStationAssets(engine);
    const auto station = buildStation(engine, materials, !benchmark);
    const auto impeller = buildImpeller(engine, materials);
    const auto console = buildConsole(engine, materials);
    const auto housings = buildLightHousings(engine, materials);

    MeshData lamp;
    box(lamp, {}, {1,1,1});
    const auto lampMesh = r.add(std::move(lamp));
    const auto rectangularLens = upload(engine, {{lampMesh, materials.lens}});
    MeshData warningLens;
    lathe(warningLens, {}, {{-0.085f,0.105f}, {0.049f,0.105f}, {0.081f,0.091f},
                           {0.103f,0.065f}, {0.110f,0}}, Axis::Up, 24);
    const auto beaconLens = upload(engine, {{r.add(std::move(warningLens)), materials.lens}});

    Scene scene;
    scene.instances = {{station}, {console, {.position = consolePosition}}, {housings}};
    for (const auto& transform : pumpTransforms) {
        scene.instances.push_back({pump, transform});
    }
    const auto firstRotor = scene.instances.size();
    for (auto transform : pumpTransforms) {
        transform.position[1] += 1.56f * transform.scale[1];
        transform.position[2] += 0.87f * transform.scale[2];
        scene.instances.push_back({impeller, transform});
    }
    const auto firstLamp = scene.instances.size();
    for (float x : {-0.29f, 0.28f}) {
        const Transform position{.position = {x,1.33f,2.05f}, .scale = {0.13f,0.031f,0.018f}};
        scene.instances.push_back({rectangularLens, position});
    }

    const auto firstWorkLamp = scene.instances.size();
    for (const auto index : {portWorkLight, starboardWorkLight}) {
        const float side = index == portWorkLight ? -1.0f : 1.0f;
        const Vec3 lens{side * (standX - 0.44f), fixtureY - 0.061f, standZ};
        scene.instances.push_back({rectangularLens,
            {.position = lens, .rotation = {0,0,side * 0.32f}, .scale = {0.026f,0.104f,0.18f}}});
        scene.localLights[index] = {
            .position = {lens[0] - side * 0.07f, lens[1] - 0.03f, lens[2]},
            .color = index == portWorkLight ? Vec3{0.18f,0.76f,0.62f} : Vec3{1.0f,0.25f,0.10f},
            .range = 7.5f,
            .direction = {-side * 2.0f,-1.18f,-0.93f},
            .innerConeCos = 0.86f,
            .outerConeCos = 0.56f,
            .bounce = 0.54f, .scattering = 0.95f,
        };
    }
    const auto beacon = scene.instances.size();
    scene.instances.push_back({beaconLens, {.position = beaconPosition}});
    scene.localLights[warningBeacon] = {
        .position = beaconPosition, .color = {1.0f,0.035f,0.055f}, .range = 4.6f, .scattering = 0.85f,
    };

    // The room shell still occludes fixtures. The directional source is an authored interior fill.
    scene.instances.push_back({.model = buildRoom(engine, materials, !benchmark), .castsDirectionalShadow = false});
    if (benchmark) addHallFixtures(scene, engine, materials);
    const auto firstCeilingLamp = scene.instances.size();
    constexpr WalkCamera deckStart{.x = 0.0f, .y = deckEyeHeight, .z = 3.52f, .yaw = 0.0f, .pitch = 0.12f};
    WalkCamera deck = deckStart;
    WalkJump deckJump, pulseJump;
    const auto tube = buildFluorescentTube(engine);
    for (float z : ceilingFixtureDepths) {
        for (float offset : ceilingTubeOffsets) {
            scene.instances.push_back({tube, {.position = {0,ceilingLightY,z + offset}}});
        }
    }
    scene.light = {
        .towardLight = {-0.35f,0.69f,0.61f}, .intensity = 0.12f, .ambient = 0.09f,
        .color = {0.41f,0.64f,1.0f}, .angularDiameter = 2.5f,
        .specular = 0.85f, .scattering = 0.48f, .castsShadow = true,
    };
    for (std::size_t i = 0; i < ceilingFixtureDepths.size(); ++i) {
        scene.localLights[ceilingLight + i] = {
            .position = {0,ceilingLightY - 0.095f,ceilingFixtureDepths[i]},
            .color = i == 0 ? Vec3{0.39f,0.88f,0.64f} : Vec3{1.0f,0.18f,0.09f},
            .range = 10.5f,
            .direction = {0,-1,0}, .innerConeCos = 0.86f, .outerConeCos = 0.39f,
            .castsShadow = i == 0, .halfExtent = {1.01f,0,0},
            .bounce = 1.0f, .scattering = i == 0 ? 0.66f : 0.41f, .shadowRadius = 0.16f,
        };
    }
    scene.atmosphere = {{0.012f,0.027f,0.033f}, 0.060f};
    scene.atmosphere.interior = {
        .enabled = true,
        .minimum = {-roomHalfWidth, 0.0f, roomBack}, .maximum = {roomHalfWidth, roomHeight, roomEntry},
        .floor = {0.36f, 0.40f, 0.42f}, .walls = {0.64f, 0.67f, 0.63f}, .ceiling = {0.77f, 0.89f, 1.02f},
    };
    const PostProcessing stationPost{
        .filmic = true, .exposureEV = 0.10f, .ambientOcclusion = 0.92f, .bloom = 0.14f, .saturation = 0.94f,
        .shadowTint = {0.85f, 0.98f, 1.08f}, .highlightTint = {1.02f, 1.0f, 0.95f},
        .shadowContrast = 0.14f, .highlightCompression = 0.10f,
    };
    scene.atmosphere.post = stationPost;
    scene.atmosphere.graphics.shadows.filter = ShadowFilter::SoftLocal;
    scene.atmosphere.graphics.shadows.resolution = 1024;
    scene.atmosphere.graphics.shadows.contactLength = 0.28f;
    scene.atmosphere.graphics.ambient.quality = RenderQuality::Medium;
    scene.atmosphere.graphics.fog = {.quality = RenderQuality::Low, .heightFalloff = 0.33f,
        .anisotropy = 0.39f, .sunTint = {0.65f, 0.80f, 1.0f}};
    constexpr float gameplayFov = 0.96f;
    scene.camera.verticalFov = gameplayFov;
    WalkCamera overview{.x = 1.43f, .y = 2.34f, .z = roomEntry - 0.50f, .yaw = -0.152f, .pitch = 0.064f};
    std::array<std::size_t, pulseZones.size()> ringInstances{};
    std::array<std::size_t, pulseZones.size()> pedestalInstances{};
    if (!benchmark) {
        const auto [rim, strip] = buildPulseZone(engine);
        const auto [stand, lens] = buildPulsePedestal(engine, materials);
        for (std::size_t i = 0; i < pulseZones.size(); ++i) {
            const auto zone = pulseZones[i];
            const Transform ring{.position = StationChallenge::zoneCenter(zone)};
            const Transform pedestal{.position = pedestalPosition(zone)};
            ringInstances[i] = scene.instances.size();
            scene.instances.push_back({rim, ring, false});
            scene.instances.push_back({strip, ring, false});
            pedestalInstances[i] = scene.instances.size();
            scene.instances.push_back({stand, pedestal, false});
            scene.instances.push_back({lens, pedestal, false});
        }
    }
    WalkCamera pulseCamera = deckStart;
    StationChallenge challenge(benchmark ? nullptr : &engine.audio());
    std::optional<StationAudio> audio;
    if (!benchmark) audio.emplace(engine.audio());
    StationAudio::Footsteps deckFeet, pulseFeet;
    const auto walkWithSound = [&](WalkCamera& camera, WalkJump& jump, StationAudio::Footsteps& feet,
                                   const FrameInput& input, bool pulseMode) {
        const auto before = camera;
        walkDeck(camera, jump, input, pulseMode);
        audio->step(feet, before, camera, deckEyeHeight);
    };
    bool onDeck = false;
    bool powered = true;
    float power = 1.0f;
    float pulsePhase = 0.0f;
    float roomSeconds = 0.0f;
    std::array<float, 2> rotorAngles{};
    const auto defaultLights = scene.localLights;
    const auto defaultOverhead = scene.light;
    constexpr std::array<float, localLightCount> fullPower{2.7f, 2.0f, 7.0f, 5.2f, 3.3f};
    LightControls lightControls(scene.atmosphere);
    Benchmark measurement;
    RoomCinematic cinematic;
    bool cinematicRequested = false;
    std::optional<TunnelRush> tunnel;
    if (!benchmark) tunnel.emplace(engine, scene, roomBack);
    const auto skipHint = "Esc or " + engine.bindingName(InputAction::Cinematic) + "  Skip";
    const auto update = [&](Scene& world, const FrameInput& input) {
        if (tunnel) {
            const bool riding = tunnel->active();
            tunnel->update(world, input);
            if (riding) return;
        }
        const bool wasShowing = cinematic.active();
        if (!benchmark) cinematic.update(input, std::exchange(cinematicRequested, false));
        const bool showing = cinematic.active();
        const bool gameplayLocked = wasShowing || showing;
        world.localLights = defaultLights;
        world.light = defaultOverhead;
        const bool togglingChallenge = !benchmark && !gameplayLocked && input.minigamePressed;
        if (!benchmark) {
            if (!gameplayLocked) {
                if (challenge.active() && !challenge.selectionMenuOpen() && !togglingChallenge && !input.gameplayPaused) {
                    walkWithSound(pulseCamera, pulseJump, pulseFeet, input, true);
                }
                challenge.update(input, pulseCamera);
                engine.setMouseActionMode(challenge.active(), challenge.selectionMenuOpen());
            }
            const auto target = showing ? std::nullopt : challenge.targetZone();
            for (std::size_t i = 0; i < pulseZones.size(); ++i) {
                auto& rim = world.instances[ringInstances[i]];
                auto& strip = world.instances[ringInstances[i] + 1];
                auto& stand = world.instances[pedestalInstances[i]];
                auto& lens = world.instances[pedestalInstances[i] + 1];
                rim.visible = strip.visible = stand.visible = lens.visible = challenge.active() && !showing;
                const auto zone = pulseZones[i];
                const Vec3 tint = target == zone ? challenge.lampTint(zone) : Vec3{0.025f,0.050f,0.065f};
                strip.tint = lens.tint = tint;
                if (target == zone) {
                    auto origin = stand.transform.position;
                    origin[1] += pedestalLensHeight;
                    world.localLights[pedestalLight] = {
                        .position = origin, .color = tint, .intensity = 4.0f, .range = 3.5f,
                    };
                }
            }
        }
        const bool playing = challenge.active();
        if (!benchmark && !gameplayLocked && !playing && !togglingChallenge && input.changeViewPressed) {
            onDeck = !onDeck;
        }
        auto& camera = onDeck ? deck : overview;
        if (benchmark) {
            measurement.updateCamera(camera);
        } else if (!gameplayLocked && !playing && !togglingChallenge && onDeck && !input.gameplayPaused) {
            walkWithSound(camera, deckJump, deckFeet, input, false);
        } else if (!gameplayLocked && !playing && !togglingChallenge && !onDeck && !input.gameplayPaused) {
            camera.update(input);
            camera.x = std::clamp(camera.x, -roomHalfWidth + 0.27f, roomHalfWidth - 0.27f);
            camera.y = std::clamp(camera.y, 0.35f, roomHeight - 0.34f);
            camera.z = std::clamp(camera.z, roomBack + 0.28f, roomEntry - 0.47f);
        }
        world.camera.verticalFov = gameplayFov;
        world.atmosphere.post = stationPost;
        const auto eye = showing ? cinematic.frame(world.camera, world.atmosphere.post) : playing ? pulseCamera : camera;
        world.camera.view = eye.view();

        if (!gameplayLocked && !playing && !togglingChallenge && onDeck && !input.gameplayPaused &&
            input.interactPressed && std::abs(camera.x) < 1.05f && camera.z > 2.23f && camera.z < 3.57f) {
            powered = !powered;
            pulsePhase = 0.0f;
        }
        const float dt = gameplayLocked ? 0.0f : input.deltaSeconds;
        roomSeconds = benchmark ? measurement.seconds : roomSeconds + dt;
        const float targetPower = playing ? challenge.pumpPower() : static_cast<float>(powered);
        power = std::lerp(power, targetPower, 1.0f - std::exp(-3.0f * dt));
        if (power < 0.001f) {
            power = 0.0f;
        }
        pulsePhase = std::fmod(pulsePhase + 0.85f * turn * dt, turn);
        const float warningPulse = 0.22f + 0.78f * (0.5f + 0.5f * std::cos(pulsePhase));
        const float outputPower = showing ? 1.0f : power;

        constexpr std::array rotorSpeeds{2.42f, -1.76f};
        for (std::size_t index = 0; index < rotorAngles.size(); ++index) {
            rotorAngles[index] = std::remainder(rotorAngles[index] + rotorSpeeds[index] * power * dt, turn);
            world.instances[firstRotor + index].transform.rotation[2] =
                rotorAngles[index] + (showing ? rotorSpeeds[index] * cinematic.rotorTravel(index) : 0.0f);
            if (audio) {
                audio->fan(index, {.position = world.instances[firstRotor + index].transform.position,
                                   .referenceDistance = 2.3f, .maxDistance = 16.0f},
                           showing ? cinematic.online(index) : power);
            }
            auto& tint = world.instances[firstLamp + index].tint;
            tint = playing ? challenge.lampTint(pulseZones[index]) : powered ? statusColor : inactiveLensColor;
            if (showing) {
                const float online = cinematic.online(index);
                for (std::size_t channel = 0; channel < tint.size(); ++channel) {
                    tint[channel] = std::lerp(inactiveLensColor[channel], statusColor[channel], online);
                }
            }
        }
        for (const auto index : {portWorkLight, starboardWorkLight}) {
            world.localLights[index].intensity = outputPower * fullPower[index];
        }
        world.localLights[warningBeacon].intensity =
            (1.0f - outputPower) * warningPulse * fullPower[warningBeacon];
        world.light.intensity = std::lerp(0.018f, defaultOverhead.intensity, outputPower);
        world.light.ambient *= std::lerp(0.36f, 1.0f, outputPower);

        if (showing) {
            world.light.intensity *= 0.78f;
            world.localLights[portWorkLight].intensity *= std::lerp(0.73f, 1.20f, cinematic.online(0));
            world.localLights[starboardWorkLight].intensity *= std::lerp(0.52f, 1.30f, cinematic.online(1));
            world.localLights[warningBeacon].intensity = 1.4f * (1.0f - cinematic.online(0));
            world.localLights[pedestalLight] = {
                .position = {0.0f,1.33f,2.16f}, .color = statusColor,
                .intensity = 0.28f * (cinematic.online(0) + cinematic.online(1)), .range = 1.35f,
            };
        }
        const float flicker = showing ? 1.0f : fluorescentOutput(roomSeconds);
        const float level = world.light.intensity / defaultOverhead.intensity;
        for (std::size_t i = 0; i < ceilingFixtureDepths.size(); ++i) {
            auto& light = world.localLights[ceilingLight + i];
            const float fixtureLevel = showing && i == 1 ? level * cinematic.frontFixture() : level * flicker;
            light.intensity = fullPower[ceilingLight + i] * fixtureLevel;
        }
        lightControls.applyGraphics(world, showing);
        if (!showing) lightControls.applyLighting(world, fullPower, defaultOverhead.intensity);

        if (audio) {
            const auto& warning = world.localLights[warningBeacon];
            audio->alarm({.position = beaconPosition, .referenceDistance = 3.2f, .maxDistance = 16.0f},
                         playing && !showing ? warning.intensity / fullPower[warningBeacon] : 0.0f);
        }

        const auto tintLens = [&](std::size_t instance, PumpLight index) {
            const auto& light = world.localLights[index];
            const float brightness = std::clamp(light.intensity / fullPower[index], 0.0f, 1.0f);
            auto& tint = world.instances[instance].tint;
            for (std::size_t channel = 0; channel < tint.size(); ++channel) {
                tint[channel] = std::lerp(inactiveLensColor[channel], light.color[channel], brightness);
            }
        };
        for (const auto index : {portWorkLight, starboardWorkLight}) {
            tintLens(firstWorkLamp + index, index);
        }
        tintLens(beacon, warningBeacon);
        for (std::size_t i = 0; i < ceilingFixtureDepths.size(); ++i) {
            const auto& light = world.localLights[ceilingLight + i];
            const float fixtureLevel = light.intensity / fullPower[ceilingLight + i];
            if (audio) {
                audio->fixture(i, {.position = light.position, .referenceDistance = 2.6f, .maxDistance = 10.0f},
                               fixtureLevel, showing && i == 1 ? cinematic.frontFixture() : flicker);
            }
            for (std::size_t tubeIndex = 0; tubeIndex < ceilingTubeOffsets.size(); ++tubeIndex) {
                auto& tint = world.instances[firstCeilingLamp + i * ceilingTubeOffsets.size() + tubeIndex].tint;
                for (std::size_t channel = 0; channel < tint.size(); ++channel) {
                    tint[channel] = std::lerp(0.022f, light.color[channel], std::min(1.0f, fixtureLevel));
                }
            }
        }
        if (tunnel && !gameplayLocked && !playing && !togglingChallenge && !input.gameplayPaused &&
            input.interactPressed && tunnel->atEntrance(camera)) {
            tunnel->start(world, camera);
        }
    };
    const auto overlay = [&](float fps, bool panelOpen, bool mouseCaptured, FrameControls& controls) {
        if (cinematic.active()) {
            cinematic.draw(skipHint.c_str());
            return;
        }
        const bool riding = tunnel && tunnel->active();
        if (lightControls.draw(scene, fps, panelOpen, mouseCaptured, controls, engine, !riding)) {
            cinematicRequested = true;
            controls.closeMenu = true;
        }
        challenge.drawHud(pulseCamera, panelOpen, mouseCaptured, engine);
        if (tunnel && !panelOpen && !challenge.active()) tunnel->drawHud(tunnel->atEntrance(onDeck ? deck : overview));
    };
    const auto sceneLoadMs = std::chrono::duration<double, std::milli>(Clock::now() - loadStarted).count();
    bool firstPresent = true;
    const auto onPresent = [&](const FrameStats& frame) {
        if (std::exchange(firstPresent, false)) reportStartup(launch, sceneLoadMs, lightControls, engine);
        return !benchmark || measurement.presented(frame);
    };
    if (benchmark) {
        std::puts("Station benchmark: keep the window visible at its initial size for 90 seconds.");
        std::fflush(stdout);
        engine.run(scene, update, onPresent);
        return measurement.report(checkBudgets);
    }
    engine.run(scene, update, onPresent, overlay);
    return true;
}

bool runMaterialTest() {
    const auto launch = Clock::now();
    Engine engine(1280, 720, "Diver | Material Test");
    const auto loadStarted = Clock::now();
    const auto [pump, materials] = loadStationAssets(engine);
    auto& resources = engine.resources();
    MeshData tile, ground, rack;
    box(tile, {}, {0.36f,0.37f,0.095f});
    box(ground, {0,-0.14f,0}, {5.9f,0.14f,3.8f}, {0.70f,0.73f,0.77f});
    for (float y : {0.62f, 1.51f}) box(rack, {1.43f,y,-0.25f}, {1.29f,0.065f,0.16f});
    for (float x : {0.25f, 2.61f}) box(rack, {x,0.87f,-0.28f}, {0.055f,0.87f,0.075f});
    const auto panel = resources.add(std::move(tile));
    const auto display = upload(engine, {{resources.add(std::move(ground)), materials.deck},
                                          {resources.add(std::move(rack)), materials.metal}});
    Scene scene;
    scene.instances = {{pump, {.position = {-2.6f,0,-0.50f}}}, {display},
                       {buildImpeller(engine, materials), {.position = {-2.6f,1.56f,0.37f}}}};
    const std::array samples{materials.casing, materials.metal, materials.deck, materials.concrete,
                             materials.safety, materials.lens};
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto swatch = upload(engine, {{panel, samples[i]}});
        scene.instances.push_back({swatch, {.position = {0.55f + 0.88f * static_cast<float>(i % 3),
                                                        0.62f + 0.89f * static_cast<float>(i / 3), 0.0f},
                                            .rotation = {-0.18f,-0.32f,0}}});
    }
    scene.light = {.towardLight = {-0.32f,0.85f,0.42f}, .intensity = 0.95f, .ambient = 0.22f,
                   .castsShadow = true};
    scene.atmosphere.post = {.filmic = true, .ambientOcclusion = 0.75f, .bloom = 0.12f};
    scene.atmosphere.graphics.shadows.filter = ShadowFilter::Pcss;
    scene.atmosphere.graphics.shadows.cascades = 3;
    scene.atmosphere.graphics.shadows.contactLength = 0.35f;
    scene.localLights[materialTestSpotlight] = {
        .position = {3.6f,4.5f,4.2f}, .color = {1.0f,0.92f,0.83f}, .intensity = 13.0f,
        .range = 14.0f, .direction = {-3.6f,-3.0f,-4.2f},
        .innerConeCos = 0.90f, .outerConeCos = 0.50f, .castsShadow = true,
    };
    WalkCamera camera{.x = 0.0f, .y = 2.35f, .z = 6.2f, .yaw = -0.04f, .pitch = 0.10f};
    scene.camera.verticalFov = 0.90f;
    const auto defaultLight = scene.light;
    const auto defaultLocal = scene.localLights;
    std::array<float, localLightCount> powers{};
    powers[materialTestSpotlight] = scene.localLights[materialTestSpotlight].intensity;
    const auto defaultPost = scene.atmosphere.post;
    LightControls lightControls(scene.atmosphere);
    auto update = [&](Scene& world, const FrameInput& input) {
        if (!input.gameplayPaused) camera.update(input);
        world.camera.view = camera.view();
        world.light = defaultLight;
        world.localLights = defaultLocal;
        world.atmosphere.post = defaultPost;
        lightControls.applyGraphics(world);
        lightControls.applyLighting(world, powers, defaultLight.intensity);
    };
    const auto sceneLoadMs = std::chrono::duration<double, std::milli>(Clock::now() - loadStarted).count();
    bool firstPresent = true;
    engine.run(scene, update, [&](const FrameStats&) {
        if (std::exchange(firstPresent, false)) reportStartup(launch, sceneLoadMs, lightControls, engine);
        return true;
    }, [&](float fps, bool panelOpen, bool mouseCaptured, FrameControls& controls) {
        lightControls.draw(scene, fps, panelOpen, mouseCaptured, controls, engine);
        const auto& viewport = *ImGui::GetMainViewport();
        const float width = std::min(530.0f, viewport.WorkSize.x - 28.0f);
        if (width < 100.0f) return;
        ImGui::SetNextWindowPos({viewport.WorkPos.x + viewport.WorkSize.x / 2,
                                viewport.WorkPos.y + viewport.WorkSize.y - 18}, ImGuiCond_Always, {0.5f,1});
        ImGui::SetNextWindowSize({width, 0});
        constexpr auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize;
        if (ImGui::Begin("Material samples", nullptr, flags)) {
            ImGui::TextWrapped("Top   Concrete / safety paint / diffuser");
            ImGui::TextWrapped("Bottom   Enamel / machined steel / diamond tread");
        }
        ImGui::End();
    });
    return true;
}

}
