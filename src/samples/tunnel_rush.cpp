#include "samples/tunnel_rush.hpp"

#include "engine/engine.hpp"
#include "samples/walk_camera.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <utility>

namespace diver::samples {
namespace {

using Vec3 = std::array<float, 3>;
using Point = std::array<float, 2>;

struct Palette { Vec3 panels, light, accent; };

constexpr std::array palettes{
    Palette{{0.10f,0.39f,0.78f}, {0.02f,0.85f,1.00f}, {0.12f,1.00f,0.39f}},
    Palette{{0.52f,0.08f,0.82f}, {1.00f,0.04f,0.52f}, {0.29f,0.24f,1.00f}},
    Palette{{0.90f,0.21f,0.07f}, {1.00f,0.58f,0.02f}, {1.00f,0.10f,0.29f}},
    Palette{{0.09f,0.57f,0.21f}, {0.44f,1.00f,0.04f}, {0.02f,0.91f,0.69f}},
    Palette{{0.15f,0.20f,0.88f}, {0.24f,0.48f,1.00f}, {0.77f,0.15f,1.00f}},
    Palette{{0.74f,0.12f,0.50f}, {1.00f,0.14f,0.76f}, {0.08f,0.92f,1.00f}},
};
constexpr int baysPerZone = 16;
constexpr int bayCount = static_cast<int>(palettes.size()) * baysPerZone;
constexpr float bayLength = 12.5f;
constexpr float tunnelLength = bayCount * bayLength;
constexpr float topSpeed = 57.0f;
constexpr float skyRadius = 270.0f;
constexpr float deckHalfWidth = 10.5f;
constexpr float steeringLimit = 9.5f;
constexpr float steeringSpeed = 12.0f;
constexpr float restartDelay = 0.45f;
constexpr float restartNotice = 1.8f;
constexpr float trailSpacing = 1.18f;
constexpr float firstWaveDistance = 84.0f;
constexpr float waveSpacing = 47.0f;
constexpr std::array obstacleLanes{-8.0f, -4.0f, 0.0f, 4.0f, 8.0f};
constexpr std::array waveMasks{0b00100, 0b10010, 0b01001, 0b10101, 0b01100, 0b10011,
                                0b01110, 0b11001, 0b10010, 0b10110, 0b11010, 0b01011};
constexpr Vec3 navy{0.020f,0.028f,0.078f};
constexpr Vec3 ice{0.67f,0.93f,1.00f};
constexpr std::array<Point, 8> profile{{
    {-0.77f,-1.0f}, {0.77f,-1.0f}, {1.0f,-0.71f}, {1.0f,0.71f},
    {0.77f,1.0f}, {-0.77f,1.0f}, {-1.0f,0.71f}, {-1.0f,-0.71f},
}};

float smooth(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

template<std::size_t N>
std::array<float, N> mix(const std::array<float, N>& a, const std::array<float, N>& b, float t) {
    auto result = a;
    for (std::size_t i = 0; i < N; ++i) result[i] = std::lerp(a[i], b[i], t);
    return result;
}

Vec3 shade(Vec3 color, float amount) {
    for (float& channel : color) channel *= amount;
    return color;
}

Vec3 offset(Vec3 p, Vec3 delta) {
    for (std::size_t i = 0; i < p.size(); ++i) p[i] += delta[i];
    return p;
}

Vec3 route(float entranceZ, float distance) {
    const float bend = std::max(0.0f, distance - 18.0f);
    const float swell = smooth(bend / 38.0f);
    return {
        swell * (15.5f * std::sin(bend / 44.0f) + 8.5f * std::sin(bend / 23.0f)),
        1.34f + smooth(distance / 30.0f) * 3.9f +
            swell * (4.1f * std::sin(bend / 49.0f) + 2.2f * std::sin(bend / 29.0f)),
        entranceZ - distance,
    };
}

std::array<float, 2> aim(Vec3 from, Vec3 to) {
    const auto [x, y, z] = offset(to, shade(from, -1.0f));
    return {std::atan2(x, -z), std::atan2(-y, std::hypot(x, z))};
}

void face(MeshData& mesh, const std::array<Vec3, 4>& points, Vec3 color) {
    const auto a = offset(points[1], shade(points[0], -1.0f));
    const auto b = offset(points[3], shade(points[0], -1.0f));
    const Vec3 normal{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    const auto first = static_cast<uint32_t>(mesh.vertices.size());
    for (const auto& p : points) {
        mesh.vertices.push_back({{p[0],p[1],p[2]}, {color[0],color[1],color[2]},
                                 {normal[0],normal[1],normal[2]}});
    }
    mesh.indices.insert(mesh.indices.end(), {first, first + 1, first + 2, first, first + 2, first + 3});
}

void block(MeshData& mesh, Vec3 center, Vec3 halfSize, Vec3 color, bool shaded = true) {
    constexpr std::array<Vec3, 8> corners{{
        {-1,-1, 1}, {1,-1, 1}, {1,1, 1}, {-1,1, 1},
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
    }};
    constexpr std::array<std::array<int, 4>, 6> faces{{
        {0,1,2,3}, {5,4,7,6}, {1,5,6,2}, {4,0,3,7}, {3,2,6,7}, {4,5,1,0},
    }};
    constexpr std::array<float, 6> lighting{0.84f,0.73f,0.64f,0.76f,1.0f,0.50f};
    for (std::size_t i = 0; i < faces.size(); ++i) {
        std::array<Vec3, 4> points{};
        for (std::size_t j = 0; j < points.size(); ++j) {
            const auto& corner = corners[faces[i][j]];
            points[j] = offset(center, {corner[0]*halfSize[0], corner[1]*halfSize[1], corner[2]*halfSize[2]});
        }
        face(mesh, points, shade(color, shaded ? lighting[i] : 1.0f));
    }
}

// Slices share vertices at bay boundaries. The launch chute widens into the bridge.
Vec3 slice(float entranceZ, float distance, Point profilePoint, float radius) {
    const float expansion = smooth(distance / 25.0f);
    const float bank = 0.055f * expansion * std::sin((distance - 16.0f) / 24.0f);
    const float x = radius * profilePoint[0] * std::lerp(TunnelRush::entranceHalfWidth, deckHalfWidth / 0.77f, expansion);
    const float y = radius * profilePoint[1] * std::lerp(TunnelRush::entranceHeight * 0.5f, 4.2f, expansion);
    return offset(route(entranceZ, distance),
                  {x * std::cos(bank) - y * std::sin(bank), x * std::sin(bank) + y * std::cos(bank), 0.0f});
}

Vec3 surface(float entranceZ, float distance, Point profilePoint, float radius) {
    constexpr float step = bayLength * 0.5f;
    const float start = std::floor(distance / step) * step;
    return mix(slice(entranceZ, start, profilePoint, radius),
               slice(entranceZ, start + step, profilePoint, radius), (distance - start) / step);
}

Vec3 deckPoint(float entranceZ, float distance, float lane, float height) {
    const auto center = surface(entranceZ, distance, {0,-1}, 1.0f);
    const auto edge = surface(entranceZ, distance, {0.77f,-1}, 1.0f);
    const float slope = (edge[1] - center[1]) / (edge[0] - center[0]);
    return offset(center, {lane, height + lane * slope, 0.0f});
}

void strip(MeshData& mesh, float entranceZ, float start, float end, Point a, Point b, float radius, Vec3 color) {
    face(mesh, {{surface(entranceZ, start, a, radius), surface(entranceZ, start, b, radius),
                 surface(entranceZ, end, b, radius), surface(entranceZ, end, a, radius)}}, color);
}

void ring(MeshData& mesh, float entranceZ, float distance, float inner, float outer, Vec3 color) {
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const auto a = profile[i];
        const auto b = profile[(i + 1) % profile.size()];
        face(mesh, {{surface(entranceZ, distance, a, outer), surface(entranceZ, distance, b, outer),
                     surface(entranceZ, distance, b, inner), surface(entranceZ, distance, a, inner)}}, color);
    }
}

void buildChute(MeshData& panels, MeshData& lights, float entranceZ) {
    constexpr float start = 0.0f;
    const float middle = start + bayLength * 0.5f;
    const float end = start + bayLength;
    const auto& palette = palettes.front();
    constexpr std::array sideShades{0.66f,0.34f,0.54f,0.32f,0.45f,0.32f,0.54f,0.34f};
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const auto a = profile[i];
        const auto b = profile[(i + 1) % profile.size()];
        strip(panels, entranceZ, start, middle, a, b, 1.0f, shade(palette.panels, sideShades[i]));
        strip(panels, entranceZ, middle, end, a, b, 1.0f, shade(palette.panels, sideShades[i] * 0.88f));

        // Recessed panel borders and staggered molding give the walls large, readable blocks.
        constexpr int tileCount = 4;
        for (int tile = 0; tile < tileCount; ++tile) {
            const auto left = mix(a, b, (tile + 0.045f) / tileCount);
            const auto right = mix(a, b, (tile + 0.955f) / tileCount);
            const float tone = tile % 2 == 0 ? 1.08f : 0.80f;
            const auto base = (tile == 0 || tile == 3) ? mix(palette.panels, palette.accent, 0.16f) : palette.panels;
            strip(panels, entranceZ, start + 0.55f, middle - 0.08f, left, right, 0.993f,
                  shade(base, sideShades[i] * tone));
            strip(panels, entranceZ, middle + 0.08f, end - 0.36f, left, right, 0.993f,
                  shade(base, sideShades[i] * (1.88f - tone)));
        }

        if (i == 0 || i == 2 || i == 4 || i == 6) {
            for (float rail : {0.17f, 0.83f}) {
                const auto left = mix(a, b, rail - 0.008f);
                const auto right = mix(a, b, rail + 0.008f);
                strip(lights, entranceZ, start, middle, left, right, 0.982f, shade(palette.light, 0.64f));
                strip(lights, entranceZ, middle, end, left, right, 0.982f, shade(palette.light, 0.64f));
            }
        }
        if (i == 2 || i == 6) {
            for (int stud = 0; stud < 5; ++stud) {
                const float from = start + 1.55f + stud * 2.15f;
                const float level = 0.23f + 0.128f * stud;
                const auto low = mix(a, b, level);
                const auto high = mix(a, b, level + 0.085f);
                strip(panels, entranceZ, from, from + 0.89f, low, high, 0.956f, palette.accent);
                strip(lights, entranceZ, from + 0.12f, from + 0.68f, mix(a, b, level + 0.060f),
                      high, 0.949f, shade(ice, 0.72f));
            }
        }
    }

    ring(panels, entranceZ, start, 0.95f, 1.0f, shade(palette.panels, 0.28f));
    ring(lights, entranceZ, start - 0.006f, 0.96f, 0.982f, palette.light);
}

void buildSkyBay(MeshData& panels, MeshData& lights, float entranceZ, int bay) {
    const auto& palette = palettes[std::min(bay / baysPerZone, static_cast<int>(palettes.size()) - 1)];
    const float start = bay * bayLength;
    const float middle = start + bayLength * 0.5f;
    const Vec3 slab = mix(navy, palette.panels, 0.48f);
    const auto surfaceStrip = [&](MeshData& mesh, float from, float to, float left, float right, float y, Vec3 color) {
        strip(mesh, entranceZ, from, to, {left,y}, {right,y}, 1.0f, color);
    };
    constexpr float edge = 0.77f;
    constexpr int lanes = 5;
    constexpr float laneWidth = 2.0f * edge / lanes;
    for (float from : {start, middle}) {
        const float to = from + 0.5f * bayLength;
        surfaceStrip(panels, from, to, -edge, edge, -1.0f, slab);
        strip(panels, entranceZ, from, to, {-0.81f,-1.26f}, {-edge,-1.0f}, 1.0f, slab);
        strip(panels, entranceZ, from, to, {edge,-1.0f}, {0.81f,-1.26f}, 1.0f, slab);
        strip(panels, entranceZ, from, to, {0.81f,-1.26f}, {-0.81f,-1.26f}, 1.0f, slab);
        for (int lane = 0; lane < lanes; ++lane) {
            const float left = -edge + lane * laneWidth;
            const bool pale = (lane + bay + (from == middle)) % 2 == 0;
            const auto tile = shade(mix(palette.panels, ice, pale ? 0.22f : 0.12f), pale ? 0.78f : 0.67f);
            surfaceStrip(panels, from + 0.10f, to - 0.10f, left + 0.006f, left + laneWidth - 0.006f, -0.991f, tile);
            if (lane > 0) {
                surfaceStrip(panels, from + 0.86f, from + 3.38f, left - 0.004f, left + 0.004f,
                             -0.986f, mix(ice, palette.panels, 0.33f));
            }
        }
        for (float side : {-1.0f, 1.0f}) {
            const float outer = side * edge;
            const float inner = side * (edge - 0.027f);
            surfaceStrip(lights, from, to, std::min(inner, outer), std::max(inner, outer),
                         -0.979f, shade(palette.light, 0.74f));
        }
    }
    for (float side : {-1.0f, 1.0f}) {
        const auto foot = surface(entranceZ, middle, {side * 0.77f,-1}, 1.0f);
        block(panels, offset(foot, {0,-0.15f,0}), {0.28f,0.66f,0.70f}, slab);
        block(lights, offset(foot, {0,0.50f,0}), {0.32f,0.085f,0.56f},
              bay % 4 == 0 ? palette.accent : palette.light);
    }
}

MeshData makeSky() {
    MeshData sky;
    struct SkyBand { float elevation; Vec3 color; };
    constexpr std::array bands{
        SkyBand{-1.56f,{0.22f,0.46f,0.86f}}, SkyBand{-0.32f,{0.38f,0.65f,0.96f}},
        SkyBand{0.03f,{0.59f,0.83f,1.00f}}, SkyBand{0.24f,{0.22f,0.60f,1.00f}},
        SkyBand{0.67f,{0.07f,0.38f,0.94f}}, SkyBand{1.56f,{0.035f,0.22f,0.76f}},
    };
    constexpr int sides = 32;
    const auto point = [](int index, float elevation) -> Vec3 {
        const float azimuth = 2.0f * std::numbers::pi_v<float> * index / sides;
        const float radius = skyRadius * std::cos(elevation);
        return {radius * std::cos(azimuth), skyRadius * std::sin(elevation), radius * std::sin(azimuth)};
    };
    for (std::size_t i = 1; i < bands.size(); ++i) {
        const auto& lower = bands[i - 1];
        const auto& upper = bands[i];
        for (int side = 0; side < sides; ++side) {
            face(sky, {{point(side, lower.elevation), point(side + 1, lower.elevation),
                        point(side + 1, upper.elevation), point(side, upper.elevation)}}, lower.color);
            for (std::size_t vertex = sky.vertices.size() - 2; vertex < sky.vertices.size(); ++vertex) {
                std::copy(upper.color.begin(), upper.color.end(), sky.vertices[vertex].color);
            }
        }
    }
    return sky;
}

void buildScenery(MeshData& scenery, float entranceZ, int section) {
    constexpr Vec3 cloud{0.93f,0.97f,1.0f};
    constexpr Vec3 cloudShade{0.73f,0.82f,0.96f};
    for (float side : {-1.0f, 1.0f}) {
        for (int layer = 0; layer < 3; ++layer) {
            const float start = section * bayLength;
            const float dz = 6.0f + static_cast<float>((section * 17 + layer * 13) % 40);
            const float edge = 27.0f + layer * 28.0f + (section * 13 % 14);
            const float altitude = -13.0f + layer * 7.0f + 11.0f * std::sin(section * 0.51f + side + layer);
            const auto center = deckPoint(entranceZ, start + dz, side * edge, altitude);
            const float size = 1.0f + 0.24f * layer;
            block(scenery, center, shade({9.2f,1.45f,4.35f}, size), cloudShade);
            block(scenery, offset(center, shade({-2.15f,1.45f,0.36f}, size)),
                  shade({5.2f,1.72f,3.7f}, size), cloud);
            block(scenery, offset(center, shade({4.55f,1.0f,-0.56f}, size)),
                  shade({4.35f,1.17f,3.35f}, size), cloud);
            block(scenery, offset(center, shade({-3.15f,3.0f,0.78f}, size)),
                  shade({2.3f,0.95f,2.2f}, size), cloud);
        }
    }
    const float side = section % 8 == 0 ? -1.0f : 1.0f;
    const float at = section * bayLength + 49.0f;
    const auto island = deckPoint(entranceZ, at, side * (26.0f + section % 7), -17.5f);
    block(scenery, offset(island, {0,-4.5f,0}), {4.6f,3.2f,5.6f}, {0.39f,0.29f,0.52f});
    block(scenery, offset(island, {0,-1.4f,0}), {7.1f,2.9f,8.6f}, {0.55f,0.42f,0.65f});
    block(scenery, offset(island, {0,1.8f,0}), {7.4f,0.63f,8.8f}, {0.31f,0.88f,0.47f});
    for (float x : {-3.3f, 2.8f}) {
        const float z = 0.86f * x;
        block(scenery, offset(island, {x,3.7f,z}), {0.39f,1.6f,0.39f}, {0.31f,0.20f,0.23f});
        block(scenery, offset(island, {x,5.6f,z}), {1.46f,1.63f,1.46f}, {0.16f,0.66f,0.37f});
        block(scenery, offset(island, {x + 0.13f,7.07f,z}), {0.91f,0.62f,0.92f}, {0.28f,0.84f,0.43f});
    }
}

void addMesh(Engine& engine, Scene& scene, MeshData mesh, MaterialResource material, bool visible = true) {
    auto& resources = engine.resources();
    const auto model = resources.add(ModelData{{{resources.add(std::move(mesh)), material}}});
    engine.upload(model);
    scene.instances.push_back({.model = model, .visible = visible, .castsDirectionalShadow = false});
}

MeshData makeRider() {
    MeshData mesh;
    constexpr Vec3 suit{0.13f,0.21f,0.61f};
    constexpr Vec3 jacket{0.98f,0.36f,0.08f};
    block(mesh, {0,-0.55f,0}, {0.42f,0.071f,0.67f}, navy);
    block(mesh, {0,-0.495f,0}, {0.39f,0.038f,0.61f}, {0.18f,0.86f,0.95f});
    block(mesh, {0,-0.02f,-0.045f}, {0.28f,0.235f,0.15f}, jacket);
    block(mesh, {0,0.29f,-0.075f}, {0.207f,0.168f,0.183f}, ice);
    block(mesh, {0,0.305f,-0.15f}, {0.218f,0.062f,0.126f}, suit);
    block(mesh, {0,0.018f,0.132f}, {0.121f,0.103f,0.028f}, navy);
    block(mesh, {0,0.018f,0.164f}, {0.066f,0.037f,0.010f}, {0.05f,0.98f,0.87f});
    for (float side : {-1.0f, 1.0f}) {
        block(mesh, {side * 0.386f,-0.025f,0.005f}, {0.097f,0.168f,0.115f}, jacket);
        block(mesh, {side * 0.386f,-0.212f,-0.043f}, {0.093f,0.053f,0.095f}, ice);
        block(mesh, {side * 0.148f,-0.312f,side * 0.123f}, {0.111f,0.120f,0.116f}, suit);
        block(mesh, {side * 0.148f,-0.444f,side * 0.123f - 0.058f}, {0.121f,0.045f,0.182f}, ice);
    }
    return mesh;
}

MeshData makeObstacle() {
    MeshData mesh;
    constexpr Vec3 boots{0.055f,0.070f,0.16f};
    constexpr Vec3 jacket{0.95f,0.13f,0.13f};
    constexpr Vec3 safety{1.0f,0.71f,0.07f};
    constexpr Vec3 skin{0.98f,0.69f,0.43f};
    block(mesh, {0,0.05f,0}, {1.22f,0.045f,0.69f}, boots);
    for (float side : {-1.0f, 1.0f}) {
        block(mesh, {side * 0.32f,0.23f,0.08f}, {0.25f,0.17f,0.39f}, boots);
        block(mesh, {side * 0.32f,0.65f,0}, {0.21f,0.36f,0.25f}, {0.16f,0.23f,0.43f});
        block(mesh, {side * 0.90f,1.39f,0.035f}, {0.29f,0.43f,0.26f}, jacket);
        block(mesh, {side * 0.91f,0.99f,0.10f}, {0.27f,0.18f,0.24f}, skin);
        block(mesh, {side * 0.93f,1.67f,0.06f}, {0.285f,0.082f,0.252f}, safety);
    }
    block(mesh, {0,1.37f,0}, {0.59f,0.53f,0.32f}, jacket);
    block(mesh, {0,1.36f,0.343f}, {0.58f,0.091f,0.024f}, safety);
    block(mesh, {0,2.17f,0.04f}, {0.414f,0.338f,0.345f}, skin);
    block(mesh, {0,2.28f,0.397f}, {0.382f,0.101f,0.042f}, boots);
    for (float x : {-0.15f, 0.15f}) {
        block(mesh, {x,2.28f,0.444f}, {0.076f,0.045f,0.012f}, ice);
    }
    block(mesh, {0,2.06f,0.392f}, {0.095f,0.024f,0.01f}, boots);
    block(mesh, {0,2.54f,0.015f}, {0.47f,0.216f,0.395f}, safety);
    block(mesh, {0,2.46f,0.335f}, {0.47f,0.077f,0.244f}, safety);
    return mesh;
}

void drawLabel(ImDrawList& draw, ImVec2 center, const char* text, ImU32 tint) {
    const auto size = ImGui::CalcTextSize(text);
    const ImVec2 origin{center.x - 0.5f * size.x, center.y};
    draw.AddRectFilled({origin.x - 12.0f, origin.y - 5.0f},
                       {origin.x + size.x + 12.0f, origin.y + size.y + 5.0f},
                       IM_COL32(12, 15, 38, 218), 6.0f);
    draw.AddText(origin, tint, text);
}

}

TunnelRush::TunnelRush(Engine& engine, Scene& scene, float entranceZ)
    : entranceZ_(entranceZ),
      launchHint_(engine.bindingName(InputAction::Interact) + "   Launch Sky Rush"),
      steeringHint_(engine.bindingName(InputAction::Left) + " / " + engine.bindingName(InputAction::Right) +
                    "   Dodge NPCs     |     Esc   Return") {
    auto& resources = engine.resources();
    const auto plastic = resources.add(MaterialData{.shading = Shading::Unlit});
    const auto neon = resources.add(MaterialData{.shading = Shading::Unlit, .emissiveStrength = 1.85f});
    constexpr int baysPerMesh = 4;
    for (int start = 0; start < bayCount; start += baysPerMesh) {
        MeshData panels, lights, scenery;
        if (start == 0) buildChute(panels, lights, entranceZ);
        for (int bay = std::max(1, start); bay < start + baysPerMesh; ++bay) {
            buildSkyBay(panels, lights, entranceZ, bay);
        }
        buildScenery(scenery, entranceZ, start);
        const auto model = resources.add(ModelData{{{resources.add(std::move(panels)), plastic},
                                                    {resources.add(std::move(lights)), neon},
                                                    {resources.add(std::move(scenery)), plastic}}});
        engine.upload(model);
        scene.instances.push_back({.model = model, .castsDirectionalShadow = false});
    }

    MeshData frame, lamps;
    const auto center = route(entranceZ, 0.0f);
    // A dark collar fills the corners between the octagonal tunnel and the station's rectangular cutout.
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const auto outer = [&](std::size_t index) {
            constexpr std::array<Point, 8> collar{{
                {-0.78f,-1.0f}, {0.78f,-1.0f}, {1.0f,-1.0f}, {1.0f,1.0f},
                {0.78f,1.0f}, {-0.78f,1.0f}, {-1.0f,1.0f}, {-1.0f,-1.0f},
            }};
            const auto p = collar[index];
            return offset(center, {p[0] * (entranceHalfWidth + 0.08f), p[1] * 1.42f, 0.045f});
        };
        const auto j = (i + 1) % profile.size();
        face(frame, {{outer(i), outer(j), surface(entranceZ, -0.045f, profile[j], 0.986f),
                     surface(entranceZ, -0.045f, profile[i], 0.986f)}}, navy);
    }
    for (float side : {-1.0f, 1.0f}) {
        const float x = side * (entranceHalfWidth + 0.10f);
        block(frame, {x,1.35f,entranceZ + 0.09f}, {0.13f,1.37f,0.09f}, navy);
        for (int step = 0; step < 5; ++step) {
            const float y = 0.33f + step * 0.46f;
            block(lamps, {x,y,entranceZ + 0.194f}, {0.075f,0.154f,0.022f},
                  palettes[step].light);
        }
    }
    block(frame, {0,2.74f,entranceZ + 0.09f}, {1.69f,0.10f,0.09f}, navy);
    block(lamps, {0,2.74f,entranceZ + 0.194f}, {1.46f,0.028f,0.020f}, palettes.front().light);
    for (int mark = 0; mark < 3; ++mark) {
        const float z = entranceZ + 0.43f + mark * 0.44f;
        constexpr float y = 0.045f;
        const Vec3 tip{0,y,z - 0.27f};
        const Vec3 inner{0,y,z - 0.14f};
        face(lamps, {{{-0.41f,y,z + 0.13f}, inner, tip, {-0.41f,y,z}}}, palettes.front().light);
        face(lamps, {{inner, {0.41f,y,z + 0.13f}, {0.41f,y,z}, tip}}, palettes.front().light);
    }
    addMesh(engine, scene, std::move(frame), plastic);
    addMesh(engine, scene, std::move(lamps), neon);

    MeshData end, exitLights;
    buildSkyBay(end, exitLights, entranceZ, bayCount);
    for (int across = 0; across < 18; ++across) {
        constexpr float step = 1.54f / 18.0f;
        const float a = -0.77f + across * step;
        for (int row = 0; row < 2; ++row) {
            const float from = tunnelLength - 1.70f + row * 0.85f;
            const Vec3 color = (row + across) % 2 == 0 ? ice : navy;
            strip(end, entranceZ, from, from + 0.85f, {a,-0.971f}, {a + step,-0.971f}, 1.0f, color);
        }
    }
    for (float side : {-1.0f, 1.0f}) {
        Vec3 base = deckPoint(entranceZ, tunnelLength, side * 10.2f, 0.0f);
        block(end, offset(base, {0,2.25f,0}), {0.42f,2.30f,0.46f}, navy);
        for (std::size_t i = 0; i < palettes.size(); ++i) {
            block(exitLights, offset(base, {0,0.72f + 0.60f * static_cast<float>(i),0.455f}),
                  {0.34f,0.21f,0.05f}, palettes[i].light);
        }
    }
    addMesh(engine, scene, std::move(end), plastic);
    addMesh(engine, scene, std::move(exitLights), neon);

    sky_ = scene.instances.size();
    addMesh(engine, scene, makeSky(), plastic, false);
    for (int wave = 0; firstWaveDistance + wave * waveSpacing < tunnelLength - 35.0f; ++wave) {
        const int mask = waveMasks[wave % waveMasks.size()];
        for (std::size_t lane = 0; lane < obstacleLanes.size(); ++lane) {
            if ((mask & (1 << lane)) == 0) continue;
            // Edge guards leave the bridge edge blocked. Some inner guards pace across their lane.
            const float sway = (lane > 0 && lane < 4 && wave > 0 && (wave + lane) % 3 == 0) ? 1.15f : 0.0f;
            obstacles_.push_back({firstWaveDistance + wave * waveSpacing, obstacleLanes[lane], sway,
                                  0.77f * static_cast<float>(wave + lane)});
        }
    }
    firstObstacle_ = scene.instances.size();
    addMesh(engine, scene, makeObstacle(), plastic, false);
    const auto obstacle = scene.instances.back();
    scene.instances.insert(scene.instances.end(), obstacles_.size() - 1, obstacle);

    rider_ = scene.instances.size();
    addMesh(engine, scene, makeRider(), plastic, false);
    MeshData beam;
    block(beam, {}, {1,1,1}, {1,1,1}, false);
    addMesh(engine, scene, std::move(beam), neon, false);
    const auto trailModel = scene.instances.back();
    scene.instances.insert(scene.instances.end(), ribbonCount * trailSpans - 1, trailModel);
}

bool TunnelRush::atEntrance(const WalkCamera& camera) const {
    return std::abs(camera.x) < entranceHalfWidth && camera.y < entranceHeight + 0.08f &&
           camera.z < entranceZ_ + 1.85f;
}

void TunnelRush::start(Scene& scene, const WalkCamera& camera) {
    stationCamera_ = scene.camera;
    stationAtmosphere_ = scene.atmosphere;
    stationLight_ = scene.light;
    stationLocalLights_ = scene.localLights;
    launchEye_ = {camera.x, camera.y, camera.z};
    active_ = true;
    restartTime_ = finishTime_ = 0.0f;
    scene.atmosphere = {};
    scene.atmosphere.color = {0.54f,0.74f,0.98f};
    scene.atmosphere.density = 0.0017f;
    scene.atmosphere.graphics.fog.heightFalloff = 0.0f;
    scene.atmosphere.graphics.shadows.filter = ShadowFilter::Off;
    scene.atmosphere.graphics.ambient.occlusion = OcclusionMethod::Off;
    scene.atmosphere.graphics.multisampling = stationAtmosphere_.graphics.multisampling;
    scene.atmosphere.post = {.filmic = true, .exposureEV = 0.04f, .bloom = 0.21f, .saturation = 1.08f};
    scene.light = {.intensity = 0.0f, .ambient = 0.0f};
    scene.localLights = {};
    resetRun(scene);
}

void TunnelRush::resetRun(Scene& scene) {
    time_ = distance_ = lane_ = lean_ = 0.0f;
    speed_ = 12.0f;
    trailHead_ = 0;
    trailSize_ = 0;
    frame(scene);
    updateObstacles(scene);
    updateRider(scene);
}

void TunnelRush::finish(Scene& scene, bool completed) {
    active_ = false;
    finishTime_ = completed ? 3.0f : 0.0f;
    scene.camera = stationCamera_;
    scene.atmosphere = stationAtmosphere_;
    scene.light = stationLight_;
    scene.localLights = stationLocalLights_;
    for (std::size_t i = sky_; i < rider_ + 1 + ribbonCount * trailSpans; ++i) {
        scene.instances[i].visible = false;
    }
}

void TunnelRush::update(Scene& scene, const FrameInput& input) {
    if (!active_) {
        finishTime_ = std::max(0.0f, finishTime_ - input.deltaSeconds);
        return;
    }
    if (input.escapePressed && !input.menuOpen) {
        finish(scene, false);
        return;
    }
    if (input.gameplayPaused) return;
    restartTime_ = std::max(0.0f, restartTime_ - input.deltaSeconds);
    if (restartTime_ > restartNotice - restartDelay) return;

    const float previousTime = time_;
    time_ += input.deltaSeconds;
    const float previousDistance = distance_;
    const float previousLane = lane_;
    const float previousSpeed = speed_;
    speed_ = std::lerp(12.0f, topSpeed, smooth(time_ / 2.25f));
    distance_ += 0.5f * (previousSpeed + speed_) * input.deltaSeconds;
    if (distance_ >= tunnelLength) {
        finish(scene, true);
        return;
    }
    const float bound = std::lerp(0.22f, steeringLimit, smooth(distance_ / 28.0f));
    lane_ = std::clamp(lane_ + input.moveRight * steeringSpeed * input.deltaSeconds, -bound, bound);
    if (hitObstacle(previousDistance, previousLane, previousTime)) {
        restartTime_ = restartNotice;
        resetRun(scene);
        return;
    }
    const float steer = (lane_ - previousLane) / (steeringSpeed * std::max(0.001f, input.deltaSeconds));
    lean_ = std::lerp(lean_, -0.34f * steer, 1.0f - std::exp(-11.0f * input.deltaSeconds));
    frame(scene);
    updateObstacles(scene);
    updateRider(scene);
}

float TunnelRush::Obstacle::laneAt(float seconds) const {
    return lane + sway * std::sin(seconds * 1.44f + phase);
}

bool TunnelRush::hitObstacle(float previousDistance, float previousLane, float previousTime) const {
    constexpr float halfDepth = 1.17f;
    constexpr float halfWidth = 1.69f;
    const float advance = distance_ - previousDistance;
    if (advance <= 0.0f) return false;
    for (const auto& npc : obstacles_) {
        if (npc.distance + halfDepth < previousDistance) continue;
        if (npc.distance - halfDepth > distance_) break;
        // Test lateral overlap only for the portion of the frame spent alongside the NPC.
        const float enter = std::clamp((npc.distance - halfDepth - previousDistance) / advance, 0.0f, 1.0f);
        const float leave = std::clamp((npc.distance + halfDepth - previousDistance) / advance, 0.0f, 1.0f);
        const float before = previousLane - npc.laneAt(previousTime);
        const float after = lane_ - npc.laneAt(time_);
        const float a = std::lerp(before, after, enter);
        const float b = std::lerp(before, after, leave);
        if (std::min(a, b) <= halfWidth && std::max(a, b) >= -halfWidth) return true;
    }
    return false;
}

void TunnelRush::updateObstacles(Scene& scene) const {
    for (std::size_t i = 0; i < obstacles_.size(); ++i) {
        const auto& npc = obstacles_[i];
        auto& actor = scene.instances[firstObstacle_ + i];
        actor.visible = npc.distance >= distance_ - 15.0f && npc.distance < distance_ + 184.0f;
        if (!actor.visible) continue;
        const float lane = npc.laneAt(time_);
        const auto foot = deckPoint(entranceZ_, npc.distance, lane, 0.020f);
        const auto [yaw, pitch] = aim(foot, deckPoint(entranceZ_, npc.distance + 2.0f, lane, 0.020f));
        actor.transform = {.position = foot, .rotation = {-pitch, -yaw, 0.035f * npc.sway * std::cos(time_ * 1.44f + npc.phase)}};
    }
}

void TunnelRush::frame(Scene& scene) const {
    const float outdoors = smooth((distance_ - 11.0f) / 23.0f);
    const float chase = std::lerp(2.5f, 7.4f, outdoors);
    const float height = std::lerp(1.80f, 4.0f, outdoors);
    const auto follow = deckPoint(entranceZ_, distance_ - chase, 0.79f * lane_, height);
    const auto eye = mix(launchEye_, follow, smooth(time_ / 0.42f));
    const float lookAhead = std::lerp(8.0f, 29.0f, outdoors);
    const auto target = deckPoint(entranceZ_, distance_ + lookAhead, 0.38f * lane_, std::lerp(1.35f, 2.45f, outdoors));
    const auto [yaw, pitch] = aim(eye, target);
    scene.camera.view = Mat4::rotationZ(-0.23f * lean_) * Mat4::rotationX(pitch) * Mat4::rotationY(yaw) *
                        Mat4::translation(-eye[0], -eye[1], -eye[2]);
    scene.camera.verticalFov = std::lerp(stationCamera_.verticalFov, 1.21f, smooth(time_ / 2.0f));
    scene.camera.farPlane = 304.0f;
    auto& sky = scene.instances[sky_];
    sky.visible = true;
    sky.transform.position = eye;
}

void TunnelRush::updateRider(Scene& scene) {
    const auto riderPoint = [&](float distance, float lane) {
        const float height = std::lerp(1.32f, 1.13f, smooth(distance / 22.0f));
        return deckPoint(entranceZ_, distance, lane, height + 0.055f * std::sin(distance * 0.22f));
    };
    auto& rider = scene.instances[rider_];
    rider.visible = true;
    rider.transform.position = riderPoint(distance_, lane_);
    const auto [yaw, pitch] = aim(rider.transform.position, riderPoint(distance_ + 2.4f, lane_));
    rider.transform.rotation = {-pitch, -yaw, lean_};

    const auto matrix = rider.transform.matrix();
    TrailPoint current{.distance = distance_, .emitters = {}};
    for (std::size_t ribbon = 0; ribbon < ribbonCount; ++ribbon) {
        const float x = ribbon == 0 ? -0.29f : 0.29f;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            current.emitters[ribbon][axis] = matrix.columns[3][axis] + x * matrix.columns[0][axis] -
                0.55f * matrix.columns[1][axis] + 0.66f * matrix.columns[2][axis];
        }
    }
    if (trailSize_ == 0) {
        trail_[0] = current;
        trailSize_ = 1;
    }
    for (float sample = trail_[trailHead_].distance + trailSpacing; sample <= distance_; sample += trailSpacing) {
        const float t = (sample - exhaust_.distance) / (distance_ - exhaust_.distance);
        trailHead_ = (trailHead_ + 1) % trail_.size();
        trailSize_ = std::min(trail_.size(), trailSize_ + 1);
        auto& point = trail_[trailHead_];
        point.distance = sample;
        for (std::size_t ribbon = 0; ribbon < ribbonCount; ++ribbon) {
            point.emitters[ribbon] = mix(exhaust_.emitters[ribbon], current.emitters[ribbon], t);
        }
    }
    exhaust_ = current;

    for (std::size_t ribbon = 0; ribbon < ribbonCount; ++ribbon) {
        auto newer = current.emitters[ribbon];
        for (std::size_t i = 0; i < trailSpans; ++i) {
            auto& segment = scene.instances[rider_ + 1 + ribbon * trailSpans + i];
            segment.visible = i < trailSize_;
            if (!segment.visible) continue;
            const auto oldPoint = trail_[(trailHead_ + trail_.size() - i) % trail_.size()];
            const auto& older = oldPoint.emitters[ribbon];
            const auto delta = offset(newer, shade(older, -1.0f));
            const float length = std::hypot(delta[0], delta[1], delta[2]);
            if (length < 0.008f) {
                segment.visible = false;
                continue;
            }
            const auto [beamYaw, beamPitch] = aim(older, newer);
            const float age = std::clamp((distance_ - oldPoint.distance) / (trailSpacing * trailSpans), 0.0f, 1.0f);
            const float width = std::lerp(0.105f, 0.024f, age);
            segment.transform = {mix(older, newer, 0.5f), {-beamPitch, -beamYaw, 0},
                                 {width, width * 0.48f, (length + 0.035f) * 0.5f}};
            constexpr std::array rainbow{Vec3{0.05f,1.0f,0.99f}, Vec3{0.16f,0.49f,1.0f},
                Vec3{0.58f,0.14f,1.0f}, Vec3{1.0f,0.08f,0.61f}, Vec3{1.0f,0.28f,0.13f},
                Vec3{1.0f,0.82f,0.08f}, Vec3{0.40f,1.0f,0.10f}};
            const float hue = std::fmod(oldPoint.distance * 0.23f + ribbon * 2.5f, static_cast<float>(rainbow.size()));
            const auto index = static_cast<std::size_t>(hue);
            segment.tint = shade(mix(rainbow[index], rainbow[(index + 1) % rainbow.size()], hue - index),
                                 std::lerp(1.0f, 0.27f, age * age));
            newer = older;
        }
    }
}

void TunnelRush::drawHud(bool entranceNearby) const {
    const auto& viewport = *ImGui::GetMainViewport();
    const auto origin = viewport.WorkPos;
    const auto size = viewport.WorkSize;
    if (size.x < 280.0f || size.y < 150.0f) return;
    const float center = origin.x + size.x * 0.5f;
    auto& draw = *ImGui::GetForegroundDrawList();
    constexpr auto cyan = IM_COL32(132, 245, 255, 255);
    if (active_) {
        const float fade = 1.0f - smooth((tunnelLength - distance_) / 24.0f);
        if (fade > 0.0f) {
            draw.AddRectFilled(origin, {origin.x + size.x, origin.y + size.y},
                               IM_COL32(12, 8, 30, static_cast<int>(fade * 255.0f)));
        }
        char status[96];
        std::snprintf(status, sizeof(status), "SKY RUSH     %04.0f / %.0f m     %02.0f m/s",
                      distance_, tunnelLength, speed_);
        drawLabel(draw, {center, origin.y + 24.0f}, status, cyan);
        const float bar = std::min(290.0f, size.x - 38.0f);
        const float left = center - bar * 0.5f;
        const float y = origin.y + 24.0f + ImGui::GetTextLineHeight() + 9.0f;
        draw.AddRectFilled({left,y}, {left + bar,y + 4.0f}, IM_COL32(19, 22, 52, 230), 2.0f);
        draw.AddRectFilled({left,y}, {left + bar * distance_ / tunnelLength,y + 4.0f}, cyan, 2.0f);
        if (restartTime_ > 0.0f) {
            drawLabel(draw, {center, origin.y + size.y - 48.0f}, "NPC hit. Back to the start.", IM_COL32(255,205,135,255));
        } else if (time_ < 6.0f) {
            drawLabel(draw, {center, origin.y + size.y - 48.0f}, steeringHint_.c_str(), IM_COL32_WHITE);
        }
    } else if (finishTime_ > 0.0f) {
        drawLabel(draw, {center, origin.y + size.y - 52.0f}, "Sky Rush complete   |   1,200 m", cyan);
    } else if (entranceNearby) {
        drawLabel(draw, {center, origin.y + size.y - 52.0f}, launchHint_.c_str(), cyan);
    }
}

}
