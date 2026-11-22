#include "samples/pump_station.hpp"

#include "engine/assets/cooked_model.hpp"
#include "samples/light_controls.hpp"
#include "samples/station_challenge.hpp"
#include "samples/walk_camera.hpp"

#include <SDL3/SDL_filesystem.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace diver::samples {
namespace {

using Vec3 = std::array<float, 3>;
constexpr Vec3 white{1, 1, 1};
constexpr Vec3 inactiveLensColor{0.14f, 0.14f, 0.14f};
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
constexpr std::size_t ceilingLight = localLightCount;
constexpr std::size_t pedestalLight = ceilingLight + 1;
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
    const float c = std::cos(roll);
    const float s = std::sin(roll);
    const auto rotate = [c, s](Vec3 p) -> Vec3 {
        return {c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]};
    };
    for (std::size_t face = 0; face < faces.size(); ++face) {
        std::array<Vec3, 4> points{};
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto& corner = corners[faces[face][i]];
            auto p = rotate({corner[0] * half[0], corner[1] * half[1], corner[2] * half[2]});
            points[i] = {p[0] + center[0], p[1] + center[1], p[2] + center[2]};
        }
        quad(mesh, points, rotate(normals[face]), color);
    }
}

struct ProfilePoint {
    float depth;
    float radius;
};

enum class Axis { Forward, Up };

// Revolve a cross-section around +Z or +Y, splitting the UV seam and the profile bends.
void lathe(MeshData& mesh, Vec3 center, std::initializer_list<ProfilePoint> profile,
           Axis axis = Axis::Forward, uint32_t sides = 40) {
    const auto orient = [axis](Vec3 p) -> Vec3 {
        return axis == Axis::Up ? Vec3{p[0], p[2], -p[1]} : p;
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
            const auto normal = orient({(z1 - z0) * c, (z1 - z0) * s, r0 - r1});
            const auto tangent = orient(z0 == z1 ? Vec3{1,0,0} : Vec3{-s,c,0});
            for (const bool end : {false, true}) {
                const auto& point = end ? *(start + 1) : *start;
                const Vec3 local{point.radius * c, point.radius * s, point.depth};
                const auto p = orient(local);
                auto v = vertex({p[0] + center[0], p[1] + center[1], p[2] + center[2]}, normal);
                const bool cap = z0 == z1;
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

using Glyph = std::array<uint8_t, 7>;

Glyph glyph(char letter) {
    switch (letter) {
    case 'A': return {14,17,17,31,17,17,17};
    case 'D': return {30,17,17,17,17,17,30};
    case 'E': return {31,16,16,30,16,16,31};
    case 'I': return {31,4,4,4,4,4,31};
    case 'M': return {17,27,21,21,17,17,17};
    case 'N': return {17,25,25,21,19,19,17};
    case 'O': return {14,17,17,17,17,17,14};
    case 'P': return {30,17,17,30,16,16,16};
    case 'R': return {30,17,17,30,20,18,17};
    case 'S': return {15,16,16,14,1,1,30};
    case 'T': return {31,4,4,4,4,4,4};
    case 'U': return {17,17,17,17,17,17,14};
    case 'V': return {17,17,17,17,17,10,4};
    case 'W': return {17,17,17,21,21,21,10};
    case '0': return {14,17,19,21,25,17,14};
    case '1': return {4,12,4,4,4,4,14};
    case '2': return {14,17,1,2,4,8,31};
    default: return {};
    }
}

void lettering(MeshData& mesh, std::string_view text, Vec3 bottomLeft, float size) {
    auto [left, bottom, z] = bottomLeft;
    for (const char letter : text) {
        const auto rows = glyph(letter);
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const float y = bottom + size * static_cast<float>(rows.size() - 1 - row);
            for (int col = 0; col < 5; ++col) {
                if (rows[row] & (16 >> col)) {
                    const float x = left + size * static_cast<float>(col);
                    quad(mesh, {{{x,y,z}, {x + size,y,z}, {x + size,y + size,z}, {x,y + size,z}}}, {0,0,1});
                }
            }
        }
        left += size * 6.0f;
    }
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
    MaterialResource ink;
    MaterialResource cyan;
    MaterialResource lens;
    MaterialResource wall;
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

StationAssets loadStationAssets(Engine& engine) {
    const char* base = SDL_GetBasePath();
    if (!base) throw std::runtime_error("Cannot locate the executable's asset directory");
    const auto directory = std::filesystem::path(std::u8string(
        reinterpret_cast<const char8_t*>(base)));
    auto& r = engine.resources();
    std::vector<std::string> paths;
    const auto asset = loadCookedModel(r, directory / "assets/pump_station.diver", &paths);
    const auto& parts = r.get(asset).parts;

    ModelData pumpModel;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (paths[i].starts_with("/Pump Assembly/")) pumpModel.parts.push_back(parts[i]);
    }
    const auto pump = r.add(std::move(pumpModel));
    engine.upload(pump);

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
    const auto enamel = material("/Station Surfaces/Powder-Coated Steel");
    const auto lens = material("/Station Surfaces/Prismatic Diffuser");
    return {pump, {
        material("/Station Surfaces/Diamond-Tread Deck"),
        material("/Pump Assembly/Concrete Foundation"),
        enamel,
        tinted(enamel, {0.23f, 0.86f, 0.77f}),
        material("/Pump Assembly/Machined Flanges"),
        material("/Pump Assembly/Safety Bands"),
        r.add(MaterialData{Shading::Unlit, {0.53f, 0.78f, 0.77f}}),
        tinted(lens, statusColor),
        lens,
        material("/Station Surfaces/Service Room Concrete"),
        material("/Station Surfaces/Printed Placards"),
    }};
}

// Bake contact darkening into the deck so the floor reads under moving light.
void deckSurface(MeshData& mesh, float x, float tone) {
    const auto contact = [](Vec3 p, Vec3 object, float halfX, float halfZ) {
        const float dx = std::max(0.0f, std::abs(p[0] - object[0]) - halfX);
        const float dz = std::max(0.0f, std::abs(p[2] - object[2]) - halfZ);
        return 1.0f - 0.64f * std::exp(-4.2f * std::hypot(dx, dz));
    };
    constexpr int columns = 8;
    constexpr int rows = 36;
    for (int row = 0; row < rows; ++row) {
        const float front = 4.32f - 8.58f * static_cast<float>(row) / rows;
        const float back = 4.32f - 8.58f * static_cast<float>(row + 1) / rows;
        for (int column = 0; column < columns; ++column) {
            const float left = x - 0.985f + 1.97f * static_cast<float>(column) / columns;
            const float right = x - 0.985f + 1.97f * static_cast<float>(column + 1) / columns;
            quad(mesh, {{{left,0.03f,front}, {right,0.03f,front},
                         {right,0.03f,back}, {left,0.03f,back}}}, {0,1,0});
            const auto end = mesh.vertices.end();
            for (auto v = end - 4; v != end; ++v) {
                const Vec3 p{v->position[0], v->position[1], v->position[2]};
                float shade = tone * contact(p, consolePosition, 0.94f, 0.64f);
                for (const auto& pump : pumpTransforms) {
                    shade *= contact(p, pump.position, 1.97f * pump.scale[0], 1.68f * pump.scale[2]);
                }
                std::fill_n(v->color, 3, shade);
            }
        }
    }
}

ModelResource buildStation(Engine& engine, const Materials& m, bool enclosed) {
    MeshData deck, concrete, panels, metal, safety, ink, cyan;
    box(concrete, {0,-0.46f,0}, {7.4f,0.27f,4.55f}, {0.63f,0.72f,0.80f});
    box(concrete, {0,-0.21f,0}, {7.15f,0.20f,4.4f});
    box(panels, {0,-0.18f,4.4f}, {7.17f,0.05f,0.05f}, {0.26f,0.36f,0.46f});
    box(safety, {0,-0.18f,4.46f}, {6.78f,0.026f,0.025f});
    for (int tile = -3; tile <= 3; ++tile) {
        const float x = static_cast<float>(tile) * 2.0f;
        const float tone = tile % 2 == 0 ? 0.83f : 0.70f;
        if (enclosed) {
            box(deck, {x,-0.0015f,0.03f}, {0.985f,0.0285f,4.29f}, {tone,tone,tone});
            deckSurface(deck, x, tone);
        } else {
            box(deck, {x,0,0.03f}, {0.985f,0.03f,4.29f}, {tone,tone,tone});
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
        }
        for (int stripe = 0; stripe < 8; ++stripe) {
            const float xStripe = side * (1.14f + 0.64f * static_cast<float>(stripe));
            box(safety, {xStripe,0.033f,3.38f}, {0.21f,0.008f,0.045f});
        }
    }

    if (!enclosed) {
        box(panels, {0,1.82f,-4.25f}, {7.14f,1.84f,0.18f}, {0.58f,0.69f,0.79f});
        box(panels, {0,3.68f,-4.25f}, {7.23f,0.09f,0.24f}, {0.32f,0.41f,0.50f});
        for (int bay = -3; bay <= 3; ++bay) {
            const float x = static_cast<float>(bay) * 2.0f;
            box(panels, {x,1.84f,-4.06f}, {0.96f,1.66f,0.08f});
            box(metal, {x,0.28f,-3.97f}, {0.84f,0.045f,0.045f});
        }
    }
    for (float x : {-5.75f, 5.75f}) {
        if (enclosed) box(panels, {x,2.57f,-4.12f}, {0.72f,0.51f,0.17f}, {0.49f,0.51f,0.49f});
        box(metal, {x,2.57f,-3.93f}, {0.68f,0.47f,0.06f}, {0.50f,0.62f,0.67f});
        box(panels, {x,2.57f,-3.86f}, {0.59f,0.39f,0.02f}, {0.23f,0.32f,0.44f});
        for (int slat = -2; slat <= 2; ++slat) {
            const float y = 2.57f + 0.14f * static_cast<float>(slat);
            box(metal, {x,y,-3.82f}, {0.54f,0.023f,0.034f}, {0.60f,0.71f,0.75f});
        }
        box(safety, {x,3.00f,-3.86f}, {0.68f,0.025f,0.025f});
    }
    box(panels, {0,2.75f,-3.88f}, {2.29f,0.76f,0.13f}, {0.18f,0.28f,0.36f});
    box(metal, {0,3.48f,-3.73f}, {2.29f,0.025f,0.035f});
    auto& r = engine.resources();
    if (enclosed) {
        placard(ink, {{{-2.23f,2.03f,-3.747f}, {2.23f,2.03f,-3.747f},
                       {2.23f,3.47f,-3.747f}, {-2.23f,3.47f,-3.747f}}}, {0,0,1}, stationSign);
        return upload(engine, {{r.add(std::move(deck)), m.deck}, {r.add(std::move(concrete)), m.concrete},
                               {r.add(std::move(panels)), m.enamel}, {r.add(std::move(metal)), m.metal},
                               {r.add(std::move(safety)), m.safety}, {r.add(std::move(ink)), m.placards}});
    }
    box(cyan, {-1.98f,2.80f,-3.738f}, {0.032f,0.47f,0.018f});
    lettering(ink, "DIVER", {-1.57f,2.69f,-3.738f}, 0.105f);
    lettering(ink, "PUMP STATION", {-1.57f,2.27f,-3.738f}, 0.043f);
    return upload(engine, {{r.add(std::move(deck)), m.deck}, {r.add(std::move(concrete)), m.concrete},
                           {r.add(std::move(panels)), m.enamel}, {r.add(std::move(metal)), m.metal},
                           {r.add(std::move(safety)), m.safety}, {r.add(std::move(ink)), m.ink},
                           {r.add(std::move(cyan)), m.cyan}});
}

ModelResource buildRoom(Engine& engine, const Materials& m) {
    MeshData walls, concrete, housings, hardware, signs;
    const float depth = (roomEntry - roomBack) / 2.0f;
    const float middle = (roomBack + roomEntry) / 2.0f;
    const auto wall = [&](Vec3 left, Vec3 right, Vec3 inward, float spans) {
        quad(walls, {{left, right, {right[0], roomHeight, right[2]},
                                  {left[0], roomHeight, left[2]}}}, inward);
        auto* face = walls.vertices.data() + walls.vertices.size() - 4;
        face[0].uv[0] = face[3].uv[0] = 0.0f;
        face[1].uv[0] = face[2].uv[0] = spans;
        face[0].uv[1] = face[1].uv[1] = 1.0f;
        face[2].uv[1] = face[3].uv[1] = 0.0f;
    };
    wall({-roomHalfWidth,0,roomBack}, {roomHalfWidth,0,roomBack}, {0,0,1}, 4);
    wall({roomHalfWidth,0,roomEntry}, {-roomHalfWidth,0,roomEntry}, {0,0,-1}, 4);
    wall({-roomHalfWidth,0,roomEntry}, {-roomHalfWidth,0,roomBack}, {1,0,0}, 3);
    wall({roomHalfWidth,0,roomBack}, {roomHalfWidth,0,roomEntry}, {-1,0,0}, 3);

    box(concrete, {0,-0.15f,middle}, {roomHalfWidth,0.15f,depth}, {0.62f,0.63f,0.57f});
    box(concrete, {0,roomHeight + 0.16f,middle}, {roomHalfWidth,0.16f,depth}, {0.76f,0.77f,0.69f});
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
        box(housings, {wallX,0.11f,middle}, {0.065f,0.11f,depth}, {0.48f,0.50f,0.47f});
        box(hardware, {wallX,3.46f,middle}, {0.051f,0.031f,depth}, {0.56f,0.55f,0.46f});
        box(housings, {side * 4.65f,4.28f,middle}, {0.33f,0.23f,depth}, {0.49f,0.53f,0.53f});
        for (float z : {-2.7f, 1.8f, 6.5f}) {
            box(hardware, {side * 4.65f,4.24f,z}, {0.36f,0.242f,0.038f}, {0.5f,0.52f,0.49f});
            box(hardware, {wallX,3.46f,z}, {0.074f,0.056f,0.048f}, {0.5f,0.52f,0.49f});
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
        }
    }

    for (const auto& pump : pumpTransforms) {
        const float outlet = pump.position[1] + 3.68f * pump.scale[1];
        const Vec3 exit{pump.position[0], outlet, pump.position[2] - 1.05f * pump.scale[2]};
        const float rise = roomHeight - outlet;
        lathe(housings, exit, {{-0.012f,0.39f}, {rise,0.39f}}, Axis::Up, 36);
        lathe(hardware, exit, {{rise - 0.20f,0.39f}, {rise - 0.20f,0.47f},
                              {rise - 0.13f,0.47f}, {rise - 0.13f,0.39f}}, Axis::Up, 36);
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
    return upload(engine, {{r.add(std::move(walls)), m.wall}, {r.add(std::move(concrete)), m.concrete},
                           {r.add(std::move(housings)), m.enamel}, {r.add(std::move(hardware)), m.metal},
                           {r.add(std::move(signs)), m.placards}});
}

ModelResource buildFluorescentTube(Engine& engine) {
    constexpr float radius = 0.035f;
    MeshData tube;
    lathe(tube, {}, {{-1.023f,0}, {-1.023f,radius}, {1.023f,radius}, {1.023f,0}}, Axis::Forward, 16);
    for (auto& v : tube.vertices) {
        const float shade = 0.87f - 0.10f * v.position[1] / radius;
        std::fill_n(v.color, 3, shade);
    }
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(tube)), r.add(MaterialData{Shading::Unlit})}});
}

ModelResource buildImpeller(Engine& engine, const Materials& m) {
    MeshData blades, hub;
    for (int blade = 0; blade < 7; ++blade) {
        const float a = turn * static_cast<float>(blade) / 7.0f;
        box(blades, {0.51f * std::cos(a), 0.51f * std::sin(a), 0},
            {0.39f,0.112f,0.048f}, white, a + 0.37f);
    }
    lathe(hub, {}, {{-0.06f,0.26f}, {0.073f,0.26f}, {0.16f,0.18f}, {0.16f,0}});
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(blades)), m.metal}, {r.add(std::move(hub)), m.safety}});
}

ModelResource buildConsole(Engine& engine, const Materials& m, bool enclosed) {
    MeshData housing, inset, ink;
    box(housing, {0,0.10f,0}, {0.93f,0.1f,0.63f});
    box(housing, {0,0.80f,0}, {0.71f,0.64f,0.47f});
    box(inset, {0,1.39f,0.02f}, {0.83f,0.44f,0.55f}, {0.32f,0.43f,0.50f});
    box(inset, {0,1.43f,0.565f}, {0.69f,0.29f,0.018f});
    box(housing, {0,1.86f,0.02f}, {0.73f,0.037f,0.52f});
    if (enclosed) {
        placard(ink, {{{-0.684f,1.145f,0.586f}, {0.684f,1.145f,0.586f},
                       {0.684f,1.715f,0.586f}, {-0.684f,1.715f,0.586f}}}, {0,0,1}, consoleFace);
    } else {
        const auto label = [&](std::string_view text, float x, float y, float size) {
            const float width = (6.0f * static_cast<float>(text.size()) - 1.0f) * size;
            lettering(ink, text, {x - width / 2.0f, y - 3.5f * size, 0.585f}, size);
        };
        label("E POWER", 0.0f, 1.61f, 0.016f);
        label("01", -0.29f, 1.46f, 0.017f);
        label("02", 0.28f, 1.46f, 0.017f);
    }
    for (float x : {-0.29f, 0.28f}) {
        box(housing, {x,1.29f,0.59f}, {0.17f,0.056f,0.025f});
    }
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(housing)), m.casing}, {r.add(std::move(inset)), m.enamel},
                           {r.add(std::move(ink)), enclosed ? m.placards : m.ink}});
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

bool clearDeck(float x, float z, bool pedestals = false) {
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
    if (pedestals) {
        for (const auto zone : pulseZones) {
            const auto position = pedestalPosition(zone);
            if (std::hypot(x - position[0], z - position[2]) < pedestalClearance) return false;
        }
    }
    return true;
}

void walkDeck(WalkCamera& camera, const FrameInput& input, bool pulseMode = false) {
    const float previousX = camera.x;
    const float previousZ = camera.z;
    camera.update(input);
    camera.x = std::clamp(camera.x, -6.54f, 6.54f);
    camera.z = std::clamp(camera.z, -3.72f, pulseMode ? roomEntry - 0.47f : 4.06f);
    camera.y = std::clamp(camera.y, 0.35f, 4.0f);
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

struct Benchmark {
    Clock::time_point start{}, previous{};
    float seconds{};
    std::vector<double> intervals, cpu, gpu, shadowGpu;
    FrameStats peak;

    void updateCamera(WalkCamera& camera) {
        if (start == Clock::time_point{}) start = Clock::now();
        seconds = std::chrono::duration<float>(Clock::now() - start).count();
        struct Keyframe { float time; Vec3 eye, target; };
        constexpr Keyframe route[]{
            {0, {4.7f,6.4f,15.9f}, {0,1.2f,0}},
            {16, {2.2f,4.1f,11.0f}, {0,1.3f,0}},
            {30, {0.0f,1.72f,3.52f}, {-3.45f,1.65f,0}},
            {46, {-3.42f,1.72f,2.25f}, {-3.45f,1.65f,-0.42f}},
            {58, {-5.01f,1.78f,2.04f}, {-2.9f,1.6f,-0.5f}},
            {72, {0.0f,1.9f,3.65f}, {3.42f,1.65f,-0.55f}},
            {84, {4.91f,1.85f,2.1f}, {3.42f,1.65f,-0.55f}},
            {benchmarkDuration, {5.1f,2.9f,4.9f}, {0,1.4f,0}},
        };
        const auto next = std::ranges::upper_bound(route, seconds, {}, &Keyframe::time);
        const auto segmentEnd = std::min(next, std::end(route) - 1);
        const auto& a = *(segmentEnd - 1);
        const auto& b = *segmentEnd;
        const float t = std::clamp((seconds - a.time) / (b.time - a.time), 0.0f, 1.0f);
        const float blend = t * t * (3 - 2 * t);
        Vec3 eye{}, aim{};
        for (std::size_t i = 0; i < eye.size(); ++i) {
            eye[i] = std::lerp(a.eye[i], b.eye[i], blend);
            aim[i] = std::lerp(a.target[i], b.target[i], blend) - eye[i];
        }
        camera.x = eye[0];
        camera.y = eye[1];
        camera.z = eye[2];
        camera.yaw = std::atan2(aim[0], -aim[2]);
        camera.pitch = std::atan2(-aim[1], std::hypot(aim[0], aim[2]));
    }

    bool presented(const FrameStats& frame) {
        const auto now = Clock::now();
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
            peak.shadowDraws = std::max(peak.shadowDraws, frame.shadowDraws);
        }
        previous = now;
        return seconds < benchmarkDuration;
    }

    bool report() {
        if (seconds < benchmarkDuration || intervals.empty()) {
            std::fputs("Station benchmark interrupted.\n", stderr);
            return false;
        }
        const auto p95 = [](std::vector<double>& values) {
            std::ranges::sort(values);
            return values[(values.size() * 95 + 99) / 100 - 1];
        };
        std::printf("Station benchmark: %zu frames, p95 interval %.3f ms, p95 CPU %.3f ms",
                    intervals.size(), p95(intervals), p95(cpu));
        if (!gpu.empty()) std::printf(", p95 GPU %.3f ms", p95(gpu));
        else std::fputs(", GPU timestamps unavailable", stdout);
        if (!shadowGpu.empty()) std::printf(", p95 shadow pass %.3f ms GPU", p95(shadowGpu));
        std::printf(". Peak %zu visible objects, %zu parts, %zu materials, %zu draws, "
                    "%zu texture allocation bytes, %zu shadow draws.\n", peak.visibleObjects, peak.visibleParts,
                    peak.visibleMaterials, peak.draws, peak.textureBytes, peak.shadowDraws);
        return true;
    }
};

}

bool runPumpStation(bool benchmark) {
    Engine engine(benchmark ? 1920 : 1280, benchmark ? 1080 : 720,
                  benchmark ? "Diver | Station Benchmark" : "Diver | Pump Station", benchmark);
    const bool enclosed = !benchmark;
    auto& r = engine.resources();
    const auto [pump, materials] = loadStationAssets(engine);
    const auto station = buildStation(engine, materials, enclosed);
    const auto impeller = buildImpeller(engine, materials);
    const auto console = buildConsole(engine, materials, enclosed);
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
    scene.camera.verticalFov = 0.75f;
    scene.light = {
        .towardLight = {-0.32f,0.85f,0.55f},
        .intensity = 0.46f,
        .ambient = 0.19f,
        .color = {0.89f,0.95f,1.0f},
    };
    scene.atmosphere = {{0.012f,0.027f,0.041f}, 0.023f};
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
            .color = index == portWorkLight ? Vec3{0.54f,0.81f,1.0f} : Vec3{1.0f,0.83f,0.61f},
            .range = 7.5f,
            .direction = {-side * 2.0f,-1.18f,-0.93f},
            .innerConeCos = 0.86f,
            .outerConeCos = 0.56f,
        };
    }
    const auto beacon = scene.instances.size();
    scene.instances.push_back({beaconLens, {.position = beaconPosition}});
    scene.localLights[warningBeacon] = {
        .position = beaconPosition, .color = {1.0f,0.16f,0.075f}, .range = 4.6f,
    };
    auto& inspectionLight = scene.localLights[flashlightLight];
    inspectionLight = {.color = {0.90f,0.96f,1.0f}, .range = 17.0f,
                       .innerConeCos = 0.974f, .outerConeCos = 0.893f, .castsShadow = true};

    if (enclosed) scene.instances.push_back({buildRoom(engine, materials)});
    const auto firstCeilingLamp = scene.instances.size();
    WalkCamera overview{.x = 4.7f, .y = 6.4f, .z = 15.9f, .yaw = -0.287f, .pitch = 0.312f};
    constexpr WalkCamera deckStart{.x = 0.0f, .y = 1.72f, .z = 3.52f, .yaw = 0.0f, .pitch = 0.12f};
    WalkCamera deck = deckStart;
    if (enclosed) {
        const auto tube = buildFluorescentTube(engine);
        for (float z : ceilingFixtureDepths) {
            for (float offset : ceilingTubeOffsets) {
                scene.instances.push_back({tube, {.position = {0,ceilingLightY,z + offset},
                                                  .rotation = {0,turn / 4.0f,0}}});
            }
        }
        scene.light = {
            .towardLight = {-0.24f,0.75f,0.58f}, .intensity = 0.35f, .ambient = 0.080f,
            .color = {0.86f,0.95f,0.76f},
        };
        scene.localLights[ceilingLight] = {
            .position = {0,ceilingLightY - 0.18f,0.25f}, .range = 11.5f,
            .direction = {0,-1,0}, .innerConeCos = 0.79f, .outerConeCos = 0.21f,
        };
        scene.atmosphere = {{0.010f,0.016f,0.013f}, 0.041f};
        scene.camera.verticalFov = 0.96f;
        overview = {.x = 1.43f, .y = 2.34f, .z = roomEntry - 0.50f, .yaw = -0.152f, .pitch = 0.064f};
    }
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
    StationChallenge challenge;
    bool onDeck = false;
    bool flashlight = benchmark;
    bool challengeFlashlight = true;
    bool powered = true;
    float power = 1.0f;
    float pulsePhase = 0.0f;
    float roomSeconds = 0.0f;
    std::array<float, 2> rotorAngles{};
    const auto defaultLights = scene.localLights;
    const auto defaultOverhead = scene.light;
    std::array<float, localLightCount> fullPower{6.2f, 5.8f, 5.5f, 32.0f};
    if (enclosed) {
        fullPower[portWorkLight] = 1.7f;
        fullPower[starboardWorkLight] = 2.1f;
    }
    LightControls lightControls;
    Benchmark measurement;
    const auto update = [&](Scene& world, const FrameInput& input) {
        world.localLights = defaultLights;
        world.light = defaultOverhead;
        const bool togglingChallenge = !benchmark && input.minigamePressed;
        if (!benchmark) {
            if (challenge.active() && !challenge.selectionMenuOpen() && !togglingChallenge && !input.gameplayPaused) {
                walkDeck(pulseCamera, input, true);
                pulseCamera.y = deckStart.y;
            }
            challenge.update(input, pulseCamera);
            engine.setMouseActionMode(challenge.active(), challenge.selectionMenuOpen());
            const auto target = challenge.targetZone();
            for (std::size_t i = 0; i < pulseZones.size(); ++i) {
                auto& rim = world.instances[ringInstances[i]];
                auto& strip = world.instances[ringInstances[i] + 1];
                auto& stand = world.instances[pedestalInstances[i]];
                auto& lens = world.instances[pedestalInstances[i] + 1];
                rim.visible = strip.visible = stand.visible = lens.visible = challenge.active();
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
        if (!benchmark && !playing && !togglingChallenge && input.changeViewPressed) {
            onDeck = !onDeck;
        }
        auto& camera = onDeck ? deck : overview;
        if (benchmark) {
            measurement.updateCamera(camera);
        } else if (!playing && !togglingChallenge && onDeck) {
            walkDeck(camera, input);
        } else if (!playing && !togglingChallenge) {
            camera.update(input);
            camera.x = std::clamp(camera.x, -roomHalfWidth + 0.27f, roomHalfWidth - 0.27f);
            camera.y = std::clamp(camera.y, 0.35f, roomHeight - 0.34f);
            camera.z = std::clamp(camera.z, roomBack + 0.28f, roomEntry - 0.47f);
        }
        const auto& eye = playing ? pulseCamera : camera;
        world.camera.view = eye.view();

        if (!playing && !togglingChallenge && onDeck && input.interactPressed && std::abs(camera.x) < 1.05f &&
            camera.z > 2.23f && camera.z < 3.57f) {
            powered = !powered;
            pulsePhase = 0.0f;
        }
        if (!benchmark && !togglingChallenge && input.flashlightPressed) {
            auto& enabled = playing ? challengeFlashlight : flashlight;
            enabled = !enabled;
        }
        const float deckBlend = benchmark
            ? std::clamp((measurement.seconds - 18.0f) / 12.0f, 0.0f, 1.0f)
            : static_cast<float>(onDeck || playing);
        fullPower[flashlightLight] = std::lerp(32.0f, 4.5f, deckBlend);

        const float dt = input.deltaSeconds;
        if (enclosed) roomSeconds += dt;
        const float targetPower = playing ? challenge.pumpPower() : static_cast<float>(powered);
        power = std::lerp(power, targetPower, 1.0f - std::exp(-3.0f * dt));
        if (power < 0.001f) {
            power = 0.0f;
        }
        pulsePhase = std::fmod(pulsePhase + 0.85f * turn * dt, turn);
        const float warningPulse = 0.22f + 0.78f * (0.5f + 0.5f * std::cos(pulsePhase));

        constexpr std::array rotorSpeeds{2.42f, -1.76f};
        for (std::size_t index = 0; index < rotorAngles.size(); ++index) {
            rotorAngles[index] = std::remainder(rotorAngles[index] + rotorSpeeds[index] * power * dt, turn);
            world.instances[firstRotor + index].transform.rotation[2] = rotorAngles[index];
            auto& tint = world.instances[firstLamp + index].tint;
            tint = playing ? challenge.lampTint(pulseZones[index]) : powered ? statusColor : inactiveLensColor;
        }
        for (const auto index : {portWorkLight, starboardWorkLight}) {
            world.localLights[index].intensity = power * fullPower[index];
        }
        world.localLights[warningBeacon].intensity =
            (1.0f - power) * warningPulse * fullPower[warningBeacon];
        world.light.intensity = std::lerp(enclosed ? 0.10f : 0.24f, defaultOverhead.intensity, power);

        const float pitchCos = std::cos(eye.pitch);
        inspectionLight.position = {eye.x + 0.33f * std::cos(eye.yaw), eye.y - 0.19f,
                                    eye.z + 0.33f * std::sin(eye.yaw)};
        inspectionLight.direction = {std::sin(eye.yaw) * pitchCos, -std::sin(eye.pitch),
                                     -std::cos(eye.yaw) * pitchCos};
        inspectionLight.range = onDeck || playing ? 17.0f : 34.0f;
        inspectionLight.intensity = (playing ? challengeFlashlight : flashlight) ? fullPower[flashlightLight] : 0.0f;
    };
    const auto overlay = [&](float fps, bool panelOpen, bool mouseCaptured, FrameControls& controls) {
        lightControls.draw(scene, fps, panelOpen, mouseCaptured, controls);
        challenge.drawHud(pulseCamera, panelOpen, mouseCaptured);
        lightControls.apply(scene, fullPower, defaultOverhead.intensity, fluorescentOutput(roomSeconds));
        const auto tintLens = [&](std::size_t instance, PumpLight index) {
            const auto& light = scene.localLights[index];
            const float brightness = std::clamp(light.intensity / fullPower[index], 0.0f, 1.0f);
            auto& tint = scene.instances[instance].tint;
            for (std::size_t channel = 0; channel < tint.size(); ++channel) {
                tint[channel] = std::lerp(inactiveLensColor[channel], light.color[channel], brightness);
            }
        };
        for (const auto index : {portWorkLight, starboardWorkLight}) {
            tintLens(firstWorkLamp + index, index);
        }
        tintLens(beacon, warningBeacon);
        if (enclosed) {
            const float level = scene.light.intensity / defaultOverhead.intensity;
            auto& light = scene.localLights[ceilingLight];
            light.intensity = 10.3f * level;
            light.color = scene.light.color;
            const float brightness = std::min(1.0f, level);
            constexpr auto count = ceilingTubeOffsets.size() * ceilingFixtureDepths.size();
            for (std::size_t i = 0; i < count; ++i) {
                auto& tint = scene.instances[firstCeilingLamp + i].tint;
                for (std::size_t channel = 0; channel < tint.size(); ++channel) {
                    tint[channel] = std::lerp(0.032f, light.color[channel], brightness);
                }
            }
        }
    };
    if (benchmark) {
        std::puts("Station benchmark: keep the window visible at its initial size for 90 seconds.");
        std::fflush(stdout);
        engine.run(scene, update, [&](const FrameStats& frame) { return measurement.presented(frame); });
        return measurement.report();
    }
    engine.run(scene, update, {}, overlay);
    return true;
}

}
