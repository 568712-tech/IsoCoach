#include "samples/pump_station.hpp"

#include "samples/light_controls.hpp"
#include "samples/walk_camera.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <numbers>
#include <string_view>
#include <utility>

namespace diver::samples {
namespace {

using Vec3 = std::array<float, 3>;
constexpr Vec3 white{1, 1, 1};
constexpr Vec3 inactiveLensColor{0.14f, 0.14f, 0.14f};
constexpr Vec3 statusColor{0.09f, 0.96f, 0.77f};
constexpr float turn = 2.0f * std::numbers::pi_v<float>;
constexpr Vec3 consolePosition{0, 0.04f, 1.43f};
constexpr float standX = 5.90f;
constexpr float standZ = 1.52f;
constexpr float fixtureY = 2.80f;
constexpr Vec3 beaconPosition{0.0f, 2.07f, 1.30f};
constexpr std::array pumpTransforms{
    Transform{.position = {-3.45f,0.03f,-0.42f}},
    Transform{.position = {3.42f,0.03f,-0.55f}, .scale = {1.06f,1.06f,1.19f}},
};

Vertex vertex(Vec3 p, Vec3 normal, Vec3 color = white) {
    return {{p[0], p[1], p[2]}, {color[0], color[1], color[2]},
            {normal[0], normal[1], normal[2]}};
}

void quad(MeshData& mesh, const std::array<Vec3, 4>& points, Vec3 normal, Vec3 color = white) {
    const auto first = static_cast<uint32_t>(mesh.vertices.size());
    for (const auto& point : points) {
        mesh.vertices.push_back(vertex(point, normal, color));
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

// Revolve a cross-section around +Z or +Y. Each span shares its rim vertices
// around the circumference, with hard normal breaks where the profile bends.
void lathe(MeshData& mesh, Vec3 center, std::initializer_list<ProfilePoint> profile,
           Axis axis = Axis::Forward, uint32_t sides = 40) {
    const auto orient = [axis](Vec3 p) -> Vec3 {
        return axis == Axis::Up ? Vec3{p[0], p[2], -p[1]} : p;
    };
    for (auto start = profile.begin(); start + 1 != profile.end(); ++start) {
        const auto [z0, r0] = *start;
        const auto [z1, r1] = *(start + 1);
        const auto first = static_cast<uint32_t>(mesh.vertices.size());
        for (uint32_t side = 0; side < sides; ++side) {
            const float angle = turn * static_cast<float>(side) / static_cast<float>(sides);
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const auto normal = orient({(z1 - z0) * c, (z1 - z0) * s, r0 - r1});
            for (const auto& point : {ProfilePoint{z0, r0}, ProfilePoint{z1, r1}}) {
                const auto p = orient({point.radius * c, point.radius * s, point.depth});
                mesh.vertices.push_back(vertex({p[0] + center[0], p[1] + center[1], p[2] + center[2]}, normal));
            }
        }
        for (uint32_t side = 0; side < sides; ++side) {
            const auto a = first + 2 * side;
            const auto b = first + 2 * ((side + 1) % sides);
            if (r0 > 0) {
                mesh.indices.insert(mesh.indices.end(), {a, b, b + 1});
            }
            if (r1 > 0) {
                mesh.indices.insert(mesh.indices.end(), {a, b + 1, a + 1});
            }
        }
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

struct Materials {
    MaterialResource deck;
    MaterialResource casing;
    MaterialResource metal;
    MaterialResource safety;
    MaterialResource ink;
    MaterialResource cyan;
};

Materials makeMaterials(Resources& resources) {
    const auto add = [&](Vec3 color, Shading shading = Shading::Directional) {
        return resources.add(MaterialData{shading, color, {}});
    };
    return {
        add({0.11f, 0.19f, 0.22f}),
        add({0.035f, 0.38f, 0.36f}),
        add({0.36f, 0.48f, 0.49f}),
        add({0.94f, 0.42f, 0.075f}),
        add({0.53f, 0.78f, 0.77f}, Shading::Unlit),
        add(statusColor, Shading::Unlit),
    };
}

ModelResource upload(Engine& engine, std::initializer_list<ModelPart> parts) {
    const auto model = engine.resources().add(ModelData{{parts.begin(), parts.end()}});
    engine.upload(model);
    return model;
}

ModelResource buildStation(Engine& engine, const Materials& m) {
    MeshData deck, metal, safety, ink, cyan;
    box(deck, {0,-0.46f,0}, {7.4f,0.27f,4.55f}, {0.34f,0.45f,0.54f});
    box(deck, {0,-0.21f,0}, {7.15f,0.20f,4.4f});
    box(deck, {0,-0.18f,4.4f}, {7.17f,0.05f,0.05f}, {0.26f,0.36f,0.46f});
    box(safety, {0,-0.18f,4.46f}, {6.78f,0.026f,0.025f});
    for (int tile = -3; tile <= 3; ++tile) {
        const float x = static_cast<float>(tile) * 2.0f;
        const float tone = tile % 2 == 0 ? 0.83f : 0.70f;
        box(deck, {x,0,0.03f}, {0.985f,0.03f,4.29f}, {tone,tone,tone});
    }
    for (float side : {-1.0f, 1.0f}) {
        const float x = side * 6.86f;
        box(deck, {x,0.06f,-0.24f}, {0.19f,0.06f,4.17f}, {0.34f,0.45f,0.54f});
        box(metal, {x,0.75f,-0.28f}, {0.035f,0.032f,3.8f});
        box(safety, {x,1.14f,-0.28f}, {0.046f,0.04f,3.8f});
        for (float z : {-4.0f, -1.55f, 0.9f, 3.5f}) {
            box(metal, {x,0.61f,z}, {0.055f,0.54f,0.055f});
            box(deck, {x,0.13f,z}, {0.13f,0.035f,0.13f});
        }
        for (int stripe = 0; stripe < 8; ++stripe) {
            const float xStripe = side * (1.14f + 0.64f * static_cast<float>(stripe));
            box(safety, {xStripe,0.033f,3.38f}, {0.21f,0.008f,0.045f});
        }
    }

    box(deck, {0,1.82f,-4.25f}, {7.14f,1.84f,0.18f}, {0.58f,0.69f,0.79f});
    box(deck, {0,3.68f,-4.25f}, {7.23f,0.09f,0.24f}, {0.32f,0.41f,0.50f});
    for (int bay = -3; bay <= 3; ++bay) {
        const float x = static_cast<float>(bay) * 2.0f;
        box(deck, {x,1.84f,-4.06f}, {0.96f,1.66f,0.08f});
        box(metal, {x,0.28f,-3.97f}, {0.84f,0.045f,0.045f});
    }
    for (float x : {-5.75f, 5.75f}) {
        box(metal, {x,2.57f,-3.93f}, {0.68f,0.47f,0.06f}, {0.50f,0.62f,0.67f});
        box(deck, {x,2.57f,-3.86f}, {0.59f,0.39f,0.02f}, {0.23f,0.32f,0.44f});
        for (int slat = -2; slat <= 2; ++slat) {
            const float y = 2.57f + 0.14f * static_cast<float>(slat);
            box(metal, {x,y,-3.82f}, {0.54f,0.023f,0.034f}, {0.60f,0.71f,0.75f});
        }
        box(safety, {x,3.00f,-3.86f}, {0.68f,0.025f,0.025f});
    }
    box(deck, {0,2.75f,-3.88f}, {2.29f,0.76f,0.13f}, {0.18f,0.28f,0.36f});
    box(metal, {0,3.48f,-3.73f}, {2.29f,0.025f,0.035f});
    box(cyan, {-1.98f,2.80f,-3.738f}, {0.032f,0.47f,0.018f});
    lettering(ink, "DIVER", {-1.57f,2.69f,-3.738f}, 0.105f);
    lettering(ink, "PUMP STATION", {-1.57f,2.27f,-3.738f}, 0.043f);

    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(deck)), m.deck}, {r.add(std::move(metal)), m.metal},
                           {r.add(std::move(safety)), m.safety}, {r.add(std::move(ink)), m.ink},
                           {r.add(std::move(cyan)), m.cyan}});
}

ModelResource buildPump(Engine& engine, const Materials& m) {
    MeshData frame, casing, trim, safety;
    box(frame, {0,0.15f,0}, {1.97f,0.14f,1.68f});
    for (float x : {-1.1f, 1.1f}) {
        box(frame, {x,0.47f,0.12f}, {0.25f,0.22f,1.06f});
        box(trim, {x,0.33f,1.25f}, {0.34f,0.068f,0.17f});
        for (int rib = 0; rib < 6; ++rib) {
            const float z = -0.94f + 0.23f * static_cast<float>(rib);
            box(casing, {x * 1.11f,1.25f,z}, {0.27f,0.21f,0.045f});
        }
    }
    const Vec3 hub{0,1.56f,0};
    lathe(casing, hub, {{-1.17f,0}, {-1.17f,0.91f}, {-0.96f,1.19f},
                       {0.58f,1.19f}, {0.78f,1.06f}, {0.78f,0}});
    lathe(frame, hub, {{0.79f,1.04f}, {0.79f,0}});
    lathe(trim, hub, {{0.57f,1.19f}, {0.64f,1.28f}, {0.92f,1.28f},
                     {1.00f,1.21f}, {1.00f,1.00f}, {0.93f,0.94f}, {0.77f,0.94f}});
    lathe(safety, hub, {{0.91f,1.274f}, {0.965f,1.251f}, {1.007f,1.203f}, {1.007f,1.15f}});
    for (int bolt = 0; bolt < 8; ++bolt) {
        const float a = turn * static_cast<float>(bolt) / 8.0f;
        lathe(frame, {1.17f * std::cos(a), 1.56f + 1.17f * std::sin(a), 1.01f},
              {{0,0.049f}, {0.05f,0.049f}, {0.05f,0}}, Axis::Forward, 6);
    }

    const Vec3 riser{0,0,-1.05f};
    lathe(casing, riser, {{2.28f,0.49f}, {3.51f,0.49f}, {3.68f,0.40f},
                         {3.68f,0}}, Axis::Up);
    for (float y : {2.59f, 3.36f}) {
        lathe(trim, {0,y,riser[2]}, {{-0.09f,0.47f}, {-0.09f,0.58f}, {0.09f,0.58f},
                                    {0.09f,0.47f}}, Axis::Up);
    }
    lathe(safety, riser, {{2.82f,0.493f}, {2.97f,0.493f}}, Axis::Up);

    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(frame)), m.deck}, {r.add(std::move(casing)), m.casing},
                           {r.add(std::move(trim)), m.metal}, {r.add(std::move(safety)), m.safety}});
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

ModelResource buildConsole(Engine& engine, const Materials& m) {
    MeshData housing, inset, ink;
    box(housing, {0,0.10f,0}, {0.93f,0.1f,0.63f});
    box(housing, {0,0.80f,0}, {0.71f,0.64f,0.47f});
    box(inset, {0,1.39f,0.02f}, {0.83f,0.44f,0.55f}, {0.32f,0.43f,0.50f});
    box(inset, {0,1.43f,0.565f}, {0.69f,0.29f,0.018f});
    box(housing, {0,1.86f,0.02f}, {0.73f,0.037f,0.52f});
    lettering(ink, "E POWER", {-0.55f,1.59f,0.59f}, 0.027f);
    lettering(ink, "01", {-0.42f,1.40f,0.59f}, 0.023f);
    lettering(ink, "02", {0.17f,1.40f,0.59f}, 0.023f);
    for (float x : {-0.29f, 0.28f}) {
        box(housing, {x,1.29f,0.59f}, {0.17f,0.056f,0.025f});
    }
    auto& r = engine.resources();
    return upload(engine, {{r.add(std::move(housing)), m.casing}, {r.add(std::move(inset)), m.deck},
                           {r.add(std::move(ink)), m.ink}});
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

bool clearDeck(float x, float z) {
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
    return true;
}

void walkDeck(WalkCamera& camera, const FrameInput& input) {
    const float previousX = camera.x;
    const float previousZ = camera.z;
    camera.update(input);
    camera.x = std::clamp(camera.x, -6.54f, 6.54f);
    camera.z = std::clamp(camera.z, -3.72f, 4.06f);
    camera.y = std::clamp(camera.y, 0.35f, 4.0f);
    // Resolve one axis at a time so movement continues along railings and equipment.
    if (!clearDeck(camera.x, previousZ)) {
        camera.x = previousX;
    }
    if (!clearDeck(camera.x, camera.z)) {
        camera.z = previousZ;
    }
}

}

void runPumpStation() {
    Engine engine(1120, 700, "Diver | Pump Station");
    auto& r = engine.resources();
    const auto materials = makeMaterials(r);
    const auto station = buildStation(engine, materials);
    const auto pump = buildPump(engine, materials);
    const auto impeller = buildImpeller(engine, materials);
    const auto console = buildConsole(engine, materials);
    const auto housings = buildLightHousings(engine, materials);

    MeshData lamp;
    box(lamp, {}, {1,1,1});
    const auto lampMesh = r.add(std::move(lamp));
    const auto lensMaterial = r.add(MaterialData{Shading::Unlit, white, {}});
    const auto rectangularLens = upload(engine, {{lampMesh, lensMaterial}});
    MeshData warningLens;
    lathe(warningLens, {}, {{-0.085f,0.105f}, {0.049f,0.105f}, {0.081f,0.091f},
                           {0.103f,0.065f}, {0.110f,0}}, Axis::Up, 24);
    const auto beaconLens = upload(engine, {{r.add(std::move(warningLens)), lensMaterial}});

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
                       .innerConeCos = 0.974f, .outerConeCos = 0.893f};

    WalkCamera overview{.x = 4.7f, .y = 6.4f, .z = 15.9f, .yaw = -0.287f, .pitch = 0.312f};
    WalkCamera deck{.x = 0.0f, .y = 1.72f, .z = 3.52f, .yaw = 0.0f, .pitch = 0.12f};
    bool onDeck = false;
    bool flashlight = false;
    bool powered = true;
    float power = 1.0f;
    float pulsePhase = 0.0f;
    std::array<float, 2> rotorAngles{};
    const auto defaultLights = scene.localLights;
    const auto defaultOverhead = scene.light;
    std::array<float, localLightCount> fullPower{6.2f, 5.8f, 5.5f, 32.0f};
    LightControls lightControls;
    engine.run(scene, [&](Scene& world, const FrameInput& input) {
        world.localLights = defaultLights;
        world.light = defaultOverhead;
        if (input.changeViewPressed) {
            onDeck = !onDeck;
        }
        auto& camera = onDeck ? deck : overview;
        if (onDeck) {
            walkDeck(camera, input);
        } else {
            camera.update(input);
        }
        world.camera.view = camera.view();

        if (onDeck && input.interactPressed && std::abs(camera.x) < 1.05f &&
            camera.z > 2.23f && camera.z < 3.57f) {
            powered = !powered;
            pulsePhase = 0.0f;
        }
        if (input.flashlightPressed) {
            flashlight = !flashlight;
        }
        fullPower[flashlightLight] = onDeck ? 4.5f : 32.0f;

        const float dt = input.deltaSeconds;
        power = std::lerp(power, powered ? 1.0f : 0.0f, 1.0f - std::exp(-3.0f * dt));
        if (power < 0.001f) {
            power = 0.0f;
        }
        pulsePhase = std::fmod(pulsePhase + 0.85f * turn * dt, turn);
        const float warningPulse = 0.22f + 0.78f * (0.5f + 0.5f * std::cos(pulsePhase));

        constexpr std::array rotorSpeeds{2.42f, -1.76f};
        for (std::size_t index = 0; index < rotorAngles.size(); ++index) {
            rotorAngles[index] = std::remainder(rotorAngles[index] + rotorSpeeds[index] * power * dt, turn);
            world.instances[firstRotor + index].transform.rotation[2] = rotorAngles[index];
            world.instances[firstLamp + index].tint = powered ? statusColor : inactiveLensColor;
        }
        for (const auto index : {portWorkLight, starboardWorkLight}) {
            world.localLights[index].intensity = power * fullPower[index];
        }
        world.localLights[warningBeacon].intensity =
            (1.0f - power) * warningPulse * fullPower[warningBeacon];
        world.light.intensity = std::lerp(0.24f, defaultOverhead.intensity, power);

        const float pitchCos = std::cos(camera.pitch);
        inspectionLight.position = {camera.x, camera.y, camera.z};
        inspectionLight.direction = {std::sin(camera.yaw) * pitchCos, -std::sin(camera.pitch),
                                     -std::cos(camera.yaw) * pitchCos};
        inspectionLight.range = onDeck ? 17.0f : 34.0f;
        inspectionLight.intensity = flashlight ? fullPower[flashlightLight] : 0.0f;
    }, {}, [&](float fps, bool panelOpen, bool mouseCaptured) {
        lightControls.draw(scene, fps, panelOpen, mouseCaptured);
        lightControls.apply(scene, fullPower, defaultOverhead.intensity);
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
    });
}

}
