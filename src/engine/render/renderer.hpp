#pragma once

#include "engine/scene/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

union SDL_Event;
struct ImDrawData;

namespace diver {

class Window;
class Renderer;

class MeshHandle {
    friend class Renderer;

    MeshHandle(uint64_t owner, std::size_t index) : owner_(owner), index_(index) {}
    uint64_t owner_;
    std::size_t index_;
};

struct MeshDraw {
    MeshHandle mesh;
    Mat4 model = Mat4::identity();
    std::array<float, 3> baseColor{1, 1, 1};
    Shading shading = Shading::Directional;
};

class Renderer {
public:
    explicit Renderer(const Window& window);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // The renderer owns uploaded meshes through its lifetime.
    MeshHandle createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices = {});
    // Returns true when a frame was queued for presentation.
    bool draw(const Camera& camera, std::span<const MeshDraw> draws,
              const DirectionalLight& light = {},
              const std::array<LocalLight, maxLocalLights>& localLights = {},
              const Atmosphere& atmosphere = {}, ImDrawData* overlay = nullptr);
    void resize();
    void enableOverlay();
    void processOverlayEvent(const SDL_Event& event);
    bool beginOverlayFrame();

private: 
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
