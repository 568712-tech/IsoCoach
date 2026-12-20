#pragma once

#include "engine/platform/window.hpp"
#include "engine/scene/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

union SDL_Event;
struct ImDrawData;

namespace diver {

class Window;
class Renderer;

class MeshHandle {
    friend class Renderer;
    friend class Engine;

    MeshHandle(uint64_t owner, std::size_t index) : owner_(owner), index_(index) {}
    uint64_t owner_;
    std::size_t index_;
};

struct MeshDraw {
    MeshHandle mesh;
    Mat4 model = Mat4::identity();
    std::array<float, 3> baseColor{1, 1, 1};
    Shading shading = Shading::Directional;
    std::optional<std::size_t> material{};
    std::size_t objectIndex{};
    bool castsDirectionalShadow = true;
};

struct RenderStats {
    std::size_t draws{};
    std::size_t triangles{};
    std::size_t visibleParts{};
    std::size_t visibleObjects{};
    std::size_t visibleMaterials{};
    std::size_t textureBytes{};
    double cpuMs{};
    std::optional<double> gpuMs;
    std::size_t shadowDraws{};
    std::optional<double> shadowGpuMs;
    Resolution drawable;
    std::size_t renderTargetBytes{};
};

struct UploadStats {
    std::size_t bytes{};
    std::size_t submissions{};
    double transferMs{};
    double materialMs{};
};

class Renderer {
public:
    explicit Renderer(const Window& window, bool vsync = true);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // The renderer owns uploaded meshes through its lifetime.
    MeshHandle createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices = {});
    std::size_t createTexture(const TextureData& texture);
    std::size_t createMaterial(const MaterialData& material,
                               const std::array<std::optional<std::size_t>, 5>& textures);
    UploadStats uploadStats() const;
    std::string deviceName() const;
    // Returns true when a frame was queued for presentation.
    bool draw(const Camera& camera, std::span<const MeshDraw> draws,
              const DirectionalLight& light = {},
              const std::array<LocalLight, maxLocalLights>& localLights = {},
              const Atmosphere& atmosphere = {}, ImDrawData* overlay = nullptr,
              RenderStats* stats = nullptr);
    void resize();
    void enableOverlay();
    void processOverlayEvent(const SDL_Event& event);
    bool beginOverlayFrame();

private: 
    friend class Engine;
    void beginResourceUpload();
    void finishResourceUpload();
    void cancelResourceUpload() noexcept;
    void destroyUnusedMaterial(std::size_t index) noexcept;
    struct RetiredResources {
        std::vector<std::size_t> meshes, materials, textures;
    };
    void retire(RetiredResources resources);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
