#pragma once

#include "engine/math/mat4.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace diver {

class Window;
class Renderer;

struct Vertex {
    float position[3];
    float color[3];
};

class MeshHandle {
    friend class Renderer;

    MeshHandle(const Renderer* owner, std::size_t index) : owner_(owner), index_(index) {}
    const Renderer* owner_;
    std::size_t index_;
};

struct MeshDraw {
    MeshHandle mesh;
    Mat4 model = Mat4::identity();
};

struct Camera {
    Mat4 view = Mat4::identity();
    float verticalFov = 0.8726646f; // 50 degrees, in radians
    float nearPlane = 0.1f;
    float farPlane = 100.0f;
};

class Renderer {
public:
    explicit Renderer(const Window& window);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // The renderer owns uploaded meshes through its lifetime.
    MeshHandle createMesh(std::span<const Vertex> vertices, std::span<const uint32_t> indices = {});
    void draw(const Camera& camera, std::span<const MeshDraw> draws);
    void resize();

private: 
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
