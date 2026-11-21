#pragma once

#include "engine/platform/window.hpp"
#include "engine/render/renderer.hpp"

#include <functional>

namespace diver {

struct FrameInput {
    float dragX{};
    float dragY{};
};

class Engine {
public:
    Engine();

    Renderer& renderer() { return renderer_; }
    void run(const Camera& camera, std::span<const MeshDraw> draws,
             const std::function<void(const FrameInput&)>& update);

private:
    Window window_;
    Renderer renderer_;
};

}
