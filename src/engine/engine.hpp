#pragma once

#include "engine/platform/window.hpp"
#include "engine/scene/scene.hpp"

#include <functional>
#include <memory>

union SDL_Event;
struct ImDrawData;

namespace diver {

struct FrameInput {
    float lookX{};
    float lookY{};
    float moveForward{};
    float moveRight{};
    float moveUp{};
    float deltaSeconds{};
    bool interactPressed{};
    bool flashlightPressed{};
    bool changeViewPressed{};
};

struct FrameStats {
    std::size_t draws{};
    std::size_t triangles{};
};

class Engine {
public:
    explicit Engine(int width = 960, int height = 640, const char* title = "Diver");
    ~Engine();

    Resources& resources() { return resources_; }
    void upload(ModelResource model);
    void run(Scene& scene, const std::function<void(Scene&, const FrameInput&)>& update = {},
             const std::function<bool(const FrameStats&)>& onPresent = {},
             const std::function<void(float fps, bool panelOpen, bool mouseCaptured)>& drawOverlay = {});

private:
    bool handleEvent(const SDL_Event& event, FrameInput& input);
    void sampleMovement(FrameInput& input) const;
    bool render(const Scene& scene, FrameStats& stats, ImDrawData* overlay);

    struct RenderState;
    Window window_;
    Resources resources_;
    std::unique_ptr<RenderState> render_;
};

}
