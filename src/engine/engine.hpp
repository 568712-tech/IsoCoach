#pragma once

#include "engine/platform/window.hpp"
#include "engine/scene/scene.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>

union SDL_Event;
struct ImDrawData;

namespace diver {

enum class MouseAction { Primary, Secondary };

struct MouseActionPress {
    MouseAction button;
    double seconds;
};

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
    bool minigamePressed{};
    bool restartPressed{};
    bool startPressed{};
    bool gameplayPaused{};
    std::optional<std::size_t> difficultySelection{};
    double actionFrameStart{};
    double actionFrameEnd{};
    std::optional<double> interactPressedAt{};
    std::span<const MouseActionPress> mouseActions{};
};

struct FrameStats {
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
};

struct FrameControls {
    int frameRateCap = 240; // Zero means unlimited.
    float mouseSensitivity = 1.0f;
    DisplaySettings display;
    DisplayOptions displayOptions;
    std::optional<DisplaySettings> requestedDisplay;
    std::string displayError;
};

class Engine {
public:
    explicit Engine(int width = 960, int height = 640, const char* title = "Diver", bool vsync = true);
    ~Engine();

    Resources& resources() { return resources_; }
    void upload(ModelResource model);
    void setMouseActionMode(bool enabled, bool selectionMenu);
    void run(Scene& scene, const std::function<void(Scene&, const FrameInput&)>& update = {},
             const std::function<bool(const FrameStats&)>& onPresent = {},
             const std::function<void(float fps, bool panelOpen, bool mouseCaptured,
                                      FrameControls& controls)>& drawOverlay = {});

private:
    bool handleEvent(const SDL_Event& event, FrameInput& input);
    void sampleMovement(FrameInput& input) const;
    bool render(const Scene& scene, FrameStats& stats, ImDrawData* overlay);

    struct RenderState;
    Window window_;
    Resources resources_;
    std::unique_ptr<RenderState> render_;
    bool mouseActionMode_{};
    bool mouseActionMenu_{};
};

}
