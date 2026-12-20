#pragma once

#include "engine/audio/audio_mixer.hpp"
#include "engine/platform/window.hpp"
#include "engine/render/renderer.hpp"
#include "engine/scene/scene.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

union SDL_Event;
struct ImDrawData;

namespace diver {

enum class MouseAction { Primary, Secondary };
enum class InputAction {
    Forward, Back, Left, Right, Rise, Descend, Interact, ChangeView, Minigame, Restart, Start, Jump,
    Cinematic, Count
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(InputAction::Count)> inputActionNames{
    "forward", "back", "left", "right", "rise", "descend",
    "interact", "view", "minigame", "restart", "start", "jump", "cinematic",
};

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
    bool changeViewPressed{};
    bool minigamePressed{};
    bool restartPressed{};
    bool startPressed{};
    bool jumpPressed{};
    bool cinematicPressed{};
    bool escapePressed{};
    bool menuOpen{};
    bool windowFocused{};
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
    Resolution drawable;
    std::size_t renderTargetBytes{};
};

struct FrameControls {
    int frameRateCap = 240; // Zero means unlimited.
    bool closeMenu{};
    float mouseSensitivity = 1.0f;
    DisplaySettings display;
    DisplayOptions displayOptions;
    std::optional<DisplaySettings> requestedDisplay;
    std::string displayError;
    std::optional<FrameStats> lastFrame;
};

class Engine {
public:
    explicit Engine(int width = 960, int height = 640, const char* title = "Diver", bool vsync = true);
    ~Engine();

    Resources& resources() { return resources_; }
    AudioMixer& audio() { return audio_; }
    bool bind(InputAction action, std::string_view key);
    std::string bindingName(InputAction action) const;
    UploadStats uploadStats() const;
    std::string deviceName() const;
    void upload(ModelResource model);
    // Remove the model from visible scenes before unloading. CPU descriptions can be uploaded again.
    void unload(ModelResource model);
    void setMouseActionMode(bool enabled, bool selectionMenu);
    void run(Scene& scene, const std::function<void(Scene&, const FrameInput&)>& update = {},
             const std::function<bool(const FrameStats&)>& onPresent = {},
             const std::function<void(float fps, bool panelOpen, bool mouseCaptured,
                                      FrameControls& controls)>& drawOverlay = {});

private:
    bool handleEvent(const SDL_Event& event, FrameInput& input);
    void sampleMovement(FrameInput& input) const;
    bool render(const Scene& scene, FrameStats& stats, ImDrawData* overlay);
    bool bound(InputAction action, int scancode) const;
    bool held(InputAction action, const bool* keys) const;

    struct RenderState;
    Window window_;
    AudioMixer audio_;
    Resources resources_;
    std::unique_ptr<RenderState> render_;
    std::array<std::array<int, 2>, inputActionNames.size()> bindings_;
    bool mouseActionMode_{};
    bool mouseActionMenu_{};
};

}
