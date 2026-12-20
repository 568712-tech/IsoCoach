#include "engine/engine.hpp"
#include "engine/render/renderer.hpp"

#include <SDL3/SDL.h>
#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace diver {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

void captureMouse(const Window& window, bool enabled) {
    if (!SDL_SetWindowRelativeMouseMode(window.native(), enabled)) {
        throw std::runtime_error(std::string("Set relative mouse mode: ") + SDL_GetError());
    }
}

constexpr std::array<std::array<int, 2>, inputActionNames.size()> defaultBindings{{
    {SDL_SCANCODE_W, SDL_SCANCODE_UP}, {SDL_SCANCODE_S, SDL_SCANCODE_DOWN},
    {SDL_SCANCODE_A, SDL_SCANCODE_LEFT}, {SDL_SCANCODE_D, SDL_SCANCODE_RIGHT},
    {SDL_SCANCODE_SPACE}, {SDL_SCANCODE_LSHIFT, SDL_SCANCODE_RSHIFT},
    {SDL_SCANCODE_E}, {SDL_SCANCODE_V}, {SDL_SCANCODE_TAB},
    {SDL_SCANCODE_R}, {SDL_SCANCODE_SPACE}, {SDL_SCANCODE_SPACE}, {SDL_SCANCODE_C},
}};

constexpr std::array pressedActions{
    &FrameInput::interactPressed, &FrameInput::changeViewPressed,
    &FrameInput::minigamePressed, &FrameInput::restartPressed, &FrameInput::startPressed,
    &FrameInput::jumpPressed, &FrameInput::cinematicPressed,
};
static_assert(pressedActions.size() == inputActionNames.size() - static_cast<std::size_t>(InputAction::Interact));

auto textureMaps(const MaterialData& material) {
    return std::array{material.baseColorTexture, material.normalTexture, material.metallicRoughnessTexture,
                      material.occlusionTexture, material.emissiveTexture};
}

double eventSeconds(Uint64 ticks) {
    return static_cast<double>(ticks) / 1'000'000'000.0;
}

}

struct Engine::RenderState {
    RenderState(const Window& window, bool vsync) : renderer(window, vsync) {}

    Renderer renderer;
    std::vector<std::optional<MeshHandle>> meshes;
    std::vector<std::optional<std::size_t>> textures;
    std::vector<std::optional<std::size_t>> materials;
    std::vector<std::optional<ModelResource>> uploadedModels;
    std::vector<MeshDraw> draws;
    std::vector<std::optional<Mat4>> instanceTransforms;
};

Engine::Engine(int width, int height, const char* title, bool vsync)
    : window_(title, width, height), render_(std::make_unique<RenderState>(window_, vsync)),
      bindings_(defaultBindings) {}

Engine::~Engine() = default;

UploadStats Engine::uploadStats() const { return render_->renderer.uploadStats(); }
std::string Engine::deviceName() const { return render_->renderer.deviceName(); }

bool Engine::bind(InputAction action, std::string_view key) {
    const auto code = SDL_GetScancodeFromName(std::string(key).c_str());
    if (code == SDL_SCANCODE_UNKNOWN || code == SDL_SCANCODE_ESCAPE || code == SDL_SCANCODE_F1 ||
        (code >= SDL_SCANCODE_1 && code <= SDL_SCANCODE_3)) {
        return false;
    }
    bindings_.at(static_cast<std::size_t>(action)) = {code};
    return true;
}

std::string Engine::bindingName(InputAction action) const {
    const auto& codes = bindings_.at(static_cast<std::size_t>(action));
    std::string names = SDL_GetScancodeName(static_cast<SDL_Scancode>(codes[0]));
    if (codes[1]) {
        names += " / ";
        names += SDL_GetScancodeName(static_cast<SDL_Scancode>(codes[1]));
    }
    return names;
}

bool Engine::bound(InputAction action, int scancode) const {
    const auto& codes = bindings_[static_cast<std::size_t>(action)];
    return scancode != SDL_SCANCODE_UNKNOWN && (scancode == codes[0] || scancode == codes[1]);
}

bool Engine::held(InputAction action, const bool* keys) const {
    const auto& codes = bindings_[static_cast<std::size_t>(action)];
    return keys[codes[0]] || (codes[1] && keys[codes[1]]);
}

void Engine::setMouseActionMode(bool enabled, bool selectionMenu) {
    auto* window = window_.native();
    const bool capture = !selectionMenu;
    if (selectionMenu != mouseActionMenu_ && (selectionMenu || enabled) &&
        SDL_GetKeyboardFocus() == window && SDL_GetWindowRelativeMouseMode(window) != capture) {
        captureMouse(window_, capture);
        if (capture && ImGui::GetCurrentContext()) {
            ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        }
    }
    mouseActionMode_ = enabled;
    mouseActionMenu_ = selectionMenu;
}

void Engine::upload(ModelResource model) {
    const auto& parts = resources_.get(model).parts;
    auto& ready = render_->uploadedModels;
    if (model.index_ >= ready.size()) {
        ready.resize(model.index_ + 1);
    }
    if (ready[model.index_]) {
        return;
    }
    auto& renderer = render_->renderer;
    std::vector<std::size_t> newMeshes, newTextures;
    renderer.beginResourceUpload();
    try {
        for (const auto& part : parts) {
            for (const auto& map : textureMaps(resources_.get(part.material))) {
                if (!map) continue;
                const auto index = map->index_;
                if (index >= render_->textures.size()) render_->textures.resize(index + 1);
                if (!render_->textures[index]) {
                    newTextures.push_back(index);
                    render_->textures[index] = renderer.createTexture(resources_.get(*map));
                }
            }
            const auto index = part.mesh.index_;
            if (index >= render_->meshes.size()) render_->meshes.resize(index + 1);
            if (!render_->meshes[index]) {
                newMeshes.push_back(index);
                const auto& mesh = resources_.get(part.mesh);
                render_->meshes[index] = renderer.createMesh(mesh.vertices, mesh.indices);
            }
        }
        renderer.finishResourceUpload();
    } catch (...) {
        renderer.cancelResourceUpload();
        for (auto index : newTextures) render_->textures[index].reset();
        for (auto index : newMeshes) render_->meshes[index].reset();
        throw;
    }
    std::vector<std::size_t> newMaterials;
    try {
        for (const auto& part : parts) {
            const auto& material = resources_.get(part.material);
            const auto index = part.material.index_;
            if (index >= render_->materials.size()) render_->materials.resize(index + 1);
            if (!render_->materials[index]) {
                const auto maps = textureMaps(material);
                std::array<std::optional<std::size_t>, 5> handles{};
                for (std::size_t i = 0; i < maps.size(); ++i) {
                    if (maps[i]) handles[i] = render_->textures[maps[i]->index_];
                }
                newMaterials.push_back(index);
                render_->materials[index] = renderer.createMaterial(material, handles);
            }
        }
    } catch (...) {
        for (const auto index : newMaterials) {
            auto& material = render_->materials[index];
            if (material) renderer.destroyUnusedMaterial(*material);
            material.reset();
        }
        throw;
    }
    ready[model.index_] = model;
}

void Engine::unload(ModelResource model) {
    const auto& parts = resources_.get(model).parts;
    auto& state = *render_;
    if (model.index_ >= state.uploadedModels.size() || !state.uploadedModels[model.index_]) return;

    std::vector<bool> keptMeshes(state.meshes.size()), keptMaterials(state.materials.size()),
        keptTextures(state.textures.size());
    for (const auto& other : state.uploadedModels) {
        if (!other || *other == model) continue;
        for (const auto& part : resources_.get(*other).parts) {
            keptMeshes[part.mesh.index_] = true;
            if (keptMaterials[part.material.index_]) continue;
            keptMaterials[part.material.index_] = true;
            for (const auto& map : textureMaps(resources_.get(part.material))) {
                if (map) keptTextures[map->index_] = true;
            }
        }
    }

    Renderer::RetiredResources retired;
    std::vector<std::size_t> meshSlots, materialSlots, textureSlots;
    for (const auto& part : parts) {
        const auto mesh = part.mesh.index_;
        if (!keptMeshes[mesh]) {
            keptMeshes[mesh] = true;
            meshSlots.push_back(mesh);
            retired.meshes.push_back(state.meshes[mesh]->index_);
        }
        const auto material = part.material.index_;
        if (keptMaterials[material]) continue;
        keptMaterials[material] = true;
        materialSlots.push_back(material);
        retired.materials.push_back(*state.materials[material]);
        for (const auto& map : textureMaps(resources_.get(part.material))) {
            if (!map || keptTextures[map->index_]) continue;
            const auto texture = map->index_;
            keptTextures[texture] = true;
            textureSlots.push_back(texture);
            retired.textures.push_back(*state.textures[texture]);
        }
    }
    state.renderer.retire(std::move(retired));
    for (const auto index : meshSlots) state.meshes[index].reset();
    for (const auto index : materialSlots) state.materials[index].reset();
    for (const auto index : textureSlots) state.textures[index].reset();
    state.uploadedModels[model.index_].reset();
}

bool Engine::handleEvent(const SDL_Event& event, FrameInput& input) {
    switch (event.type) {
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        return false;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    case SDL_EVENT_WINDOW_RESTORED:
    case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
    case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
        render_->renderer.resize();
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (SDL_GetWindowRelativeMouseMode(window_.native())) {
            input.lookX += event.motion.xrel;
            input.lookY += event.motion.yrel;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (!mouseActionMenu_ && event.button.button == SDL_BUTTON_LEFT &&
            SDL_GetKeyboardFocus() == window_.native() &&
            !SDL_GetWindowRelativeMouseMode(window_.native())) {
            captureMouse(window_, true);
        }
        break;
    case SDL_EVENT_KEY_DOWN:
        if (event.key.scancode != SDL_SCANCODE_ESCAPE) {
            if (!event.key.repeat && SDL_GetKeyboardFocus() == window_.native()) {
                if (mouseActionMenu_ && event.key.scancode >= SDL_SCANCODE_1 &&
                    event.key.scancode <= SDL_SCANCODE_3) {
                    input.difficultySelection = static_cast<std::size_t>(event.key.scancode - SDL_SCANCODE_1);
                }
                for (std::size_t i = 0; i < pressedActions.size(); ++i) {
                    const auto action = static_cast<InputAction>(static_cast<std::size_t>(InputAction::Interact) + i);
                    if (bound(action, event.key.scancode)) input.*pressedActions[i] = true;
                }
                if (bound(InputAction::Interact, event.key.scancode) && !input.interactPressedAt) {
                    input.interactPressedAt = eventSeconds(event.key.timestamp);
                }
            }
            break;
        }
        input.escapePressed |= !event.key.repeat && SDL_GetKeyboardFocus() == window_.native();
        [[fallthrough]];
    case SDL_EVENT_WINDOW_FOCUS_LOST:
    case SDL_EVENT_WINDOW_MINIMIZED:
        if (SDL_GetWindowRelativeMouseMode(window_.native())) {
            captureMouse(window_, false);
        }
        input.lookX = 0.0f;
        input.lookY = 0.0f;
        break;
    default:
        break;
    }
    return true;
}

void Engine::sampleMovement(FrameInput& input) const {
    if (SDL_GetKeyboardFocus() == window_.native()) {
        const bool* keys = SDL_GetKeyboardState(nullptr);
        input.moveForward = static_cast<float>(held(InputAction::Forward, keys)) - held(InputAction::Back, keys);
        input.moveRight = static_cast<float>(held(InputAction::Right, keys)) - held(InputAction::Left, keys);
        input.moveUp = static_cast<float>(held(InputAction::Rise, keys)) - held(InputAction::Descend, keys);
    }
}

bool Engine::render(const Scene& scene, FrameStats& stats, ImDrawData* overlay) {
    const auto start = Clock::now();
    auto& draws = render_->draws;
    draws.clear();
    auto& transforms = render_->instanceTransforms;
    transforms.resize(scene.instances.size());
    for (std::size_t object = 0; object < scene.instances.size(); ++object) {
        const auto& instance = scene.instances[object];
        if (instance.parent && *instance.parent >= object) {
            throw std::logic_error("Scene instance parents must precede their children");
        }
        auto& transform = transforms[object];
        transform.reset();
        if (!instance.visible || (instance.parent && !transforms[*instance.parent])) {
            continue;
        }
        const auto& model = resources_.get(instance.model);
        const auto index = instance.model.index_;
        if (index >= render_->uploadedModels.size() || !render_->uploadedModels[index]) {
            throw std::logic_error("Upload each visible model before rendering its scene");
        }
        transform = instance.transform.matrix();
        if (instance.parent) transform = *transforms[*instance.parent] * *transform;
        for (const auto& part : model.parts) {
            const auto& material = resources_.get(part.material);
            const auto& uploaded = render_->meshes[part.mesh.index_];
            auto color = material.baseColor;
            for (std::size_t channel = 0; channel < color.size(); ++channel) {
                color[channel] *= instance.tint[channel];
            }
            draws.push_back({*uploaded, *transform, color, material.shading,
                             render_->materials[part.material.index_], object, instance.castsDirectionalShadow});
        }
    }
    stats.cpuMs += elapsedMs(start);
    RenderStats submitted;
    const bool presented = render_->renderer.draw(scene.camera, draws, scene.light, scene.localLights,
                                                   scene.atmosphere, overlay, &submitted);
    stats.draws = submitted.draws;
    stats.triangles = submitted.triangles;
    stats.visibleParts = submitted.visibleParts;
    stats.visibleObjects = submitted.visibleObjects;
    stats.visibleMaterials = submitted.visibleMaterials;
    stats.textureBytes = submitted.textureBytes;
    stats.renderTargetBytes = submitted.renderTargetBytes;
    stats.cpuMs += submitted.cpuMs;
    stats.gpuMs = submitted.gpuMs;
    stats.shadowDraws = submitted.shadowDraws;
    stats.shadowGpuMs = submitted.shadowGpuMs;
    stats.drawable = submitted.drawable;
    return presented;
}

void Engine::run(Scene& scene, const std::function<void(Scene&, const FrameInput&)>& update,
                 const std::function<bool(const FrameStats&)>& onPresent,
                 const std::function<void(float, bool, bool, FrameControls&)>& drawOverlay) {
    FrameInput input{};
    std::vector<MouseActionPress> mouseActions;
    bool panelOpen = false;
    bool refreshDisplayOptions = true;
    auto* window = window_.native();
    double previousActionTime = eventSeconds(SDL_GetTicksNS());
    FrameControls controls;
    if (drawOverlay) {
        const auto options = window_.displayOptions();
        if (!options.windowed.empty()) {
            window_.setDisplaySettings({WindowMode::Windowed, options.windowed.front()});
        }
        render_->renderer.enableOverlay();
    }
    const auto processEvent = [&](const SDL_Event& event) {
        if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST || event.type == SDL_EVENT_WINDOW_MINIMIZED ||
            (event.type == SDL_EVENT_KEY_DOWN && event.key.scancode == SDL_SCANCODE_ESCAPE)) {
            mouseActions.clear();
        }
        if (mouseActionMode_ && !mouseActionMenu_ && !panelOpen && event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
            SDL_GetKeyboardFocus() == window && SDL_GetWindowRelativeMouseMode(window) &&
            (event.button.button == SDL_BUTTON_LEFT || event.button.button == SDL_BUTTON_RIGHT)) {
            mouseActions.push_back({
                event.button.button == SDL_BUTTON_LEFT ? MouseAction::Primary : MouseAction::Secondary,
                eventSeconds(event.button.timestamp),
            });
            return true;
        }
        if (!drawOverlay) {
            return handleEvent(event, input);
        }
        if (event.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED ||
            event.type == SDL_EVENT_DISPLAY_DESKTOP_MODE_CHANGED ||
            event.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED) {
            refreshDisplayOptions = true;
        }
        if (event.type == SDL_EVENT_KEY_DOWN && SDL_GetKeyboardFocus() == window &&
            event.key.scancode == SDL_SCANCODE_F1) {
            if (!event.key.repeat) {
                panelOpen = !panelOpen;
                refreshDisplayOptions = true;
                mouseActions.clear();
                if (panelOpen && mouseActionMode_ && SDL_GetWindowRelativeMouseMode(window)) {
                    captureMouse(window_, false);
                }
            }
            return true;
        }
        if (event.type == SDL_EVENT_KEY_DOWN && bound(InputAction::Minigame, event.key.scancode) &&
            SDL_GetKeyboardFocus() == window) {
            if (!event.key.repeat) panelOpen = false;
            return handleEvent(event, input);
        }

        const bool captured = SDL_GetWindowRelativeMouseMode(window);
        if (captured) {
            // Route camera input to the game while keeping releases and window events in sync.
            switch (event.type) {
            case SDL_EVENT_MOUSE_MOTION:
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_WHEEL:
            case SDL_EVENT_TEXT_INPUT:
            case SDL_EVENT_KEY_DOWN:
                return handleEvent(event, input);
            default:
                break;
            }
        }
        render_->renderer.processOverlayEvent(event);
        if (panelOpen && !captured &&
            (event.type == SDL_EVENT_KEY_DOWN ||
             (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
              (mouseActionMode_ || ImGui::GetIO().WantCaptureMouse)))) {
            return true;
        }
        const bool running = handleEvent(event, input);
        if (!captured && SDL_GetWindowRelativeMouseMode(window)) {
            ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            if (mouseActionMode_) previousActionTime = eventSeconds(event.common.timestamp);
        }
        return running;
    };

    auto previousFrame = Clock::now();
    auto fpsStart = previousFrame;
    unsigned presentedFrames = 0;
    float fps = 0.0f;
    for (;;) {
        const auto frameStart = Clock::now();
        SDL_Event event{};
        while (SDL_PollEvent(&event)) {
            if (!processEvent(event)) {
                return;
            }
        }

        if (window_.drawable()) {
            const auto now = Clock::now();
            input.deltaSeconds = std::min(
                std::chrono::duration<float>(now - previousFrame).count(), 0.1f);
            previousFrame = now;

            input.menuOpen = panelOpen;
            input.windowFocused = SDL_GetKeyboardFocus() == window;
            input.gameplayPaused = panelOpen || !input.windowFocused ||
                (mouseActionMode_ && !mouseActionMenu_ && !SDL_GetWindowRelativeMouseMode(window));
            input.actionFrameStart = previousActionTime;
            input.actionFrameEnd = eventSeconds(SDL_GetTicksNS());
            input.mouseActions = mouseActions;
            previousActionTime = input.actionFrameEnd;
            if (!panelOpen || SDL_GetWindowRelativeMouseMode(window)) {
                sampleMovement(input);
            }
            if (update) {
                // Relative mouse deltas are independent of window size and drawable resolution.
                input.lookX *= controls.mouseSensitivity;
                input.lookY *= controls.mouseSensitivity;
                update(scene, input);
            }
            audio_.setListener(scene.camera.view, input.windowFocused);
            input = {};
            mouseActions.clear();
            double updateMs = elapsedMs(frameStart);
            ImDrawData* overlay = nullptr;
            if (drawOverlay) {
                if (!render_->renderer.beginOverlayFrame()) {
                    continue;
                }
                const auto overlayStart = Clock::now();
                if (panelOpen) {
                    controls.display = window_.displaySettings();
                    if (refreshDisplayOptions) {
                        controls.displayOptions = window_.displayOptions();
                        refreshDisplayOptions = false;
                    }
                }
                drawOverlay(fps, panelOpen, SDL_GetWindowRelativeMouseMode(window), controls);
                if (std::exchange(controls.closeMenu, false)) panelOpen = false;
                ImGui::Render();
                overlay = ImGui::GetDrawData();
                updateMs += elapsedMs(overlayStart);
            }
            FrameStats stats;
            stats.cpuMs = updateMs;
            if (render(scene, stats, overlay)) {
                if (drawOverlay) {
                    controls.lastFrame = stats;
                    ++presentedFrames;
                    const auto presentedAt = Clock::now();
                    const float elapsed = std::chrono::duration<float>(presentedAt - fpsStart).count();
                    if (elapsed >= 0.5f) {
                        fps = static_cast<float>(presentedFrames) / elapsed;
                        fpsStart = presentedAt;
                        presentedFrames = 0;
                    }
                }
                if (onPresent && !onPresent(stats)) {
                    return;
                }
            }
            if (controls.requestedDisplay) {
                controls.displayError.clear();
                if (!window_.setDisplaySettings(*controls.requestedDisplay)) {
                    controls.displayError = SDL_GetError();
                }
                controls.requestedDisplay.reset();
                refreshDisplayOptions = true;
                render_->renderer.resize();
            }
            if (drawOverlay && controls.frameRateCap > 0) {
                const auto frameDuration = std::chrono::nanoseconds(1'000'000'000 / controls.frameRateCap);
                const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    frameStart + frameDuration - Clock::now());
                if (remaining.count() > 0) {
                    SDL_DelayPrecise(static_cast<Uint64>(remaining.count()));
                }
            }
        } else {
            audio_.setListener(scene.camera.view, false);
            input = {};
            mouseActions.clear();
            if (SDL_WaitEventTimeout(&event, 100) && !processEvent(event)) {
                return;
            }
            previousFrame = Clock::now();
            previousActionTime = eventSeconds(SDL_GetTicksNS());
            fpsStart = previousFrame;
            presentedFrames = 0;
            fps = 0.0f;
        }
    }
}

}
