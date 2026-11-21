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

namespace diver {
namespace {

void captureMouse(const Window& window, bool enabled) {
    if (!SDL_SetWindowRelativeMouseMode(window.native(), enabled)) {
        throw std::runtime_error(std::string("Set relative mouse mode: ") + SDL_GetError());
    }
}

}

struct Engine::RenderState {
    struct UploadedMesh {
        std::optional<MeshHandle> handle;
        std::size_t triangles{};
    };

    explicit RenderState(const Window& window) : renderer(window) {}

    Renderer renderer;
    std::vector<UploadedMesh> meshes;
    std::vector<bool> uploadedModels;
    std::vector<MeshDraw> draws;
};

Engine::Engine(int width, int height, const char* title)
    : window_(title, width, height), render_(std::make_unique<RenderState>(window_)) {}

Engine::~Engine() = default;

void Engine::upload(ModelResource model) {
    const auto& parts = resources_.get(model).parts;
    auto& ready = render_->uploadedModels;
    if (model.index_ >= ready.size()) {
        ready.resize(model.index_ + 1);
    }
    if (ready[model.index_]) {
        return;
    }
    for (const auto& part : parts) {
        if (resources_.get(part.material).baseColorTexture) {
            throw std::invalid_argument("The vertex-color renderer requires an untextured material");
        }
    }
    for (const auto& part : parts) {
        const auto index = part.mesh.index_;
        if (index >= render_->meshes.size()) {
            render_->meshes.resize(index + 1);
        }
        auto& uploaded = render_->meshes[index];
        if (!uploaded.handle) {
            const auto& mesh = resources_.get(part.mesh);
            uploaded.handle = render_->renderer.createMesh(mesh.vertices, mesh.indices);
            uploaded.triangles = (mesh.indices.empty() ? mesh.vertices.size() : mesh.indices.size()) / 3;
        }
    }
    ready[model.index_] = true;
}

bool Engine::handleEvent(const SDL_Event& event, FrameInput& input) {
    switch (event.type) {
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        return false;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_RESTORED:
        render_->renderer.resize();
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (SDL_GetWindowRelativeMouseMode(window_.native())) {
            input.lookX += event.motion.xrel;
            input.lookY += event.motion.yrel;
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (event.button.button == SDL_BUTTON_LEFT &&
            SDL_GetKeyboardFocus() == window_.native() &&
            !SDL_GetWindowRelativeMouseMode(window_.native())) {
            captureMouse(window_, true);
        }
        break;
    case SDL_EVENT_KEY_DOWN:
        if (event.key.scancode != SDL_SCANCODE_ESCAPE) {
            if (!event.key.repeat && SDL_GetKeyboardFocus() == window_.native()) {
                input.interactPressed |= event.key.scancode == SDL_SCANCODE_E;
                input.flashlightPressed |= event.key.scancode == SDL_SCANCODE_F;
                input.changeViewPressed |= event.key.scancode == SDL_SCANCODE_TAB;
            }
            break;
        }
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
        input.moveForward = static_cast<float>(keys[SDL_SCANCODE_W] || keys[SDL_SCANCODE_UP]) -
                            static_cast<float>(keys[SDL_SCANCODE_S] || keys[SDL_SCANCODE_DOWN]);
        input.moveRight = static_cast<float>(keys[SDL_SCANCODE_D] || keys[SDL_SCANCODE_RIGHT]) -
                          static_cast<float>(keys[SDL_SCANCODE_A] || keys[SDL_SCANCODE_LEFT]);
        input.moveUp = static_cast<float>(keys[SDL_SCANCODE_SPACE]) -
                       static_cast<float>(keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT]);
    }
}

bool Engine::render(const Scene& scene, FrameStats& stats, ImDrawData* overlay) {
    auto& draws = render_->draws;
    draws.clear();
    for (const auto& instance : scene.instances) {
        if (!instance.visible) {
            continue;
        }
        const auto& model = resources_.get(instance.model);
        const auto index = instance.model.index_;
        if (index >= render_->uploadedModels.size() || !render_->uploadedModels[index]) {
            throw std::logic_error("Upload each visible model before rendering its scene");
        }
        const auto transform = instance.transform.matrix();
        for (const auto& part : model.parts) {
            const auto& material = resources_.get(part.material);
            const auto& uploaded = render_->meshes[part.mesh.index_];
            auto color = material.baseColor;
            for (std::size_t channel = 0; channel < color.size(); ++channel) {
                color[channel] *= instance.tint[channel];
            }
            draws.push_back({*uploaded.handle, transform, color, material.shading});
            stats.triangles += uploaded.triangles;
        }
    }
    stats.draws = draws.size();
    return render_->renderer.draw(scene.camera, draws, scene.light, scene.localLights,
                                  scene.atmosphere, overlay);
}

void Engine::run(Scene& scene, const std::function<void(Scene&, const FrameInput&)>& update,
                 const std::function<bool(const FrameStats&)>& onPresent,
                 const std::function<void(float, bool, bool)>& drawOverlay) {
    FrameInput input{};
    bool panelOpen = false;
    auto* window = window_.native();
    if (drawOverlay) {
        render_->renderer.enableOverlay();
    }
    const auto processEvent = [&](const SDL_Event& event) {
        if (!drawOverlay) {
            return handleEvent(event, input);
        }
        if (event.type == SDL_EVENT_KEY_DOWN && SDL_GetKeyboardFocus() == window &&
            event.key.scancode == SDL_SCANCODE_F1) {
            if (!event.key.repeat) {
                panelOpen = !panelOpen;
            }
            return true;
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
             (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ImGui::GetIO().WantCaptureMouse))) {
            return true;
        }
        const bool running = handleEvent(event, input);
        if (!captured && SDL_GetWindowRelativeMouseMode(window)) {
            ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        }
        return running;
    };

    using Clock = std::chrono::steady_clock;
    auto previousFrame = Clock::now();
    auto fpsStart = previousFrame;
    unsigned presentedFrames = 0;
    float fps = 0.0f;
    for (;;) {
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

            const bool captured = SDL_GetWindowRelativeMouseMode(window);
            if (!panelOpen || captured) {
                sampleMovement(input);
            }
            if (update) {
                update(scene, input);
            }
            input = {};
            ImDrawData* overlay = nullptr;
            if (drawOverlay) {
                if (!render_->renderer.beginOverlayFrame()) {
                    continue;
                }
                drawOverlay(fps, panelOpen, captured);
                ImGui::Render();
                overlay = ImGui::GetDrawData();
            }
            FrameStats stats;
            if (render(scene, stats, overlay)) {
                if (drawOverlay) {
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
        } else {
            input = {};
            if (SDL_WaitEventTimeout(&event, 100) && !processEvent(event)) {
                return;
            }
            previousFrame = Clock::now();
            fpsStart = previousFrame;
            presentedFrames = 0;
            fps = 0.0f;
        }
    }
}

}
