#include "engine/engine.hpp"

#include <SDL3/SDL.h>

namespace diver {

Engine::Engine() : window_("Diver", 960, 640), renderer_(window_) {}

void Engine::run(const Camera& camera, std::span<const MeshDraw> draws,
                 const std::function<void(const FrameInput&)>& update) {
    FrameInput input{};
    const auto handleEvent = [this, &input](const SDL_Event& event) {
        switch (event.type) {
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            return false;
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
        case SDL_EVENT_WINDOW_RESTORED:
            renderer_.resize();
            break;
        case SDL_EVENT_MOUSE_MOTION:
            if (event.motion.state & SDL_BUTTON_LMASK) {
                input.dragX += event.motion.xrel;
                input.dragY += event.motion.yrel;
            }
            break;
        default:
            break;
        }
        return true;
    };

    for (;;) {
        SDL_Event event{};
        while (SDL_PollEvent(&event)) {
            if (!handleEvent(event)) {
                return;
            }
        }

        if (window_.drawable()) {
            update(input);
            input = {};
            renderer_.draw(camera, draws);
        } else if (SDL_WaitEventTimeout(&event, 100) && !handleEvent(event)) {
            return;
        }
    }
}

}
