#include "engine/platform/window.hpp"

#include <SDL3/SDL.h>

#include <stdexcept>
#include <string>

namespace diver {

Window::Window(const char* title, int width, int height) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
    }

    window_ = SDL_CreateWindow(title, width, height,
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE |
                                   SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window_) {
        const std::string error = SDL_GetError();

        SDL_Quit();
        throw std::runtime_error("SDL_CreateWindow failed: " + error);
    }
}

Window::~Window() {
    SDL_DestroyWindow(window_);
    SDL_Quit();
}

std::pair<int, int> Window::pixelSize() const {
    int width = 0;
    int height = 0;
    if (!SDL_GetWindowSizeInPixels(window_, &width, &height)) {
        throw std::runtime_error(std::string("SDL_GetWindowSizeInPixels failed: ") +
                                 SDL_GetError());
    }
    return {width, height};
}

bool Window::drawable() const {
    const auto [width, height] = pixelSize();
    return width > 0 && height > 0 && !(SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED);
}

}
