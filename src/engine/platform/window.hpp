#pragma once

#include <utility>

struct SDL_Window;

namespace diver {

class Window {
public:
    Window(const char* title, int width, int height);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    SDL_Window* native() const { return window_; }
    std::pair<int, int> pixelSize() const;
    bool drawable() const;

private:
    SDL_Window* window_;
};

}
