#pragma once

#include <optional>
#include <utility>
#include <vector>

struct SDL_Window;

namespace diver {

enum class WindowMode { Windowed, BorderlessFullscreen, ExclusiveFullscreen };

struct Resolution {
    int width{};
    int height{};
    bool operator==(const Resolution&) const = default;
};

struct DisplaySettings {
    WindowMode mode{};
    Resolution resolution{};
};

struct DisplayOptions {
    std::vector<Resolution> windowed;
    std::vector<Resolution> exclusive;
};

class Window {
public:
    Window(const char* title, int width, int height);
    ~Window();

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    SDL_Window* native() const { return window_; }
    std::pair<int, int> pixelSize() const;
    DisplayOptions displayOptions() const;
    DisplaySettings displaySettings() const;
    bool setDisplaySettings(DisplaySettings settings);
    bool drawable() const;

private:
#if defined(_WIN32)
    struct WindowedPlacement {
        int x{}, y{}, width{}, height{};
        bool maximized{};
    };
    bool leaveBorderless();
    std::optional<WindowedPlacement> borderlessRestore_;
#endif
    SDL_Window* window_;
};

}
