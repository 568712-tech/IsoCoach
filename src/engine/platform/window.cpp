#include "engine/platform/window.hpp"

#include <SDL3/SDL.h>

#if defined(_WIN32)
#include <windows.h>
#include <shobjidl.h>
#endif

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace diver {
namespace {

Resolution modeResolution(const SDL_DisplayMode& mode) {
    return {static_cast<int>(std::lround(mode.w * mode.pixel_density)),
            static_cast<int>(std::lround(mode.h * mode.pixel_density))};
}

int widthAtHeight(Resolution desktop, int height) {
    return static_cast<int>(std::lround(static_cast<double>(desktop.width) * height / desktop.height));
}

using FullscreenModes = std::unique_ptr<SDL_DisplayMode*, decltype(&SDL_free)>;

#if defined(_WIN32)
void markFullscreenForTaskbar(SDL_Window* window, bool fullscreen) {
    const auto hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window),
                                                               SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    // SDL initializes COM for its Windows video thread.
    ITaskbarList2* taskbar = nullptr;
    if (hwnd && SUCCEEDED(CoCreateInstance(__uuidof(TaskbarList), nullptr, CLSCTX_INPROC_SERVER,
                                           IID_PPV_ARGS(&taskbar)))) {
        if (SUCCEEDED(taskbar->HrInit())) taskbar->MarkFullscreenWindow(hwnd, fullscreen);
        taskbar->Release();
    }
}
#endif

}

Window::Window(const char* title, int width, int height) {
#if defined(_WIN32)
    // SDL otherwise retains Win32 caption styles on a borderless window.
    SDL_SetHint("SDL_BORDERLESS_WINDOWED_STYLE", "0");
#endif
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

DisplayOptions Window::displayOptions() const {
    DisplayOptions options;
    const auto display = SDL_GetDisplayForWindow(window_);
    const auto* desktopMode = SDL_GetDesktopDisplayMode(display);
    if (!desktopMode) {
        return options;
    }
    const auto desktop = modeResolution(*desktopMode);
    SDL_Rect available{};
    if (SDL_GetDisplayUsableBounds(display, &available)) {
        int top{}, left{}, bottom{}, right{};
        if (!(SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN)) {
            SDL_GetWindowBordersSize(window_, &top, &left, &bottom, &right);
        }
        const float density = SDL_GetWindowPixelDensity(window_);
        const auto addIfFits = [&](int height) {
            const int width = widthAtHeight(desktop, height);
            if (height >= 720 && height <= desktop.height &&
                width <= (available.w - left - right) * density &&
                height <= (available.h - top - bottom) * density) {
                const Resolution resolution{width, height};
                if (std::ranges::find(options.windowed, resolution) == options.windowed.end()) {
                    options.windowed.push_back(resolution);
                }
            }
        };
        for (int height : {720, 900, 1080, 1200, 1440, 1600, 1800, 2160, 2880, 3200, 4320}) {
            addIfFits(height);
        }
        addIfFits(desktop.height);
    }

    int count{};
    const FullscreenModes modes(SDL_GetFullscreenDisplayModes(display, &count), SDL_free);
    for (int index = 0; modes && index < count; ++index) {
        const auto resolution = modeResolution(*modes.get()[index]);
        if (resolution.height >= 720 && resolution.height <= desktop.height &&
            resolution.width == widthAtHeight(desktop, resolution.height) &&
            std::ranges::find(options.exclusive, resolution) == options.exclusive.end()) {
            options.exclusive.push_back(resolution);
        }
    }
    std::ranges::sort(options.exclusive, {}, &Resolution::height);
    return options;
}

DisplaySettings Window::displaySettings() const {
    const auto [width, height] = pixelSize();
#if defined(_WIN32)
    if (borderlessRestore_) return {WindowMode::BorderlessFullscreen, {width, height}};
#endif
    if (SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) {
        if (const auto* mode = SDL_GetWindowFullscreenMode(window_)) {
            return {WindowMode::ExclusiveFullscreen, modeResolution(*mode)};
        }
        return {WindowMode::BorderlessFullscreen, {width, height}};
    }
    return {WindowMode::Windowed, {width, height}};
}

#if defined(_WIN32)
bool Window::leaveBorderless() {
    const auto restore = *borderlessRestore_;
    if (!SDL_SetWindowResizable(window_, true) || !SDL_SetWindowBordered(window_, true) ||
        !SDL_SetWindowSize(window_, restore.width, restore.height) ||
        !SDL_SetWindowPosition(window_, restore.x, restore.y) ||
        (restore.maximized && !SDL_MaximizeWindow(window_)) || !SDL_SyncWindow(window_)) {
        return false;
    }
    borderlessRestore_.reset();
    markFullscreenForTaskbar(window_, false);
    return true;
}
#endif

bool Window::setDisplaySettings(DisplaySettings settings) {
    const auto display = SDL_GetDisplayForWindow(window_);
#if defined(_WIN32)
    if (settings.mode == WindowMode::BorderlessFullscreen) {
        SDL_Rect bounds{};
        if (!SDL_GetDisplayBounds(display, &bounds)) return false;
        if (!borderlessRestore_) {
            if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) &&
                (!SDL_SetWindowFullscreen(window_, false) || !SDL_SyncWindow(window_))) return false;
            WindowedPlacement restore;
            restore.maximized = (SDL_GetWindowFlags(window_) & SDL_WINDOW_MAXIMIZED) != 0;
            if (restore.maximized && (!SDL_RestoreWindow(window_) || !SDL_SyncWindow(window_))) return false;
            if (!SDL_GetWindowPosition(window_, &restore.x, &restore.y) ||
                !SDL_GetWindowSize(window_, &restore.width, &restore.height)) return false;
            borderlessRestore_ = restore;
        }
        // Keep the capture-friendly inset away from the taskbar when it is at the top or bottom.
        SDL_Rect workArea{};
        if (!SDL_GetDisplayUsableBounds(display, &workArea) || workArea.y == bounds.y) ++bounds.y;
        --bounds.h;
        if (SDL_SetWindowBordered(window_, false) && SDL_SetWindowResizable(window_, false) &&
            SDL_SetWindowPosition(window_, bounds.x, bounds.y) &&
            SDL_SetWindowSize(window_, bounds.w, bounds.h) && SDL_SyncWindow(window_)) {
            markFullscreenForTaskbar(window_, true);
            return true;
        }
        const std::string error = SDL_GetError();
        leaveBorderless();
        return SDL_SetError("%s", error.c_str());
    }
    if (borderlessRestore_ && !leaveBorderless()) return false;
#endif
    if (settings.mode == WindowMode::Windowed) {
        if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) &&
            (!SDL_SetWindowFullscreen(window_, false) || !SDL_SyncWindow(window_))) {
            return false;
        }
        if (settings.resolution.height == 0) {
            return true; // SDL restores the previous window placement and size.
        }
        if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_MAXIMIZED) &&
            (!SDL_RestoreWindow(window_) || !SDL_SyncWindow(window_))) {
            return false;
        }
        const float density = SDL_GetWindowPixelDensity(window_);
        if (density <= 0.0f) {
            return false;
        }
        return SDL_SetWindowSize(window_,
                                 static_cast<int>(std::lround(settings.resolution.width / density)),
                                 static_cast<int>(std::lround(settings.resolution.height / density))) &&
               SDL_SetWindowPosition(window_, SDL_WINDOWPOS_CENTERED_DISPLAY(display),
                                     SDL_WINDOWPOS_CENTERED_DISPLAY(display));
    }

    if (settings.mode == WindowMode::BorderlessFullscreen) {
        return SDL_SetWindowFullscreenMode(window_, nullptr) && SDL_SetWindowFullscreen(window_, true) &&
               SDL_SyncWindow(window_);
    }

    int count{};
    const FullscreenModes modes(SDL_GetFullscreenDisplayModes(display, &count), SDL_free);
    const auto* desktop = SDL_GetDesktopDisplayMode(display);
    const float refresh = desktop ? desktop->refresh_rate : 0.0f;
    const SDL_DisplayMode* best = nullptr;
    for (int index = 0; modes && index < count; ++index) {
        const auto* mode = modes.get()[index];
        if (modeResolution(*mode) == settings.resolution &&
            (!best || std::abs(mode->refresh_rate - refresh) < std::abs(best->refresh_rate - refresh))) {
            best = mode;
        }
    }
    if (!best) {
        return SDL_SetError("Requested exclusive fullscreen resolution is unavailable");
    }
    return SDL_SetWindowFullscreenMode(window_, best) && SDL_SetWindowFullscreen(window_, true) &&
           SDL_SyncWindow(window_);
}

}
