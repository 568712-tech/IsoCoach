#pragma once

#include "engine/render/vulkan/context.hpp"

namespace diver::vulkan {

struct SwapchainImage {
    VkImage image{};
    VkImageView view{};
    VkSemaphore readyToPresent{};
};

class Swapchain {
public:
    Swapchain(const Context& context, const Window& window, VkSwapchainKHR previous, bool vsync);
    ~Swapchain();

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    VkSwapchainKHR handle{};
    VkExtent2D extent{};
    VkFormat format{};
    std::vector<SwapchainImage> images;

private:
    explicit Swapchain(const Context& context) : context_(context) {}
    const Context& context_;
};

}
