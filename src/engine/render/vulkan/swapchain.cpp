#include "engine/render/vulkan/swapchain.hpp"

#include "engine/platform/window.hpp"

#include <SDL3/SDL.h>

#if defined(_WIN32)
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

#include <algorithm>
#include <limits>

namespace diver::vulkan {
namespace {

const char* formatName(VkFormat format) {
    switch (format) {
    case VK_FORMAT_B8G8R8A8_SRGB: return "B8G8R8A8_SRGB";
    case VK_FORMAT_R8G8B8A8_SRGB: return "R8G8B8A8_SRGB";
    case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
    case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
    case VK_FORMAT_D32_SFLOAT: return "D32_SFLOAT";
    case VK_FORMAT_D16_UNORM: return "D16_UNORM";
    default: return "unknown";
    }
}

VkCompositeAlphaFlagBitsKHR chooseAlpha(VkCompositeAlphaFlagsKHR supported) {
    for (const auto mode : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
                            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
                            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR}) {
        if (supported & mode) {
            return mode;
        }
    }
    throw std::runtime_error("The Vulkan surface has no composite alpha mode");
}

}

Swapchain::Swapchain(const Context& context, const Window& window, VkSwapchainKHR previous, bool vsync)
    : Swapchain(context) {
    bool captureCompatible = false;
    const void* presentationPolicy = nullptr;
#if defined(_WIN32)
    captureCompatible = window.displaySettings().mode == WindowMode::BorderlessFullscreen;
    auto exclusive = info<VkSurfaceFullScreenExclusiveInfoEXT>(
        VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT);
    if (captureCompatible && context.fullScreenExclusiveControl) {
        exclusive.fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
        presentationPolicy = &exclusive;
    }
#endif
    VkSurfaceCapabilitiesKHR capabilities{};
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(context.physicalDevice, context.surface,
                                                    &capabilities), "Query swapchain capabilities");
    if (presentationPolicy) {
        auto surfaceInfo = info<VkPhysicalDeviceSurfaceInfo2KHR>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR);
        surfaceInfo.surface = context.surface;
        surfaceInfo.pNext = presentationPolicy;
        auto caps = info<VkSurfaceCapabilities2KHR>(VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);
        check(vkGetPhysicalDeviceSurfaceCapabilities2KHR(context.physicalDevice, &surfaceInfo, &caps),
              "Query borderless swapchain capabilities");
        capabilities = caps.surfaceCapabilities;
    }

    extent = capabilities.currentExtent;
    if (extent.width == std::numeric_limits<uint32_t>::max()) {
        const auto [width, height] = window.pixelSize();
        if (width <= 0 || height <= 0) {
            return;
        }
        extent.width = std::clamp(static_cast<uint32_t>(width),
                                  capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        extent.height = std::clamp(static_cast<uint32_t>(height),
                                   capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) {
        return;
    }

    const auto surfaceFormat = chooseSurfaceFormat(context.physicalDevice, context.surface);
    if (!surfaceFormat || !(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        throw std::runtime_error("Surface needs an SDR RGBA8 or BGRA8 sRGB/UNORM color attachment. "
                                 "Check the display mode and Vulkan driver.");
    }
    format = surfaceFormat->format;

    uint32_t imageCount = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount != 0) {
        imageCount = std::min(imageCount, capabilities.maxImageCount);
    }

    auto createInfo = info<VkSwapchainCreateInfoKHR>(VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);
    createInfo.pNext = presentationPolicy;
    createInfo.surface = context.surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = format;
    createInfo.imageColorSpace = surfaceFormat->colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const uint32_t queues[] = {context.families.graphics, context.families.present};
    if (queues[0] != queues[1]) {
        createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices = queues;
    }
    createInfo.preTransform = capabilities.currentTransform;
    createInfo.compositeAlpha = chooseAlpha(capabilities.supportedCompositeAlpha);
    createInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    const char* presentModeName = captureCompatible
        ? (presentationPolicy ? "FIFO (borderless, exclusive disallowed)" : "FIFO (borderless)") : "FIFO";
    // Avoid immediate tearing presentation for Windows desktop capture in borderless mode.
    if (!vsync && !captureCompatible) {
        const auto modes = enumerate<VkPresentModeKHR>(
            [&](auto* count, auto* data) {
                return vkGetPhysicalDeviceSurfacePresentModesKHR(context.physicalDevice,
                                                                 context.surface, count, data);
            }, "Enumerate surface present modes");
        if (std::ranges::find(modes, VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end()) {
            createInfo.presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
            presentModeName = "Immediate";
        } else if (std::ranges::find(modes, VK_PRESENT_MODE_MAILBOX_KHR) != modes.end()) {
            createInfo.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
            presentModeName = "Mailbox";
        }
    }
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = previous;
    const auto result = context.vk.vkCreateSwapchainKHR(context.device, &createInfo, nullptr, &handle);
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        return;
    }
    check(result, "Create swapchain");
    context.name(VK_OBJECT_TYPE_SWAPCHAIN_KHR, handle, "Window swapchain");

    const auto handles = enumerate<VkImage>(
        [this](auto* count, auto* data) {
            return context_.vk.vkGetSwapchainImagesKHR(context_.device, handle, count, data);
        }, "Enumerate swapchain images");
    images.resize(handles.size());
    const auto semaphoreInfo = info<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    for (std::size_t index = 0; index < handles.size(); ++index) {
        auto& image = images[index];
        image.image = handles[index];

        auto viewInfo = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check(context.vk.vkCreateImageView(context.device, &viewInfo, nullptr, &image.view),
              "Create swapchain image view");
        check(context.vk.vkCreateSemaphore(context.device, &semaphoreInfo, nullptr,
                                            &image.readyToPresent), "Create present semaphore");
        const std::string label = "Swapchain image " + std::to_string(index);
        context.name(VK_OBJECT_TYPE_IMAGE, image.image, label.c_str());
        context.name(VK_OBJECT_TYPE_IMAGE_VIEW, image.view, (label + " view").c_str());
        context.name(VK_OBJECT_TYPE_SEMAPHORE, image.readyToPresent, (label + " present ready").c_str());
    }
    const auto* display = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window.native()));
    SDL_Log("Vulkan swapchain: %ux%u, %s (sRGB nonlinear), %s depth, %s, %u images, display %.2f Hz",
            extent.width, extent.height, formatName(format), formatName(context.depthFormat),
            presentModeName, static_cast<uint32_t>(images.size()), display ? display->refresh_rate : 0.0f);
}

Swapchain::~Swapchain() {
    for (const auto& image : images) {
        context_.vk.vkDestroySemaphore(context_.device, image.readyToPresent, nullptr);
        context_.vk.vkDestroyImageView(context_.device, image.view, nullptr);
    }
    context_.vk.vkDestroySwapchainKHR(context_.device, handle, nullptr);
}

}
